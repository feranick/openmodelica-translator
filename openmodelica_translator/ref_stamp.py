"""ref_stamp.py — core equation stampers for the independent reference solver (MSL 4.0.0 components).

Contains System, _Ctx, index-reduction helpers, and basic electrical/mechanical/thermal/signal stampers.
Machine/three-phase stampers live in ref_machines.py and coolant loops in ref_coolant.py; all symbols are
re-exported here (and by ref.py) for backward compatibility.
"""
from __future__ import annotations

import math

import numpy as np

from . import catalog as C
from . import refqs
from .ref_coolant import (
    G_N,
    TWO_PORT_FLUID,
    _At,
    _fluid_nodes,
    _fric_dp,
    _friction,
    _semilinear,
    _stamp_fluid,
    _valve_kv,
    hydraulics,
)
from .ref_machines import (
    AC_PARTS,
    PHI3,
    POLY,
    _alpha,
    _clarke,
    _clarke_rows,
    _friction_torque,
    _init_phase,
    _loss_torque,
    _ph,
    _sig_used,
    _stamp_ac,
    _stamp_dc_machine,
    _stamp_dq3,
    _stamp_machine,
    _stamp_poly,
    _stamp_vf,
)
from .ref_signals import (
    EPS,
    Const,
    Fn,
    Pulse,
    Ramp,
    Sine,
    Step,
    Table,
    _constant_driver,
    _heat_out,
    _init,
    _mm,
    _null_right,
    _rank_split,
)

_REEXPORTS = (
    G_N, TWO_PORT_FLUID, _At, _fluid_nodes, _fric_dp, _friction, _semilinear, _valve_kv, hydraulics,
    PHI3, _alpha, _clarke, _clarke_rows, _friction_torque, _init_phase, _loss_torque, _ph, _sig_used,
    _stamp_dq3, _stamp_machine, _stamp_vf,
)


class System:
    def __init__(self):
        self.vars: list[str] = []
        self.idx: dict[str, int] = {}
        self.rows: list[tuple[dict, dict, list]] = []   # (A part, B part, [(coef, fn)])
        self.fns: list[Fn] = []
        self.fn_idx: dict[int, int] = {}
        self.paths: dict[str, dict] = {}                # Modelica path -> linear functional {var: coef}
        self.products: dict = {}                        # path -> (f1, f2) or [(coef, f1, f2), ...]: sums of products
        self.cascades: list = []                        # Cascade sources (losses heating a thermal network)
        self.funcs: dict = {}                           # path -> ("rms", [functionals]) | ("call", fn, deps): afterwards
        self.nl: list = []                              # nonlinear terms: (row, fn(values), dependency names)
        self.orient: dict = {}                          # PMSM cores written for a current feed: {elem: "c"}
        self.modes = None                               # None: neutral stand-ins (validation); else {elem: mode}
        self.pwl: dict = {}                             # piecewise-linear elements: {elem: initial mode}
        self.guards: list = []                          # [{elem, f, c, dir, to}]: leave the mode when f z + c crosses 0
        self.inits: list[dict] = []                     # candidate initial values
        self.exact = True
        self.not_exact: list[str] = []

    def v(self, name: str) -> str:
        if name not in self.idx:
            self.idx[name] = len(self.vars)
            self.vars.append(name)
        return name

    def fn(self, f: Fn) -> Fn:
        if id(f) not in self.fn_idx:
            self.fn_idx[id(f)] = len(self.fns)
            self.fns.append(f)
        return f

    def eq(self, a: dict, b: dict | None = None, src: list | None = None, nl=None):
        """A row: sum a z + sum b z' + sum c F(t) (+ nl: (fn, deps): fn(values of deps) for the nonlinear terms)."""
        for x in list(a) + list(b or {}):
            self.v(x)
        self.rows.append((dict(a), dict(b or {}), [(c, self.fn(f)) for c, f in (src or [])]))
        if nl is not None:
            fn, deps = nl
            for x in deps:
                self.v(x)
            self.nl.append((len(self.rows) - 1, fn, list(deps)))


class _Ctx:
    """Helpers for one element's equations."""

    def __init__(self, sys_: System, net, e: str):
        self.s, self.net, self.e = sys_, net, e
        self.d = net.elems[e]
        self.p = self.d["params"]
        self.k = C.KINDS[self.d["kind"]]

    def pot(self, port):
        return self.s.v(f"n{self.net.node_of[f'{self.e}.{port}']}")

    def flow(self, port):
        return self.s.v(f"{self.e}.{port}#flow")

    def sig(self, port):
        return self.s.v(f"s{self.net.signal_of[f'{self.e}.{port}']}")

    def hpot(self, port):
        """Specific enthalpy of a fluid node (the connector's second potential)."""
        return self.s.v(f"n{self.net.node_of[f'{self.e}.{port}']}#h")

    def hflow(self, port):
        """Enthalpy flow into the component at a fluid port."""
        return self.s.v(f"{self.e}.{port}#H")

    def enabled(self, port):
        return port in self.d.get("enabled", ())

    def mode(self, default):
        """This element's mode (piecewise-linear kinds): None for the neutral stand-in of the base system."""
        self.s.pwl[self.e] = default
        return None if self.s.modes is None else self.s.modes.get(self.e, default)

    def guard(self, f, c0, direction, to):
        """Leave the current mode for 'to' when f z + c0 crosses 0 upwards (direction 1) or downwards (-1)."""
        self.s.guards.append({"elem": self.e, "f": f, "c": float(c0), "dir": direction, "to": to})

    def var(self, name):
        return self.s.v(f"{self.e}.{name}")

    def eq(self, a, b=None, src=None, nl=None):
        self.s.eq(a, b, src, nl)

    def func(self, name, fn, deps):
        """An output computed from the solution: fn(*columns of deps) (vectorised)."""
        self.s.funcs[f"{self.e}.{name}"] = ("call", fn, list(deps))

    def path(self, name, functional):
        self.s.paths[f"{self.e}.{name}"] = functional

    def init(self, name, functional, value, priority, given, forced=False):
        self.s.inits.append({"elem": self.e, "name": name, "f": functional, "value": float(value),
                             "priority": priority, "given": given, "forced": forced})

    def approx(self, why):
        self.s.exact = False
        self.s.not_exact.append(f"{self.d['comp']} ({self.d['kind']}): {why}")


def _reduce_linear_hidden(A, B, G, rs, nl_rows, K, Jg0=None, max_iter=6):
    """Row operations on M z' = f: the system is index 1 when N (A + Jg) V0 is regular (N: left null space of B,
    V0: its right null space). Combinations of rows y with y N (A + Jg) V0 = 0 are hidden constraints; those
    without a nonlinear row (rigidly joined inertias, a capacitor across a source) are replaced by their time
    derivatives (the sources' derivative columns shift), as the shuffle algorithm does; nonlinear ones stay (index
    2: the integrator scales their components). Returns (A, B, G, Tg) of the integrated system; Tg maps the
    nonlinear terms g(z) into its rows."""
    n = A.shape[0]
    Tg = np.diag(rs.astype(float))
    nl_mask = np.zeros(n, bool)
    nl_mask[list(nl_rows)] = True
    Jg0 = np.zeros((n, n)) if Jg0 is None else Jg0
    A, B, G = A.copy(), B.copy(), G.copy()
    for _ in range(max_iter):
        N, _R = _rank_split(B)
        if N.shape[0] == 0:
            break
        V0, _rk = _null_right(B, n)
        S = _mm(_mm(N, A + _mm(Tg, Jg0)), V0)
        W = np.hstack([S, _mm(N, Tg[:, nl_mask])]) if nl_mask.any() else S
        Yl = _rank_split(W)[0]
        if Yl.shape[0] == 0:
            break
        C_ = _mm(Yl, N)
        Uc, sc, Vc = np.linalg.svd(C_, full_matrices=True)
        rk = int(np.sum(sc > 1e-10 * (sc[0] if sc.size else 1.0)))
        if rk == 0:
            break
        Cr = np.linalg.qr((_mm(Uc[:, :rk].T, C_)).T)[0].T       # the constraint rows (orthonormal combinations)
        Q = np.linalg.svd(Cr, full_matrices=True)[2][rk:]      # an orthonormal complement
        CA, CG = _mm(Cr, A), _mm(Cr, G)
        if np.any(np.abs(CG[:, [j * K + K - 1 for j in range(G.shape[1] // K)]]) > 0):
            break
        CGs = np.zeros_like(CG)
        for j in range(G.shape[1] // K):
            for o in range(K - 1):
                CGs[:, j * K + o + 1] = CG[:, j * K + o]
        A = np.vstack([_mm(Q, A), np.zeros_like(CA)])
        B = np.vstack([_mm(Q, B), CA])
        G = np.vstack([_mm(Q, G), CGs])
        Tg = np.vstack([_mm(Q, Tg), np.zeros((rk, n))])
    return A, B, G, Tg


def _cascades_to_nl(s: "System"):
    """Turn the Cascade sources (losses heating a thermal network) into nonlinear terms of their rows."""
    casc = {id(f): f for f in s.cascades}
    for i, (a, b, src) in enumerate(s.rows):
        keep, terms = [], []
        for cf, f in src:
            if id(f) in casc:
                terms.append((cf, casc[id(f)]))
            else:
                keep.append((cf, f))
        if not terms:
            continue
        s.rows[i] = (a, b, keep)
        deps = sorted({x for _, f in terms for _, f1, f2 in f.terms for x in list(f1) + list(f2)})
        pos = {x: k for k, x in enumerate(deps)}

        def fn(v, terms=terms, pos=pos):
            out = 0.0
            for cf, f in terms:
                for c2, f1, f2 in f.terms:
                    out += cf * c2 * sum(c_ * v[pos[x]] for x, c_ in f1.items()) * sum(c_ * v[pos[x]] for x, c_ in f2.items())
            return out
        s.nl.append((i, fn, deps))
    s.cascades = []


def _ports_paths(c: _Ctx):
    """Register Modelica paths of the element's port variables."""
    for p, t in c.k["ports"].items():
        if p in c.k["cond_ports"] and not c.enabled(p):
            continue
        if t == "mfluid" or p in c.k.get("multi", {}):
            continue                    # Modelica.Fluid: not in the reference (stand-in, _stamp_mfluid)
        mp = c.net.mpath(f"{c.e}.{p}")
        if C.is_complex(t):
            continue                    # quasi-static ports and complex signals: refqs (no port paths)
        if t in ("in", "out"):
            c.s.paths[mp] = {c.sig(p): 1.0}
        elif t in ("vin", "vout"):
            for k in range(1, 4):
                c.s.paths[f"{mp}[{k}]"] = {c.sig(f"{p}[{k}]"): 1.0}
        elif t == "plug":
            for k in range(1, 4):
                c.s.paths[f"{mp}.pin[{k}].v"] = {c.pot(f"{p}.pin[{k}]"): 1.0}
                c.s.paths[f"{mp}.pin[{k}].i"] = {c.flow(f"{p}.pin[{k}]"): 1.0}
        else:
            pt = C.PORT_TYPES[t]
            c.s.paths[f"{mp}.{pt['potential']}"] = {c.pot(p): 1.0}
            c.s.paths[f"{mp}.{pt['flow']}"] = {c.flow(p): 1.0}
            if t == "fluid":
                c.s.paths[f"{mp}.h"] = {c.hpot(p): 1.0}
                c.s.paths[f"{mp}.H_flow"] = {c.hflow(p): 1.0}


def _stamp_mfluid(c: _Ctx):
    """Modelica.Fluid parts are not in this reference (fluidref.py has the liquids). A stand-in keeps the rest of the
    system well posed for the choice of initial values: their heat ports conduct to 293.15 K, shafts carry no flow, their sensor
    outputs read 0, their signal inputs are consumers; the reference check is then not covered."""
    for p, t in c.k["ports"].items():
        if t == "mfluid" or p in c.k.get("multi", {}) or (p in c.k["cond_ports"] and not c.enabled(p)):
            continue
        if t == "heat":
            # a conductance 1 W/K to 293.15 K: a heat port alone on a heat source stays solvable (FL8: a heater on a
            # tank's heatPort), and with a fixed temperature it takes a finite flow; outputs are not compared anyway
            c.eq({c.flow(p): 1.0, c.pot(p): -1.0}, None, [(293.15, Const(1.0))])
        elif t in ("flange_r", "flange_t", "pin"):
            c.eq({c.flow(p): 1.0})
        elif t == "out":
            c.eq({c.sig(p): 1.0})
    if not getattr(c.s, "mfluid_noted", False):
        c.s.mfluid_noted = True
        c.s.exact = False
        c.s.not_exact.append("Modelica.Fluid parts (not in the reference implementation)")


def _one_port(c: _Ctx, a="p", b="n"):
    """v = a.v - b.v, i = a.flow, a.flow + b.flow = 0 (OnePort)."""
    v, i = c.var("v"), c.var("i")
    c.eq({v: 1, c.pot(a): -1, c.pot(b): 1})
    c.eq({i: 1, c.flow(a): -1})
    c.eq({c.flow(a): 1, c.flow(b): 1})
    c.path("v", {v: 1.0})
    c.path("i", {i: 1.0})
    return v, i


def _flange_rel(c: _Ctx, a="flange_a", b="flange_b", rel="s_rel", f="f"):
    s_rel, ff = c.var(rel), c.var(f)
    c.eq({s_rel: 1, c.pot(b): -1, c.pot(a): 1})
    c.eq({ff: 1, c.flow(b): -1})
    c.eq({c.flow(a): 1, ff: 1})
    c.path(rel, {s_rel: 1.0})
    c.path(f, {ff: 1.0})
    return s_rel, ff


def _source_fn(kname, p):
    if kname in ("constant_voltage",):
        return Const(p["V"])
    if kname == "constant_current":
        return Const(p["I"])
    if kname == "step_voltage":
        return Step(p["V"], p["offset"], p["startTime"])
    if kname == "step_current":
        return Step(p["I"], p["offset"], p["startTime"])
    if kname == "ramp_voltage":
        return Ramp(p["V"], p["duration"], p["offset"], p["startTime"])
    if kname == "sine_voltage":
        return Sine(p["V"], p["f"], p["phase"], p["offset"], p["startTime"])
    if kname == "sine_current":
        return Sine(p["I"], p["f"], p["phase"], p["offset"], p["startTime"])
    if kname == "pulse_voltage":
        return Pulse(p["V"], p["width"], p["period"], -1, p["offset"], p["startTime"])
    if kname == "constant":
        return Const(p["k"])
    if kname == "step":
        return Step(p["height"], p["offset"], p["startTime"])
    if kname == "ramp":
        return Ramp(p["height"], p["duration"], p["offset"], p["startTime"])
    if kname == "sine":
        return Sine(p["amplitude"], p["f"], p["phase"], p["offset"], p["startTime"])
    if kname == "pulse":
        return Pulse(p["amplitude"], p["width"], p["period"], p["nperiod"], p["offset"], p["startTime"])
    if kname == "table":
        return Table(p["table"], p["startTime"])
    raise KeyError(kname)


def _stamp(c: _Ctx):
    kn, p = c.d["kind"], c.p
    _ports_paths(c)
    if c.k.get("domain") == "fluid":
        _stamp_fluid(c)
        return
    if c.k.get("domain") == "mfluid":
        _stamp_mfluid(c)
        return
    if kn == "dc_machine":
        _stamp_dc_machine(c)
        return
    if kn in POLY:
        _stamp_poly(c)
        return
    if kn in AC_PARTS:
        _stamp_ac(c)
        return
    if kn in refqs.QS_PARTS:
        refqs.stamp(c)
        return
    # ---- electrical
    if kn == "resistor":
        v, i = _one_port(c)
        Th, Ra = c.var("T_heatPort"), c.var("R_actual")
        al, Tr = p["alpha"], p["T_ref"]
        if c.enabled("heatPort"):
            c.eq({Th: 1, c.pot("heatPort"): -1})
            R = p["R"]
            if al != 0:
                c.approx("resistance follows the heat port's temperature (two-way coupling)")
            _heat_out(c, [(R, {i: 1.0}, {i: 1.0})])
        else:
            T = p["T"] if p.get("T") is not None else Tr
            c.eq({Th: 1}, None, [(-T, Const(1.0))])
            R = p["R"] * (1 + al * (T - Tr))
        c.eq({Ra: 1, Th: -p["R"] * al}, None, [(-p["R"] * (1 - al * Tr), Const(1.0))])
        c.eq({v: 1, i: -R})
        c.path("T_heatPort", {Th: 1.0})
        c.path("R_actual", {Ra: 1.0})
        c.s.products[f"{c.e}.LossPower"] = ({v: 1.0}, {i: 1.0})
    elif kn == "ideal_diode":
        v, i = _one_port(c)
        md = c.mode("off")
        Ron, Goff, Vk = p["Ron"], p["Goff"], p["Vknee"]
        if md is None:
            c.eq({v: 1, i: -1.0})                     # structure only
        elif md == "off":                             # MSL: v = s + Vknee, i = Goff s + Goff Vknee: i = Goff v
            c.eq({i: 1, v: -Goff})
            c.guard({v: 1.0}, -Vk, 1, "on")           # s = v - Vknee rises through 0
        else:                                         # on: v = Ron s + Vknee, i = s + Goff Vknee
            c.eq({v: 1, i: -Ron}, None, [(Ron * Goff * Vk - Vk, Const(1.0))])
            c.guard({i: 1.0}, -Goff * Vk, -1, "off")  # s = i - Goff Vknee falls through 0
        c.s.products[f"{c.e}.LossPower"] = ({v: 1.0}, {i: 1.0})
        if c.enabled("heatPort"):
            _heat_out(c, [(1.0, {v: 1.0}, {i: 1.0})])
    elif kn == "capacitor":
        v, i = _one_port(c)
        c.eq({i: 1}, {v: -p["C"]})
        _init(c, "v0", {v: 1.0})
    elif kn == "inductor":
        v, i = _one_port(c)
        c.eq({v: 1}, {i: -p["L"]})
        _init(c, "i0", {i: 1.0})
    elif kn == "ground":
        c.eq({c.pot("p"): 1})
    elif kn == "emf":
        v, i = _one_port(c)
        phi, w, tau, te = c.var("phi"), c.var("w"), c.var("tau"), c.var("tauElectrical")
        c.eq({phi: 1, c.pot("flange"): -1})
        c.eq({w: 1}, {phi: -1})
        c.eq({v: 1, w: -p["k"]})
        c.eq({tau: 1, c.flow("flange"): -1})
        c.eq({tau: 1, i: p["k"]})
        c.eq({te: 1, tau: 1})
        for n_, x in (("phi", phi), ("w", w), ("tau", tau), ("tauElectrical", te)):
            c.path(n_, {x: 1.0})
    elif kn == "transformer":
        for s_ in ("1", "2"):
            v, i = c.var("v" + s_), c.var("i" + s_)
            c.eq({v: 1, c.pot("p" + s_): -1, c.pot("n" + s_): 1})
            c.eq({i: 1, c.flow("p" + s_): -1})
            c.eq({c.flow("p" + s_): 1, c.flow("n" + s_): 1})
            c.path("v" + s_, {v: 1.0})
            c.path("i" + s_, {i: 1.0})
        v1, v2, i1, i2 = c.var("v1"), c.var("v2"), c.var("i1"), c.var("i2")
        c.eq({v1: 1}, {i1: -p["L1"], i2: -p["M"]})
        c.eq({v2: 1}, {i1: -p["M"], i2: -p["L2"]})
        _init(c, "i1_0", {i1: 1.0})
        _init(c, "i2_0", {i2: 1.0})
    elif kn in ("constant_voltage", "step_voltage", "ramp_voltage", "sine_voltage", "pulse_voltage"):
        v, i = _one_port(c)
        c.eq({v: 1}, None, [(-1.0, _source_fn(kn, p))])
    elif kn in ("constant_current", "step_current", "sine_current"):
        v, i = _one_port(c)
        c.eq({i: 1}, None, [(-1.0, _source_fn(kn, p))])
    elif kn == "signal_voltage":
        v, i = _one_port(c)
        c.eq({v: 1, c.sig("v"): -1})
    elif kn == "signal_current":
        v, i = _one_port(c)
        c.eq({i: 1, c.sig("i"): -1})
    elif kn == "voltage_sensor":
        c.eq({c.flow("p"): 1})
        c.eq({c.flow("n"): 1})
        c.eq({c.sig("v"): 1, c.pot("p"): -1, c.pot("n"): 1})
    elif kn == "current_sensor":
        c.eq({c.pot("p"): 1, c.pot("n"): -1})
        c.eq({c.flow("p"): 1, c.flow("n"): 1})
        c.eq({c.sig("i"): 1, c.flow("p"): -1})
    elif kn == "potential_sensor":
        c.eq({c.flow("p"): 1})
        c.eq({c.sig("phi"): 1, c.pot("p"): -1})
    elif kn == "opamp":
        c.eq({c.flow("in_p"): 1})
        c.eq({c.flow("in_n"): 1})
        c.eq({c.pot("in_p"): 1, c.pot("in_n"): -1})
    # ---- translational and rotational (same equations, other names)
    elif kn in ("mass", "inertia"):
        s_, v_, a_ = ("s", "v", "a") if kn == "mass" else ("phi", "w", "a")
        m = p["m"] if kn == "mass" else p["J"]
        s, v, a = c.var(s_), c.var(v_), c.var(a_)
        c.eq({s: 1, c.pot("flange_a"): -1})
        c.eq({s: 1, c.pot("flange_b"): -1})
        c.eq({v: 1}, {s: -1})
        c.eq({a: 1}, {v: -1})
        c.eq({a: m, c.flow("flange_a"): -1, c.flow("flange_b"): -1})
        for n_, x in ((s_, s), (v_, v), (a_, a)):
            c.path(n_, {x: 1.0})
        _init(c, "s0" if kn == "mass" else "phi0", {s: 1.0})
        _init(c, "v0" if kn == "mass" else "w0", {v: 1.0})
    elif kn in ("spring", "rot_spring"):
        rel, f = ("s_rel", "f") if kn == "spring" else ("phi_rel", "tau")
        r, ff = _flange_rel(c, rel=rel, f=f)
        c0 = p["s_rel0"] if kn == "spring" else p["phi_rel0"]
        c.eq({ff: 1, r: -p["c"]}, None, [(p["c"] * c0, Const(1.0))])
        _init(c, f"{rel}_init", {r: 1.0})
    elif kn in ("damper", "rot_damper", "spring_damper", "rot_spring_damper"):
        tr = kn in ("damper", "spring_damper")
        rel, f, vrel = ("s_rel", "f", "v_rel") if tr else ("phi_rel", "tau", "w_rel")
        r, ff = _flange_rel(c, rel=rel, f=f)
        vr = c.var(vrel)
        c.eq({vr: 1}, {r: -1})
        c.path(vrel, {vr: 1.0})
        if kn.endswith("spring_damper"):
            c0 = p["s_rel0"] if tr else p["phi_rel0"]
            c.eq({ff: 1, r: -p["c"], vr: -p["d"]}, None, [(p["c"] * c0, Const(1.0))])
        else:
            c.eq({ff: 1, vr: -p["d"]})
        c.s.products[f"{c.e}.lossPower"] = ({vr: p["d"]}, {vr: 1.0})
        if c.enabled("heatPort"):
            _heat_out(c, [(p["d"], {vr: 1.0}, {vr: 1.0})])
        _init(c, f"{rel}_init", {r: 1.0})
    elif kn == "fixed":
        c.eq({c.pot("flange"): 1}, None, [(-p["s0"], Const(1.0))])
    elif kn == "rot_fixed":
        c.eq({c.pot("flange"): 1}, None, [(-p["phi0"], Const(1.0))])
    elif kn in ("force", "torque"):
        c.eq({c.flow("flange"): 1, c.sig("f" if kn == "force" else "tau"): 1})
    elif kn == "force_step":
        c.eq({c.flow("flange"): 1}, None, [(1.0, Step(p["stepForce"], p["offsetForce"], p["startTime"]))])
    elif kn == "constant_force":
        c.eq({c.flow("flange"): 1}, None, [(p["f_constant"], Const(1.0))])
    elif kn in ("torque_step", "constant_torque"):
        tau = c.var("tau")
        fn = Step(p["stepTorque"], p["offsetTorque"], p["startTime"]) if kn == "torque_step" else Const(p["tau_constant"])
        c.eq({tau: 1}, None, [(-1.0, fn)])
        c.eq({c.flow("flange"): 1, tau: 1})
        c.path("tau", {tau: 1.0})
        if kn == "constant_torque":
            w = c.var("w")
            c.eq({w: 1}, {c.pot("flange"): -1})
            c.path("w", {w: 1.0})
    elif kn in ("linear_speed_load", "quadratic_speed_load"):
        tau, w = c.var("tau"), c.var("w")
        c.eq({w: 1}, {c.pot("flange"): -1})
        tn, wn = float(p["tau_nominal"]), float(p["w_nominal"])
        quad, same = kn == "quadratic_speed_load", bool(p["TorqueDirection"])
        if not quad and not same:
            c.eq({tau: 1, w: -tn / wn})
        else:
            # MSL: tau = tau_nominal*(w/w_nominal)^2 (TorqueDirection) or *sign(w)*(w/w_nominal)^2; linear:
            # tau = tau_nominal*abs(w/w_nominal) (TorqueDirection)
            if quad and same:
                f = lambda x: -tn * (x[0] / wn) ** 2
            elif quad:
                f = lambda x: -tn * x[0] * abs(x[0]) / wn ** 2
            else:
                f = lambda x: -tn * abs(x[0] / wn)
            c.eq({tau: 1}, nl=(f, [w]))
        c.eq({c.flow("flange"): 1, tau: 1})
        c.path("tau", {tau: 1.0})
        c.path("w", {w: 1.0})
    elif kn in ("position_sensor", "angle_sensor"):
        c.eq({c.flow("flange"): 1})
        c.eq({c.sig("s" if kn == "position_sensor" else "phi"): 1, c.pot("flange"): -1})
    elif kn in ("speed_sensor", "rot_speed_sensor"):
        c.eq({c.flow("flange"): 1})
        c.eq({c.sig("v" if kn == "speed_sensor" else "w"): 1}, {c.pot("flange"): -1})
    elif kn in ("acc_sensor", "rot_acc_sensor"):
        v = c.var("v")
        c.eq({c.flow("flange"): 1})
        c.eq({v: 1}, {c.pot("flange"): -1})
        c.eq({c.sig("a"): 1}, {v: -1})
    elif kn in ("force_sensor", "torque_sensor"):
        out = "f" if kn == "force_sensor" else "tau"
        c.eq({c.pot("flange_a"): 1, c.pot("flange_b"): -1})
        c.eq({c.flow("flange_a"): 1, c.flow("flange_b"): 1})
        c.eq({c.sig(out): 1, c.flow("flange_a"): -1})
    elif kn == "ideal_gear":
        c.eq({c.pot("flange_a"): 1, c.pot("flange_b"): -p["ratio"]})
        c.eq({c.flow("flange_a"): p["ratio"], c.flow("flange_b"): 1})
    # ---- thermal
    elif kn == "heat_capacitor":
        T, dT = c.var("T"), c.var("der_T")
        Cv = p["C"] if p.get("C") is not None else p["m"] * p["cp"]
        c.eq({T: 1, c.pot("port"): -1})
        c.eq({dT: 1}, {T: -1})
        c.eq({c.flow("port"): 1}, {T: -Cv})
        c.path("T", {T: 1.0})
        c.path("der_T", {dT: 1.0})
        _init(c, "T0", {T: 1.0})
    elif kn in ("thermal_conductor", "thermal_resistor", "radiation", "convection_core"):
        a_, b_ = ("solid", "fluid") if kn == "convection_core" else ("port_a", "port_b")
        dT, Q = c.var("dT"), c.var("Q_flow")
        c.eq({dT: 1, c.pot(a_): -1, c.pot(b_): 1})
        c.eq({Q: 1, c.flow(a_): -1})
        c.eq({c.flow(a_): 1, c.flow(b_): 1})
        c.path("dT", {dT: 1.0})
        c.path("Q_flow", {Q: 1.0})
        if kn == "thermal_conductor":
            G = p["G"] if p.get("G") is not None else p["k"] * p["A"] / p["L"]
            c.eq({Q: 1, dT: -G})
        elif kn == "thermal_resistor":
            c.eq({dT: 1, Q: -p["R"]})
        elif kn == "radiation":
            c.eq({Q: 1, dT: -1.0})
            c.approx("radiation (T^4)")
        else:
            gc = _constant_driver(c, "Gc")
            if gc is None:
                c.eq({Q: 1, dT: -1.0, c.sig("Gc"): 0.0})
                c.approx("convection with a varying Gc")
            else:
                c.eq({Q: 1, dT: -gc, c.sig("Gc"): 0.0})
    elif kn == "fixed_temperature":
        c.eq({c.pot("port"): 1}, None, [(-p["T"], Const(1.0))])
    elif kn == "prescribed_temperature":
        c.eq({c.pot("port"): 1, c.sig("T"): -1})
    elif kn == "fixed_heat_flow":
        q, al, tr = p["Q_flow"], p["alpha"], p["T_ref"]
        c.eq({c.flow("port"): 1, c.pot("port"): q * al}, None, [(q * (1 - al * tr), Const(1.0))])
    elif kn == "prescribed_heat_flow":
        c.eq({c.flow("port"): 1, c.sig("Q_flow"): 1})
    elif kn == "temperature_sensor":
        c.eq({c.flow("port"): 1})
        c.eq({c.sig("T"): 1, c.pot("port"): -1})
    elif kn == "heat_flow_sensor":
        c.eq({c.pot("port_a"): 1, c.pot("port_b"): -1})
        c.eq({c.flow("port_a"): 1, c.flow("port_b"): 1})
        c.eq({c.sig("Q_flow"): 1, c.flow("port_a"): -1})
    # ---- signals
    elif kn in ("constant", "step", "ramp", "sine", "pulse", "table"):
        c.eq({c.sig("y"): 1}, None, [(-1.0, _source_fn(kn, p))])
    elif kn == "gain":
        c.eq({c.sig("y"): 1, c.sig("u"): -p["k"]})
    elif kn == "add":
        c.eq({c.sig("y"): 1, c.sig("u1"): -p["k1"], c.sig("u2"): -p["k2"]})
    elif kn == "feedback":
        c.eq({c.sig("y"): 1, c.sig("u1"): -1, c.sig("u2"): 1})
    elif kn in ("product", "division"):
        c.eq({c.sig("y"): 1, c.sig("u1"): -1, c.sig("u2"): -1})
        c.approx(kn)
    elif kn in ("limiter", "dead_zone"):
        y, u = c.sig("y"), c.sig("u")
        hi, lo = p["uMax"], C.KINDS[kn]["mods"]["uMin"](p)
        md = c.mode("mid")
        if md is None:
            c.eq({y: 1, u: -1})
        elif md == "mid":
            if kn == "limiter":
                c.eq({y: 1, u: -1})
            else:
                c.eq({y: 1})
            c.guard({u: 1.0}, -hi, 1, "high")
            c.guard({u: 1.0}, -lo, -1, "low")
        elif md == "high":
            if kn == "limiter":
                c.eq({y: 1}, None, [(-hi, Const(1.0))])
            else:
                c.eq({y: 1, u: -1}, None, [(hi, Const(1.0))])
            c.guard({u: 1.0}, -hi, -1, "mid")
        else:
            if kn == "limiter":
                c.eq({y: 1}, None, [(-lo, Const(1.0))])
            else:
                c.eq({y: 1, u: -1}, None, [(lo, Const(1.0))])
            c.guard({u: 1.0}, -lo, 1, "mid")
    elif kn == "integrator":
        y = c.sig("y")
        c.eq({c.sig("u"): p["k"]}, {y: -1})
        c.init("y", {y: 1.0}, p["y_start"], 0, True, forced=True)
    elif kn in ("first_order", "slew_rate_limiter"):
        y = c.sig("y")
        if kn == "first_order":
            c.eq({c.sig("u"): p["k"], y: -1}, {y: -p["T"]})
        else:
            u, Td = c.sig("u"), p["Td"]
            Ri, Fa = p["Rising"], C.KINDS[kn]["mods"]["Falling"](p)
            md = c.mode("free")
            val = {u: 1.0 / Td, y: -1.0 / Td}                   # MSL: val = (u - y)/Td
            if md in (None, "free"):
                c.eq({u: 1, y: -1}, {y: -Td})
                if md == "free":
                    c.guard(val, -Ri, 1, "rising")
                    c.guard(val, -Fa, -1, "falling")
            elif md == "rising":
                c.eq({}, {y: 1}, [(-Ri, Const(1.0))])
                c.guard(val, -Ri, -1, "free")
            else:
                c.eq({}, {y: 1}, [(-Fa, Const(1.0))])
                c.guard(val, -Fa, 1, "free")
        c.init("y", {y: 1.0}, p["y_start"], 0, True, forced=True)
    elif kn == "second_order":
        y, yd = c.sig("y"), c.var("yd")
        c.eq({yd: 1}, {y: -1})
        w, D, k = p["w"], p["D"], p["k"]
        c.eq({c.sig("u"): w * w * k, y: -w * w, yd: -2 * D * w}, {yd: -1})
        c.path("yd", {yd: 1.0})
        c.init("y", {y: 1.0}, p["y_start"], 0, True, forced=True)
        c.init("yd", {yd: 1.0}, p["yd_start"], 0, True, forced=True)
    elif kn == "derivative":
        x, y, u = c.var("x"), c.sig("y"), c.sig("u")
        if abs(p["k"]) < EPS:
            c.eq({}, {x: 1})
            c.eq({y: 1})
        else:
            c.eq({u: 1, x: -1}, {x: -p["T"]})
            c.eq({y: 1, u: -p["k"] / p["T"], x: p["k"] / p["T"]})
        c.path("x", {x: 1.0})
        c.init("x", {x: 1.0}, 0.0, 0, True, forced=True)
    elif kn == "pi":
        x, y, u = c.var("x"), c.sig("y"), c.sig("u")
        c.eq({u: 1}, {x: -p["T"]})
        c.eq({y: 1, x: -p["k"], u: -p["k"]})
        c.path("x", {x: 1.0})
        c.init("x", {x: 1.0}, 0.0, 0, True, forced=True)
    elif kn == "pid":
        _pid(c, p["k"], p["Ti"], p["Td"], p["Nd"], c.sig("u"), None, True, True)
    elif kn == "lim_pid":
        _lim_pid(c)
    elif kn == "transfer_function":
        _tf(c, p["b"], p["a"])
    else:
        raise KeyError(f"no reference equations for {kn}")


def _pid(c, k, Ti, Td, Nd, u, um, with_i, with_d, wp=1.0, wd=0.0):
    """MSL PID (additive form) and the structure of LimPID: y = k*(e_p + I + D)."""
    y = c.sig("y")
    ep = {u: wp} if um is not None else {u: 1.0}
    ed = {u: wd} if um is not None else {u: 1.0}
    if um is not None:
        ep[um] = ep.get(um, 0) - 1.0
        ed[um] = ed.get(um, 0) - 1.0
    row = {y: 1.0}
    for x, cf in ep.items():
        row[x] = row.get(x, 0) - k * cf
    if with_i:
        iy = c.var("I.y")
        c.eq({x: cf for x, cf in ep.items()}, {iy: -Ti})          # Ti*dI/dt = e (MSL: I.k = 1/Ti)
        row[iy] = -k
        c.path("I.y", {iy: 1.0})
        c.init("I.y", {iy: 1.0}, 0.0, 0, True, forced=True)
    if with_d:
        dx, dy = c.var("D.x"), c.var("D.y")
        T = max(Td / Nd, 100 * EPS)
        if abs(Td) < EPS:
            c.eq({}, {dx: 1})
            c.eq({dy: 1})
        else:
            c.eq({**{x: cf for x, cf in ed.items()}, dx: -1}, {dx: -T})
            c.eq({dy: 1, **{x: -Td / T * cf for x, cf in ed.items()}, dx: Td / T})
        row[dy] = -k
        c.path("D.x", {dx: 1.0})
        c.init("D.x", {dx: 1.0}, 0.0, 0, True, forced=True)
    merged = {}
    for x, cf in row.items():
        merged[x] = merged.get(x, 0) + cf
    c.eq(merged)


def _lim_pid(c):
    """MSL LimPID: P on wp u_s - u_m, D (Td s/(1 + Td/Nd s)) on wd u_s - u_m, I (1/Ti) on u_s - u_m plus the
    anti-windup track (y - yu)/(k Ni); yu = k (P + I + D); y = limiter(yu) between yMin and yMax."""
    p = c.p
    ct, k, Ti, Td, Nd, Ni = p["controllerType"], p["k"], p["Ti"], p["Td"], p["Nd"], p["Ni"]
    yMax, yMin = p["yMax"], C.KINDS["lim_pid"]["mods"]["yMin"](p)
    us, um, y = c.sig("u_s"), c.sig("u_m"), c.sig("y")
    yu = c.var("limiter.u")
    c.path("limiter.u", {yu: 1.0})
    row = {yu: 1.0, us: -k * p["wp"], um: k}
    if "I" in ct:
        iy, tr = c.var("I.y"), c.var("gainTrack.y")
        c.eq({tr: 1, y: -1 / (k * Ni), yu: 1 / (k * Ni)})
        c.eq({us: 1, um: -1, tr: 1}, {iy: -Ti})          # Ti dI/dt = u_s - u_m + track
        row[iy] = -k
        c.path("I.y", {iy: 1.0})
        c.init("I.y", {iy: 1.0}, 0.0, 0, True, forced=True)
    if "D" in ct:
        dx, dy = c.var("D.x"), c.var("D.y")
        T = max(Td / Nd, 1e-14)
        ed = {us: p["wd"], um: -1.0}
        if abs(Td) < EPS:
            c.eq({}, {dx: 1})
            c.eq({dy: 1})
        else:
            c.eq({**ed, dx: -1}, {dx: -T})
            c.eq({dy: 1, **{x: -Td / T * cf for x, cf in ed.items()}, dx: Td / T})
        row[dy] = row.get(dy, 0) - k
        c.path("D.x", {dx: 1.0})
        c.init("D.x", {dx: 1.0}, 0.0, 0, True, forced=True)
    merged = {}
    for x, cf in row.items():
        merged[x] = merged.get(x, 0) + cf
    c.eq(merged)
    md = c.mode("mid")
    if md in (None, "mid"):
        c.eq({y: 1, yu: -1})
        if md == "mid":
            c.guard({yu: 1.0}, -yMax, 1, "high")
            c.guard({yu: 1.0}, -yMin, -1, "low")
    elif md == "high":
        c.eq({y: 1}, None, [(-yMax, Const(1.0))])
        c.guard({yu: 1.0}, -yMax, -1, "mid")
    else:
        c.eq({y: 1}, None, [(-yMin, Const(1.0))])
        c.guard({yu: 1.0}, -yMin, 1, "mid")


def _tf(c, b, a):
    """MSL TransferFunction: controllable canonical form on x_scaled, states 0 at start."""
    na, nb = len(a), len(b)
    nx = na - 1
    bb = [0.0] * max(0, na - nb) + list(b)
    d = bb[0] / a[0]
    norm = math.sqrt(sum(x * x for x in a))
    a_end = a[-1] if abs(a[-1]) > 100 * EPS * norm else 1.0
    y, u = c.sig("y"), c.sig("u")
    if nx == 0:
        c.eq({y: 1, u: -d})
        return
    xs = [c.var(f"x_scaled[{i + 1}]") for i in range(nx)]
    row = {u: a_end}
    for i in range(nx):
        row[xs[i]] = row.get(xs[i], 0) - a[i + 1]
    c.eq(row, {xs[0]: -a[0]})
    for i in range(1, nx):
        c.eq({xs[i - 1]: 1}, {xs[i]: -1})
    out = {y: 1.0, u: -d}
    for i in range(nx):
        out[xs[i]] = out.get(xs[i], 0) - (bb[i + 1] - d * a[i + 1]) / a_end
    c.eq(out)
    for i in range(nx):
        c.init(f"x[{i + 1}]", {xs[i]: 1.0}, 0.0, 0, True, forced=True)
