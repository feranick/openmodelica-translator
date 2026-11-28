"""ref_stamp.py — equation stampers for the independent reference solver (MSL 4.0.0 components).

Extracted from ref.py so System, _Ctx, domain stampers (electrical, mechanical, thermal, three-phase,
AC machines, coolant hydraulics, control blocks) live in a dedicated module; ref.py re-exports them.
"""
from __future__ import annotations

import math

import numpy as np

from . import catalog as C
from . import refqs
from .ref_signals import (
    EPS,
    SQ2,
    Cascade,
    Const,
    Fn,
    Pulse,
    Ramp,
    RefError,
    Sine,
    Step,
    Table,
    _mm,
    _null_right,
    _rank_split,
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


def _heat_out(c: _Ctx, terms, port="heatPort"):
    """flow(heatPort) = -loss: the loss leaves as heat into the thermal network (a Cascade source)."""
    f = Cascade([(-cf, f1, f2) for cf, f1, f2 in terms], f"{c.e}.{port}")
    c.s.cascades.append(f)
    c.eq({c.flow(port): 1}, None, [(-1.0, f)])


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


def _init(c: _Ctx, name, functional):
    spec = c.k["inits"][name]
    value, given = c.d["inits"][name]
    c.init(name, functional, value, spec["priority"], given)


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


def _stamp_dc_machine(c: _Ctx):
    """MSL DC_PermanentMagnet (useSupport = false): pin_ap - strayLoad (v = 0) - ra - X; X - la - airgap - Y and the
    core conductance X - Y; Y - brush - pin_an. Airgap: vai = k w, tauElectrical = k i_la with k = ViNominal /
    wNominal (psi_e = 1). Rotor: Jr dw/dt = tauElectrical + flange.tau - friction torque - stray-load torque."""
    from .network import dcpm_vi_nominal
    p = c.p
    k = dcpm_vi_nominal(p) / p["wNominal"]
    a20 = p["alpha20a"]
    alpha = a20 / (1 + a20 * (p["TaRef"] - 293.15))
    thermal = bool(c.d.get("enabled"))
    ap, an, fl = "pin_ap", "pin_an", "flange"
    va, ia, X, L, Y = c.var("va"), c.var("ia"), c.var("nX"), c.var("nL"), c.var("nY")
    ila, icore, w, phi, tauE = c.var("la.i"), c.var("core.i"), c.var("wMechanical"), c.var("phiMechanical"), c.var("tauElectrical")
    Ta, Ract = c.var("Ta"), c.var("Ra_actual")
    c.eq({c.flow(ap): 1, ia: -1})
    c.eq({c.flow(ap): 1, c.flow(an): 1})
    c.eq({va: 1, c.pot(ap): -1, c.pot(an): 1})
    if thermal:
        c.eq({Ta: 1, c.pot("heatPortArmature"): -1})
    else:
        c.eq({Ta: 1}, None, [(-p["TaOperational"], Const(1.0))])
    c.eq({Ract: 1, Ta: -p["Ra"] * alpha}, None, [(-p["Ra"] * (1 - alpha * p["TaRef"]), Const(1.0))])
    R = p["Ra"] * (1 + alpha * ((p["TaOperational"] if not thermal else p["TaRef"]) - p["TaRef"]))
    if thermal and alpha != 0:
        c.approx("armature resistance follows the heat port's temperature (two-way coupling)")
    c.eq({c.pot(ap): 1, X: -1, ia: -R})
    c.eq({X: 1, L: -1}, {ila: -p["La"]})
    c.eq({L: 1, Y: -1, w: -k})
    VRef = p.get("VRef_core") or dcpm_vi_nominal(p)
    Gc = p["PRef_core"] / VRef ** 2 if p["PRef_core"] > 0 else 0.0
    c.eq({icore: 1, X: -Gc, Y: Gc})
    c.eq({ia: 1, ila: -1, icore: -1})
    Vb = p["V_brush"]
    IL = p.get("ILinear_brush") or 0.01 * p["IaNominal"]
    one = c.var("one")
    c.eq({one: 1}, None, [(-1.0, Const(1.0))])
    vbr = {}
    if Vb > 0:
        md = c.mode("mid")
        if md in (None, "mid"):
            c.eq({Y: 1, c.pot(an): -1, ia: -Vb / IL})
            vbr = {ia: Vb / IL}
            if md == "mid":
                c.guard({ia: 1.0}, -IL, 1, "high")
                c.guard({ia: 1.0}, IL, -1, "low")
        else:
            sg = 1.0 if md == "high" else -1.0
            c.eq({Y: 1, c.pot(an): -1}, None, [(-sg * Vb, Const(1.0))])
            c.guard({ia: 1.0}, -sg * IL, -sg, "mid")
            vbr = None                                # constant drop: loss = V |ia|
            vb_sign = sg
    else:
        c.eq({Y: 1, c.pot(an): -1})
    wRef = p.get("wRef_friction") or p["wNominal"]
    cf = p["PRef_friction"] / wRef / wRef if p["PRef_friction"] > 0 else 0.0
    if p["PRef_friction"] > 0 and abs(p["power_w_friction"] - 1.0) > 1e-12:
        c.approx("friction torque ~ w^(power_w - 1) (linear only for power_w = 1)")
    if p["PRef_strayLoad"] > 0:
        c.approx("stray-load torque ~ i^2")
    c.eq({phi: 1, c.pot(fl): -1})
    c.eq({w: 1}, {phi: -1})
    c.eq({tauE: 1, ila: -k})
    c.eq({tauE: 1, c.flow(fl): 1, w: -cf}, {w: -p["Jr"]})
    vb = vbr if vbr is not None else {}
    quads = {"lossPowerArmature": [(R, {ia: 1.0}, {ia: 1.0})],
             "lossPowerCore": [(Gc, {X: 1.0, Y: -1.0}, {X: 1.0, Y: -1.0})],
             "lossPowerFriction": [(cf, {w: 1.0}, {w: 1.0})],
             "lossPowerBrush": [(1.0, vb, {ia: 1.0})] if vb else
                               ([(vb_sign * Vb, {ia: 1.0}, {one: 1.0})] if vbr is None else [(0.0, {ia: 1.0}, {ia: 1.0})]),
             "lossPowerStrayLoad": [(0.0, {ia: 1.0}, {ia: 1.0})]}
    quads["lossPowerTotal"] = [t for v in quads.values() for t in v]
    quads["powerArmature"] = [(1.0, {va: 1.0}, {ia: 1.0})]
    quads["powerMechanical"] = [(-1.0, {w: 1.0}, {c.flow(fl): 1.0})]
    for v, q in quads.items():
        c.s.products[f"{c.e}.{C.var_path('dc_machine', v)}"] = q
    for v, x in (("va", va), ("ia", ia), ("wMechanical", w), ("phiMechanical", phi), ("tauElectrical", tauE),
                 ("Ta", Ta), ("Ra_actual", Ract)):
        c.path(C.var_path("dc_machine", v), {x: 1.0})
    c.path("tauShaft", {c.flow(fl): -1.0})
    c.path("la.i", {ila: 1.0})
    if thermal:
        heat = {"heatPortArmature": quads["lossPowerArmature"], "heatPortCore": quads["lossPowerCore"],
                "heatPortFriction": quads["lossPowerFriction"], "heatPortBrush": quads["lossPowerBrush"],
                "heatPortStrayLoad": quads["lossPowerStrayLoad"], "heatPortPermanentMagnet": [(0.0, {ia: 1.0}, {ia: 1.0})]}
        for h in C.DCPM_HEAT:
            _heat_out(c, heat[h], h)
    _init(c, "ia0", {ia: 1.0})
    _init(c, "w0", {w: 1.0})
    _init(c, "phi0", {phi: 1.0})


# ------------------------------------------------------------------------------------------- three-phase parts
POLY = {"ac_voltage", "star", "delta", "plug_to_pin", "ac_resistor", "ac_inductor", "ac_capacitor", "ac_current_rms",
        "ac_voltage_rms", "ac_power"}


def _ph(port, k):
    return f"{port}.pin[{k}]"


def _sig_used(c, port):
    """Whether a signal output drives any input (then a post-computed output cannot stand in for it)."""
    net = c.net
    tid = net.signal_of.get(f"{c.e}.{port}")
    return any(v == tid and ep != f"{c.e}.{port}" and net.port_type(ep) == "in" for ep, v in net.signal_of.items())


def _clarke(f3):
    """Space phasor (alpha, beta) of three phase functionals: 2/3 (x1 - x2/2 - x3/2), 2/3 sqrt(3)/2 (x2 - x3)."""
    a, b = {}, {}
    for cf, f in zip((2 / 3, -1 / 3, -1 / 3), f3):
        for x, v in f.items():
            a[x] = a.get(x, 0.0) + cf * v
    for cf, f in zip((0.0, 3 ** 0.5 / 3, -3 ** 0.5 / 3), f3):
        for x, v in f.items():
            b[x] = b.get(x, 0.0) + cf * v
    return a, b


def _stamp_poly(c: _Ctx):
    kn, p = c.d["kind"], c.p
    if kn in ("ac_voltage", "ac_resistor", "ac_inductor", "ac_capacitor"):
        mods = C.KINDS[kn]["mods"]
        for k in range(1, 4):
            v, i = c.var(f"v[{k}]"), c.var(f"i[{k}]")
            a, b = _ph("plug_p", k), _ph("plug_n", k)
            c.eq({v: 1, c.pot(a): -1, c.pot(b): 1})
            c.eq({i: 1, c.flow(a): -1})
            c.eq({c.flow(a): 1, c.flow(b): 1})
            c.path(f"v[{k}]", {v: 1.0})
            c.path(f"i[{k}]", {i: 1.0})
            if kn == "ac_voltage":
                c.eq({v: 1}, None, [(-1.0, Sine(mods["V"](p)[k - 1], p["f"], mods["phase"](p)[k - 1]))])
            elif kn == "ac_resistor":
                c.eq({v: 1, i: -p["R"]})
            elif kn == "ac_inductor":
                c.eq({v: 1}, {i: -p["L"]})
                _init_phase(c, "i0", k, {i: 1.0})
            else:
                c.eq({i: 1}, {v: -p["C"]})
                _init_phase(c, "v0", k, {v: 1.0})
    elif kn == "star":
        for k in range(1, 4):
            c.eq({c.pot(_ph("plug_p", k)): 1, c.pot("pin_n"): -1})
        c.eq({c.flow("pin_n"): 1, **{c.flow(_ph("plug_p", k)): 1 for k in range(1, 4)}})
    elif kn == "delta":
        for j in range(1, 4):
            nxt = j % 3 + 1
            c.eq({c.pot(_ph("plug_n", j)): 1, c.pot(_ph("plug_p", nxt)): -1})
            c.eq({c.flow(_ph("plug_n", j)): 1, c.flow(_ph("plug_p", nxt)): 1})
    elif kn == "plug_to_pin":
        k = int(p["k"])
        c.eq({c.pot(_ph("plug_p", k)): 1, c.pot("pin_p"): -1})
        c.eq({c.flow(_ph("plug_p", k)): 1, c.flow("pin_p"): 1})
        for j in range(1, 4):
            if j != k:
                c.eq({c.flow(_ph("plug_p", j)): 1})
    elif kn in ("ac_current_rms", "ac_voltage_rms"):
        out = "I" if kn == "ac_current_rms" else "V"
        fs = []
        for k in range(1, 4):
            a, b = _ph("plug_p", k), _ph("plug_n", k)
            if kn == "ac_current_rms":
                c.eq({c.pot(a): 1, c.pot(b): -1})
                c.eq({c.flow(a): 1, c.flow(b): 1})
                fs.append({c.flow(a): 1.0})
            else:
                c.eq({c.flow(a): 1})
                c.eq({c.flow(b): 1})
                fs.append({c.pot(a): 1.0, c.pot(b): -1.0})
        c.eq({c.sig(out): 1})                        # stand-in: the output is computed afterwards
        c.s.funcs[c.net.mpath(f"{c.e}.{out}")] = ("rms", fs)
        if _sig_used(c, out):
            c.approx("a quasi-RMS value driving other blocks (nonlinear)")
    elif kn == "ac_power":
        vs, is_ = [], []
        for k in range(1, 4):
            a, ni, nv = _ph("plug_p", k), _ph("plug_ni", k), _ph("plug_nv", k)
            c.eq({c.pot(a): 1, c.pot(ni): -1})
            c.eq({c.flow(a): 1, c.flow(ni): 1})
            c.eq({c.flow(nv): 1})
            vs.append({c.pot(a): 1.0, c.pot(nv): -1.0})
            is_.append({c.flow(a): 1.0})
        va, vb = _clarke(vs)
        ia, ib = _clarke(is_)
        c.eq({c.sig("P"): 1})
        c.eq({c.sig("Q"): 1})
        c.s.products[c.net.mpath(f"{c.e}.P")] = [(1.5, va, ia), (1.5, vb, ib)]
        c.s.products[c.net.mpath(f"{c.e}.Q")] = [(-1.5, va, ib), (1.5, vb, ia)]
        if _sig_used(c, "P") or _sig_used(c, "Q"):
            c.approx("electrical power driving other blocks (nonlinear)")


def _init_phase(c: _Ctx, name, k, functional):
    value, given = c.d["inits"][name]
    v = value[k - 1] if isinstance(value, list) else value
    c.init(f"{name}[{k}]", functional, v, c.k["inits"][name]["priority"], given)


# ------------------------------------------------------------------------------------------- AC machines and drives
AC_PARTS = {"im_core", "pmsm_core", "pmsm_damper_core", "terminal_box", "vf_controller", "signal_ac_voltage",
            "signal_ac_current", "dq_to_three_phase"}


def _stamp_ac(c: _Ctx):
    """Until the nonlinear reference (V3.3): the machines and the drives' blocks get stand-ins with their states
    (three stator currents, two rotor currents, speed and angle; the V/f integrator), enough for the choice of
    fixed initial values and the singularity check, never for numbers."""
    kn, p = c.d["kind"], c.p
    if kn == "terminal_box":
        for k in range(1, 4):
            sp, su = _ph("plug_sp", k), _ph("plugSupply", k)
            c.eq({c.pot(sp): 1, c.pot(su): -1})
            if p["terminal"] == "Y":
                c.eq({c.flow(sp): 1, c.flow(su): 1})
            else:
                prev = _ph("plug_sn", (k - 2) % 3 + 1)        # delta: plug_sn[j] joins plug_sp[j + 1]
                c.eq({c.pot(prev): 1, c.pot(sp): -1})
                c.eq({c.flow(sp): 1, c.flow(su): 1, c.flow(prev): 1})
        if p["terminal"] == "Y":
            c.eq({c.pot(_ph("plug_sn", 1)): 1, c.pot(_ph("plug_sn", 2)): -1})
            c.eq({c.pot(_ph("plug_sn", 2)): 1, c.pot(_ph("plug_sn", 3)): -1})
            c.eq({c.pot(_ph("plug_sn", 1)): 1, c.pot("starpoint"): -1})
            c.eq({c.flow("starpoint"): 1, **{c.flow(_ph("plug_sn", k)): 1 for k in range(1, 4)}})
        else:
            c.eq({c.pot("starpoint"): 1})      # no star point in delta (its node, unconnected, carries no current)
        return
    if kn in ("signal_ac_voltage", "signal_ac_current"):
        x = "v" if kn == "signal_ac_voltage" else "i"
        for k in range(1, 4):
            v, i = c.var(f"v[{k}]"), c.var(f"i[{k}]")
            a, b = _ph("plug_p", k), _ph("plug_n", k)
            c.eq({v: 1, c.pot(a): -1, c.pot(b): 1})
            c.eq({i: 1, c.flow(a): -1})
            c.eq({c.flow(a): 1, c.flow(b): 1})
            c.eq({v if x == "v" else i: 1, c.sig(f"{x}[{k}]"): -1})
            c.path(f"v[{k}]", {v: 1.0})
            c.path(f"i[{k}]", {i: 1.0})
        return
    if kn == "vf_controller":
        _stamp_vf(c)
        return
    if kn == "dq_to_three_phase":
        _stamp_dq3(c)
        return
    _stamp_machine(c)


PHI3 = [k * 2 * math.pi / 3 for k in range(3)]       # symmetricOrientation(3)


def _alpha(a20, Tref):
    return a20 / (1 + a20 * (Tref - 293.15))


def _stamp_vf(c: _Ctx):
    """MSL VfController: der(x) = 2 pi u; amplitude = sqrt(2) VNominal (|u| < fNominal ? |u|/fNominal : 1);
    y[k] = amplitude sin(x - (k-1) 2 pi/3)."""
    p = c.p
    x, am, u = c.var("x"), c.var("amplitude"), c.sig("u")
    VN, fN = p["VNominal"], p["fNominal"]
    c.eq({u: 2 * math.pi}, {x: -1})
    c.eq({am: 1}, None, None, (lambda v, VN=VN, fN=fN: -SQ2 * VN * (abs(v[0]) / fN if abs(v[0]) < fN else 1.0), [u]))
    for k in range(1, 4):
        th = -PHI3[k - 1]
        c.eq({c.sig(f"y[{k}]"): 1}, None, None, (lambda v, th=th: -v[0] * math.sin(v[1] + th), [am, x]))
    c.path("x", {x: 1.0})
    c.path("amplitude", {am: 1.0})
    c.init("x", {x: 1.0}, 0.0, 0, True, forced=True)


def _stamp_dq3(c: _Ctx):
    """MSL DQToThreePhase: y[k] = sqrt(2) (d cos(phi_k - p phi) + q sin(phi_k - p phi)), phi_k = (k-1) 2 pi/3."""
    pp = c.p["p"]
    d, q, ph = c.sig("d"), c.sig("q"), c.sig("phi")
    for k in range(1, 4):
        th = PHI3[k - 1]
        c.eq({c.sig(f"y[{k}]"): 1}, None, None,
             (lambda v, th=th: -SQ2 * (v[0] * math.cos(th - pp * v[2]) + v[1] * math.sin(th - pp * v[2])), [d, q, ph]))


def _clarke_rows(xs):
    """(alpha, beta, zero) functionals of three phase variables (MSL: 2/3 sum x_k (cos, sin)(phi_k); sum/3)."""
    a = {x: 2 / 3 * math.cos(th) for x, th in zip(xs, PHI3)}
    b = {x: 2 / 3 * math.sin(th) for x, th in zip(xs, PHI3)}
    z = {x: 1 / 3 for x in xs}
    return a, b, z


def _loss_torque(PRef, wRef, power_w, w, factor=1.0):
    """The MSL loss torques (Friction, StrayLoad, PermanentMagnetLosses) on the flange: tauRef sign(w) (|w|/wRef)^pw,
    friction linear below 0.001 wRef."""
    if PRef <= 0:
        return 0.0
    tauRef = PRef / wRef
    return factor * tauRef * math.copysign(1.0, w) * (abs(w) / wRef) ** power_w


def _friction_torque(PRef, wRef, power_w, w):
    if PRef <= 0:
        return 0.0
    tauRef = PRef / wRef
    wL = 0.001 * wRef
    if abs(w) > wL:
        return tauRef * math.copysign(1.0, w) * (abs(w) / wRef) ** power_w
    return tauRef * (wL / wRef) ** power_w * w / wL


def _stamp_machine(c: _Ctx):
    """IM_SquirrelCage and SM_PermanentMagnet, written independently of MSL's structure (same equations):
    stator phases -> Rs (Ts) -> space phasor u = 2/3 sum u_k e^(j phi_k), zero sequence u0 = Lszero d i0/dt; core
    conductance Gc = PRef/(3 VRef^2) across u; stray inductance Lssigma; airgap. IM: stator frame, states the stray
    current i_L and the rotor current i_r (stator frame): u - Gc... ; Lm d(i_L + i_r)/dt + Lrsigma d i_r/dt
    + Rr i_r - p w J (Lm (i_L + i_r) + Lrsigma i_r) = 0. PMSM: rotor frame (gamma = p phi), states i_dq (and the
    damper's i_D); psi = (Lmd (i_d + Ie - i_Dd), Lmq (i_q - i_Dq)). Torque 3/2 p (i x psi); loss torques of
    friction, stray load and the magnet; rotor inertia Jr. Nonlinear terms: the rotation, speed x flux, torque,
    the loss torques, temperature-dependent resistances."""
    kn, p = c.d["kind"], c.p
    pp = p["p"]
    m3 = (1, 2, 3)
    th = c.d.get("enabled", set())
    a_s = _alpha(p["alpha20s"], p["TsRef"])
    ws = 2 * math.pi * p["fsNominal"]
    # stator: phases
    vs = [c.var(f"vs[{k}]") for k in m3]
    is_ = [c.var(f"is[{k}]") for k in m3]
    u = [c.var(f"u[{k}]") for k in m3]
    for k, v_, i_, u_ in zip(m3, vs, is_, u):
        a, b = _ph("plug_sp", k), _ph("plug_sn", k)
        c.eq({v_: 1, c.pot(a): -1, c.pot(b): 1})
        c.eq({i_: 1, c.flow(a): -1})
        c.eq({c.flow(a): 1, c.flow(b): 1})
        hp = f"heatPortStatorWinding{k}"
        if hp in th and a_s != 0:
            T = c.pot(hp)
            c.eq({u_: 1, v_: -1}, None, None,
                 (lambda v, R=p["Rs"], a_=a_s, Tr=p["TsRef"]: R * (1 + a_ * (v[1] - Tr)) * v[0], [i_, T]))
        else:
            Tk = c.pot(hp) if hp in th else None
            R = p["Rs"] * (1 + a_s * (p["TsOperational"] - p["TsRef"])) if Tk is None else p["Rs"]
            c.eq({u_: 1, v_: -1, i_: R})
        c.path(f"vs[{k}]", {v_: 1.0})
        c.path(f"is[{k}]", {i_: 1.0})
        _init_phase(c, "is0", k, {i_: 1.0})
    ua, ub, u0 = c.var("u_a"), c.var("u_b"), c.var("u0")
    ia, ib, i0 = c.var("i_a"), c.var("i_b"), c.var("i0")
    for x, f_ in zip((ua, ub, u0), _clarke_rows(u)):
        c.eq({x: 1, **{k_: -v_ for k_, v_ in f_.items()}})
    for x, f_ in zip((ia, ib, i0), _clarke_rows(is_)):
        c.eq({x: 1, **{k_: -v_ for k_, v_ in f_.items()}})
    Ls0 = p.get("Lszero") or p["Lssigma"]
    c.eq({u0: 1}, {i0: -Ls0})
    c.path("i_0_s", {i0: -1.0})
    Gc = 0.0
    if (p.get("PRef_statorCore") or 0) > 0:
        Gc = p["PRef_statorCore"] / (3 * p["VRef_statorCore"] ** 2)
    iLa, iLb = c.var("airGap.i_ss[1]"), c.var("airGap.i_ss[2]")
    Lsig = p["Lssigma"]
    phi, w = c.var("phiMechanical"), c.var("wMechanical")
    tau = c.var("tauElectrical")
    if kn == "im_core":
        Lm, Lr, Rr = p["Lm"], p["Lrsigma"], p["Rr"]
        a_r = _alpha(p["alpha20r"], p["TrRef"])
        ira, irb = c.var("airGap.i_rs[1]"), c.var("airGap.i_rs[2]")
        # i_sp = i_L + Gc u
        c.eq({ia: 1, iLa: -1, ua: -Gc})
        c.eq({ib: 1, iLb: -1, ub: -Gc})
        # u = Lssigma d i_L/dt + Lm d(i_L + i_r)/dt
        c.eq({ua: 1}, {iLa: -(Lsig + Lm), ira: -Lm})
        c.eq({ub: 1}, {iLb: -(Lsig + Lm), irb: -Lm})
        # rotor in the stator frame
        rot_hp = "heatPortRotorWinding" in th
        Trw = c.pot("heatPortRotorWinding") if rot_hp else None
        RrOp = Rr * (1 + a_r * (p["TrOperational"] - p["TrRef"])) if not rot_hp else Rr

        def rotor(v, comp, Lm=Lm, Lr=Lr, Rr=RrOp, a_r=a_r if rot_hp else 0.0, Tr=p["TrRef"], pp=pp):
            iL1, iL2, ir1, ir2, w_ = v[:5]
            R_ = Rr * (1 + a_r * (v[5] - Tr)) if len(v) > 5 else Rr
            we = pp * w_
            psi1, psi2 = Lm * (iL1 + ir1) + Lr * ir1, Lm * (iL2 + ir2) + Lr * ir2
            # - we J psi: J = [[0, -1], [1, 0]] -> (we psi2, -we psi1)
            return (R_ * ir1 + we * psi2) if comp == 0 else (R_ * ir2 - we * psi1)
        deps = [iLa, iLb, ira, irb, w] + ([Trw] if rot_hp and a_r != 0 else [])
        c.eq({}, {iLa: Lm, ira: Lm + Lr}, None, (lambda v: rotor(v, 0), deps))
        c.eq({}, {iLb: Lm, irb: Lm + Lr}, None, (lambda v: rotor(v, 1), deps))
        # torque 3/2 p Lm (iL_b ir_a - iL_a ir_b)
        c.eq({tau: 1}, None, None, (lambda v, k_=1.5 * pp * Lm: -k_ * (v[1] * v[2] - v[0] * v[3]), [iLa, iLb, ira, irb]))
        psa, psb = c.var("airGap.psi_ms[1]"), c.var("airGap.psi_ms[2]")
        c.eq({psa: 1, iLa: -Lm, ira: -Lm})
        c.eq({psb: 1, iLb: -Lm, irb: -Lm})
        c.path("airGap.psi_ms[1]", {psa: 1.0})
        c.path("airGap.psi_ms[2]", {psb: 1.0})
        c.path("airGap.i_ms[1]", {iLa: 1.0, ira: 1.0})
        c.path("airGap.i_ms[2]", {iLb: 1.0, irb: 1.0})
        c.path("airGap.i_ss[1]", {iLa: 1.0})
        c.path("airGap.i_ss[2]", {iLb: 1.0})
        # MSL's ir: the cage current in the rotor frame = -R(gamma)^T i_rs
        c.func("ir[1]", lambda a1, a2, f_, pp=pp: -(np.cos(pp * f_) * a1 + np.sin(pp * f_) * a2), [ira, irb, phi])
        c.func("ir[2]", lambda a1, a2, f_, pp=pp: -(-np.sin(pp * f_) * a1 + np.cos(pp * f_) * a2), [ira, irb, phi])
        # initial cage currents: the rotor-frame value at the initial angle
        g0 = pp * c.d["inits"]["phi0"][0]
        for k, (ca, cb) in enumerate(((-math.cos(g0), -math.sin(g0)), (math.sin(g0), -math.cos(g0))), 1):
            _init_phase(c, "ir0", k, {ira: ca, irb: cb})
        rot_loss = lambda a1, a2, R_=RrOp: 1.5 * R_ * (a1 ** 2 + a2 ** 2)
        rot_deps = [ira, irb]
    else:
        Lmd, Lmq = p["Lmd"], p["Lmq"]
        Ie = SQ2 * p["VsOpenCircuit"] / (Lmd * ws)
        dmp = kn == "pmsm_damper_core"
        idd, iqq = c.var("airGap.i_sr[1]"), c.var("airGap.i_sr[2]")
        if dmp:
            iDd, iDq = c.var("iD[1]"), c.var("iD[2]")
            Rd, Rq = p["Rrd"], p.get("Rrq") or p["Rrd"]
            Ld, Lq = p["Lrsigmad"], p.get("Lrsigmaq") or p["Lrsigmad"]
            a_r = _alpha(p["alpha20r"], p["TrRef"])
            fr = 1 + a_r * (p["TrOperational"] - p["TrRef"])
            # damper: Lmd d(i_d - i_Dd)/dt = R_D i_Dd + L_D d i_Dd/dt (rotor-side voltage d psi_mr/dt)
            c.eq({iDd: -Rd * fr}, {idd: Lmd, iDd: -(Lmd + Ld)})
            c.eq({iDq: -Rq * fr}, {iqq: Lmq, iDq: -(Lmq + Lq)})
            c.path("ir[1]", {iDd: -1.0})
            c.path("ir[2]", {iDq: -1.0})
            _init_phase(c, "ir0", 1, {iDd: -1.0})
            _init_phase(c, "ir0", 2, {iDq: -1.0})
        # stator in the rotor frame: R^T u = Lssigma (i' + we J i) + psi' + we J psi
        bd = {idd: -(Lsig + Lmd)}
        bq = {iqq: -(Lsig + Lmq)}
        if dmp:
            bd[iDd] = Lmd
            bq[iDq] = Lmq

        def stat(v, comp, Lmd=Lmd, Lmq=Lmq, Ie=Ie, Lsig=Lsig, pp=pp, dmp=dmp):
            id_, iq_, w_ = v[:3]
            Dd, Dq = (v[3], v[4]) if dmp else (0.0, 0.0)
            we = pp * w_
            psd, psq = Lmd * (id_ + Ie - Dd), Lmq * (iq_ - Dq)
            # J x = (-x2, x1)
            if comp == 0:
                return -we * (-(Lsig * iq_) - psq)
            return -we * (Lsig * id_ + psd)
        vd, vq = c.var("v_d"), c.var("v_q")
        deps = [idd, iqq, w] + ([iDd, iDq] if dmp else [])
        c.eq({vd: 1}, bd, None, (lambda v: stat(v, 0), deps))
        c.eq({vq: 1}, bq, None, (lambda v: stat(v, 1), deps))
        # the rotation between the frames, written in the direction the network drives: a voltage-fed machine
        # (orientation "v": v_dq = R^T u, i_sp = R i_dq) or a current-fed one ("c": u = R v_dq, i_dq = R^T i_L)
        rot = lambda a1, a2, g: (math.cos(g) * a1 - math.sin(g) * a2, math.sin(g) * a1 + math.cos(g) * a2)
        rotT = lambda a1, a2, g: (math.cos(g) * a1 + math.sin(g) * a2, -math.sin(g) * a1 + math.cos(g) * a2)
        if c.s.orient.get(c.e, "v") == "v":
            for k_, x in enumerate((vd, vq)):
                c.eq({x: -1}, None, None, (lambda v, k_=k_, pp=pp: rotT(v[0], v[1], pp * v[2])[k_], [ua, ub, phi]))
            # i_sp = R i_dq + Gc u (the stray current in the stator frame)
            for k_, (x, ux) in enumerate(((ia, ua), (ib, ub))):
                c.eq({x: 1, ux: -Gc}, None, None, (lambda v, k_=k_, pp=pp: -rot(v[0], v[1], pp * v[2])[k_], [idd, iqq, phi]))
        else:
            for k_, x in enumerate((ua, ub)):
                c.eq({x: 1}, None, None, (lambda v, k_=k_, pp=pp: -rot(v[0], v[1], pp * v[2])[k_], [vd, vq, phi]))
            c.eq({iLa: 1, ia: -1, ua: Gc})
            c.eq({iLb: 1, ib: -1, ub: Gc})
            for k_, x in enumerate((idd, iqq)):
                c.eq({x: 1}, None, None, (lambda v, k_=k_, pp=pp: -rotT(v[0], v[1], pp * v[2])[k_], [iLa, iLb, phi]))

        def torque(v, Lmd=Lmd, Lmq=Lmq, Ie=Ie, pp=pp, dmp=dmp):
            id_, iq_ = v[0], v[1]
            Dd, Dq = (v[2], v[3]) if dmp else (0.0, 0.0)
            return -1.5 * pp * (iq_ * Lmd * (id_ + Ie - Dd) - id_ * Lmq * (iq_ - Dq))
        c.eq({tau: 1}, None, None, (torque, [idd, iqq] + ([iDd, iDq] if dmp else [])))
        psd_, psq_ = c.var("airGap.psi_mr[1]"), c.var("airGap.psi_mr[2]")
        c.eq({psd_: 1, idd: -Lmd, **({iDd: Lmd} if dmp else {})}, None, [(-Lmd * Ie, Const(1.0))])
        c.eq({psq_: 1, iqq: -Lmq, **({iDq: Lmq} if dmp else {})})
        c.path("airGap.psi_mr[1]", {psd_: 1.0})
        c.path("airGap.psi_mr[2]", {psq_: 1.0})
        c.path("airGap.i_sr[1]", {idd: 1.0})
        c.path("airGap.i_sr[2]", {iqq: 1.0})
        if dmp:
            c.func("airGap.i_mr[1]", lambda a1, a2, Ie=Ie: a1 + Ie - a2, [idd, iDd])
            c.path("airGap.i_mr[2]", {iqq: 1.0, iDq: -1.0})
        else:
            c.func("airGap.i_mr[1]", lambda a1, Ie=Ie: a1 + Ie, [idd])
            c.path("airGap.i_mr[2]", {iqq: 1.0})
        c.func("airGap.i_ss[1]", lambda a1, a2, f_, pp=pp: np.cos(pp * f_) * a1 - np.sin(pp * f_) * a2, [idd, iqq, phi])
        c.func("airGap.i_ss[2]", lambda a1, a2, f_, pp=pp: np.sin(pp * f_) * a1 + np.cos(pp * f_) * a2, [idd, iqq, phi])
        if c.s.orient.get(c.e, "v") == "v":
            for k_, x in enumerate((iLa, iLb)):
                c.eq({x: 1}, None, None, (lambda v, k_=k_, pp=pp: -rot(v[0], v[1], pp * v[2])[k_], [idd, iqq, phi]))
        if dmp:
            rot_loss = lambda a1, a2, Rd=Rd * fr, Rq=Rq * fr: 1.5 * (Rd * a1 ** 2 + Rq * a2 ** 2)
            rot_deps = [iDd, iDq]
        else:
            rot_loss, rot_deps = None, []
    # mechanics: Jr dw/dt = tau + flange.tau - friction - stray - magnet losses
    c.eq({phi: 1, c.pot("flange"): -1})
    c.eq({w: 1}, {phi: -1})
    fr_ = (p["PRef_friction"], p.get("wRef_friction") or ws / pp, p["power_w_friction"])
    st_ = (p.get("PRef_strayLoad") or 0.0, p.get("IRef_strayLoad") or 1.0, p.get("wRef_strayLoad") or ws / pp,
           p.get("power_w_strayLoad") or 1.0)
    pm_ = (p.get("PRef_pm") or 0.0, p.get("IRef_pm") or 1.0, p.get("wRef_pm") or ws / pp)

    def losses_t(v):
        w_, i1, i2, i3 = v
        irms2 = (i1 * i1 + i2 * i2 + i3 * i3) / 3
        tf = _friction_torque(fr_[0], fr_[1], fr_[2], w_)
        ts = _loss_torque(st_[0], st_[2], st_[3], w_, irms2 / st_[1] ** 2)
        tp = _loss_torque(pm_[0], pm_[2], 1.0, w_, (math.sqrt(irms2) / pm_[1]) ** 2) if pm_[0] > 0 else 0.0
        return tf, ts, tp
    c.eq({tau: -1, c.flow("flange"): -1}, {w: p["Jr"]}, None, (lambda v: sum(losses_t(v)), [w] + is_))
    c.path("phiMechanical", {phi: 1.0})
    c.path("wMechanical", {w: 1.0})
    c.path("tauElectrical", {tau: 1.0})
    c.path("tauShaft", {c.flow("flange"): -1.0})
    _init(c, "w0", {w: 1.0})
    _init(c, "phi0", {phi: 1.0})
    # power balance (MSL powerBalance.*) as outputs
    Rs_op = p["Rs"] * (1 + a_s * (p["TsOperational"] - p["TsRef"]))
    cl = [(1.5 * Gc, {ua: 1.0}, {ua: 1.0}), (1.5 * Gc, {ub: 1.0}, {ub: 1.0})]
    va, vb, _ = _clarke_rows(vs)
    pr = c.s.products
    pr[f"{c.e}.powerBalance.powerStator"] = [(1.5, va, {ia: 1.0}), (1.5, vb, {ib: 1.0})]
    pr[f"{c.e}.powerBalance.powerMechanical"] = [(-1.0, {w: 1.0}, {c.flow("flange"): 1.0})]
    pr[f"{c.e}.powerBalance.lossPowerStatorWinding"] = [(Rs_op, {x: 1.0}, {x: 1.0}) for x in is_]
    pr[f"{c.e}.powerBalance.lossPowerStatorCore"] = cl
    pr[f"{c.e}.powerBalance.lossPowerRotorCore"] = [(0.0, {w: 1.0}, {w: 1.0})]
    c.func("powerBalance.lossPowerFriction", lambda w_: np.vectorize(lambda x: _friction_torque(*fr_, x) * x)(w_), [w])
    c.func("powerBalance.lossPowerStrayLoad",
           lambda w_, i1, i2, i3: np.vectorize(lambda x, a, b, d: _loss_torque(st_[0], st_[2], st_[3], x,
                                                                            (a * a + b * b + d * d) / 3 / st_[1] ** 2) * x)(w_, i1, i2, i3),
           [w] + is_)
    if kn != "im_core":
        c.func("powerBalance.lossPowerPermanentMagnet",
               lambda w_, i1, i2, i3: np.vectorize(lambda x, a, b, d: (_loss_torque(pm_[0], pm_[2], 1.0, x,
                                                                                    (a * a + b * b + d * d) / 3 / pm_[1] ** 2) if pm_[0] > 0 else 0.0) * x)(w_, i1, i2, i3),
               [w] + is_)
    if rot_loss is not None:
        c.func("powerBalance.lossPowerRotorWinding", rot_loss, rot_deps)
    parts = ["lossPowerStatorWinding", "lossPowerStatorCore", "lossPowerFriction", "lossPowerStrayLoad"]
    parts += (["lossPowerRotorWinding"] if rot_loss is not None else []) + (["lossPowerPermanentMagnet"] if kn != "im_core" else [])
    deps_all = sorted(set([w, ua, ub] + is_ + rot_deps))

    def total(*cols, deps_all=deps_all):
        v = dict(zip(deps_all, cols))
        out = Rs_op * (v[is_[0]] ** 2 + v[is_[1]] ** 2 + v[is_[2]] ** 2) + 1.5 * Gc * (v[ua] ** 2 + v[ub] ** 2)
        out = out + np.vectorize(lambda x: _friction_torque(*fr_, x) * x)(v[w])
        irms2 = (v[is_[0]] ** 2 + v[is_[1]] ** 2 + v[is_[2]] ** 2) / 3
        out = out + np.vectorize(lambda x, r2: _loss_torque(st_[0], st_[2], st_[3], x, r2 / st_[1] ** 2) * x)(v[w], irms2)
        if kn != "im_core" and pm_[0] > 0:
            out = out + np.vectorize(lambda x, r2: _loss_torque(pm_[0], pm_[2], 1.0, x, r2 / pm_[1] ** 2) * x)(v[w], irms2)
        if rot_loss is not None:
            out = out + rot_loss(*[v[d] for d in rot_deps])
        return out
    c.func("powerBalance.lossPowerTotal", total, deps_all)
    # heat ports: the losses leave as heat (nonlinear terms)
    if th:
        for k, i_ in zip(m3, is_):
            hp = f"heatPortStatorWinding{k}"
            if a_s != 0:
                c.eq({c.flow(hp): 1}, None, None,
                     (lambda v, R=p["Rs"], a_=a_s, Tr=p["TsRef"]: R * (1 + a_ * (v[1] - Tr)) * v[0] ** 2, [i_, c.pot(hp)]))
            else:
                c.eq({c.flow(hp): 1}, None, None, (lambda v, R=p["Rs"]: R * v[0] ** 2, [i_]))
        c.eq({c.flow("heatPortStatorCore"): 1}, None, None, (lambda v, G=Gc: 1.5 * G * (v[0] ** 2 + v[1] ** 2), [ua, ub]))
        c.eq({c.flow("heatPortRotorCore"): 1})
        c.eq({c.flow("heatPortFriction"): 1}, None, None, (lambda v: _friction_torque(*fr_, v[0]) * v[0], [w]))
        c.eq({c.flow("heatPortStrayLoad"): 1}, None, None,
             (lambda v: _loss_torque(st_[0], st_[2], st_[3], v[0], (v[1] ** 2 + v[2] ** 2 + v[3] ** 2) / 3 / st_[1] ** 2) * v[0],
              [w] + is_))
        if "heatPortPermanentMagnet" in c.k["ports"]:
            c.eq({c.flow("heatPortPermanentMagnet"): 1}, None, None,
                 (lambda v: (_loss_torque(pm_[0], pm_[2], 1.0, v[0], (v[1] ** 2 + v[2] ** 2 + v[3] ** 2) / 3 / pm_[1] ** 2)
                             if pm_[0] > 0 else 0.0) * v[0], [w] + is_))
        if "heatPortRotorWinding" in c.k["ports"]:
            if kn == "im_core":
                a_r = _alpha(p["alpha20r"], p["TrRef"])
                c.eq({c.flow("heatPortRotorWinding"): 1}, None, None,
                     (lambda v, R=p["Rr"], a_=a_r, Tr=p["TrRef"]: 1.5 * R * (1 + a_ * (v[2] - Tr)) * (v[0] ** 2 + v[1] ** 2),
                      rot_deps + [c.pot("heatPortRotorWinding")]))
            else:
                c.eq({c.flow("heatPortRotorWinding"): 1}, None, None, (lambda v: rot_loss(v[0], v[1]), rot_deps))

# ------------------------------------------------------------------------------------------- coolant loops
G_N = 9.80665           # Modelica.Constants.g_n
TWO_PORT_FLUID = {"pipe", "valve", "volume_flow", "signal_volume_flow", "pressure_increase", "signal_pressure_increase",
                  "ideal_pump", "volume_flow_sensor"}


class _At:
    """A stand-in context for _constant_driver."""
    def __init__(self, net, e):
        self.net, self.e = net, e


def _friction(p):
    """(laminar slope dpL/VL, VL, k) of MSL SimpleFriction with the catalog's defaults."""
    VL, dpL = C.KINDS["pipe"]["mods"]["V_flowLaminar"](p), C.KINDS["pipe"]["mods"]["dpLaminar"](p)
    VN, dpN = p["V_flowNominal"], p["dpNominal"]
    k = (dpN - dpL / VL * VN) / (VN - VL) ** 2
    return dpL / VL, VL, k


def _fric_dp(V, slope, VL, k):
    if V > VL:
        return slope * V + k * (V - VL) ** 2
    if V < -VL:
        return slope * V - k * (V + VL) ** 2
    return slope * V


def _valve_kv(p, y):
    yl = max(min(y, p["y1"]), 0.0)
    if p["LinearCharacteristic"]:
        return p["Kv1"] * (p["kv0"] + (1 - p["kv0"]) * yl / p["y1"])
    return p["Kv1"] * p["kv0"] * math.exp(math.log(1 / p["kv0"]) * yl / p["y1"])


def hydraulics(net) -> dict:
    """The coolant loops' pressures and flows (no storage: algebraic), solved once by Newton on the MSL relations,
    for constant sources. Returns {"p": {node: Pa}, "m": {element port: kg/s into the component}, "V": {elem: m3/s},
    "dp": {elem: Pa}, "exact": bool, "why": [...]}; signal-driven sources that are not constant and machine-driven
    pumps get stand-in values (exact = False)."""
    elems = [e for e in sorted(net.elems) if C.KINDS[net.elems[e]["kind"]].get("domain") == "fluid"]
    out = {"p": {}, "m": {}, "m_eff": {}, "V": {}, "dp": {}, "exact": True, "why": []}
    if not elems:
        return out
    nodes = sorted({net.node_of[f"{e}.{pt}"] for e in elems for pt, t in C.KINDS[net.elems[e]["kind"]]["ports"].items()
                    if t == "fluid"})
    ni = {n: i for i, n in enumerate(nodes)}
    two = [e for e in elems if net.elems[e]["kind"] in TWO_PORT_FLUID]
    one = [e for e in elems if net.elems[e]["kind"] not in TWO_PORT_FLUID]
    nP, nV, nQ = len(nodes), len(two), len(one)
    rho = {e: C.medium_props(net.elems[e]["params"]["medium"])["rho"] for e in elems}
    rel = {}
    pscale, vscale = 1.0, 0.0
    for e in two:
        d = net.elems[e]
        kn, p = d["kind"], d["params"]
        if kn == "pipe":
            sl, VL, k = _friction(p)
            hg = rho[e] * G_N * p["h_g"]
            rel[e] = lambda V, dp, sl=sl, VL=VL, k=k, hg=hg: dp - (_fric_dp(V, sl, VL, k) + hg)
            pscale, vscale = max(pscale, p["dpNominal"]), max(vscale, p["V_flowNominal"])
        elif kn == "valve":
            y = _constant_driver(_At(net, e), "y")
            if y is None:
                out["exact"] = False
                out["why"].append(f"{d['comp']}: valve opening is not a constant")
                y = p["y1"]
            Kv = _valve_kv(p, y)
            a = p["dp0"] * rho[e] / C.KINDS["valve"]["mods"]["rho0"](p)
            rel[e] = lambda V, dp, a=a, Kv=Kv: dp - a * (V / Kv) * abs(V / Kv)
            pscale, vscale = max(pscale, p["dp0"]), max(vscale, p["Kv1"])
        elif kn in ("volume_flow", "signal_volume_flow"):
            Vc = p.get("constantVolumeFlow") if kn == "volume_flow" else _constant_driver(_At(net, e), "volumeFlow")
            if Vc is None:
                out["exact"] = False
                out["why"].append(f"{d['comp']}: volume flow input is not a constant")
                Vc = 1e-4
            rel[e] = lambda V, dp, Vc=Vc: (V - Vc) * 1e8
            vscale = max(vscale, abs(Vc))
        elif kn in ("pressure_increase", "signal_pressure_increase"):
            P_ = p.get("constantPressureIncrease") if kn == "pressure_increase" else _constant_driver(_At(net, e), "pressureIncrease")
            if P_ is None:
                out["exact"] = False
                out["why"].append(f"{d['comp']}: pressure increase input is not a constant")
                P_ = 1e4
            rel[e] = lambda V, dp, P_=P_: dp + P_
            pscale = max(pscale, abs(P_))
        elif kn == "ideal_pump":
            out["exact"] = False
            out["why"].append(f"{d['comp']}: a pump driven by its flange (speed from the mechanics)")
            dp0, V0 = p["dp0"], p["V_flow0"]
            rel[e] = lambda V, dp, dp0=dp0, V0=V0: dp + dp0 * (1 - V / V0)
            pscale, vscale = max(pscale, dp0), max(vscale, V0)
        else:                                            # volume_flow_sensor
            rel[e] = lambda V, dp: dp
    for e in one:
        d = net.elems[e]
        if d["kind"] == "ambient":
            pscale = max(pscale, abs(d["params"]["constantAmbientPressure"]))
        elif d["kind"] == "pressure_reference":
            pscale = max(pscale, abs(d["params"]["p"]))
    vscale = vscale or 1e-3
    rscale = max(rho.values())

    def unpack(x):
        return x[:nP] * pscale, x[nP:nP + nV] * vscale, x[nP + nV:] * vscale * rscale

    def resid(x):
        P_, V, Q = unpack(x)
        r = []
        bal = np.zeros(nP)
        for j, e in enumerate(two):
            na, nb = ni[net.node_of[f"{e}.flowPort_a"]], ni[net.node_of[f"{e}.flowPort_b"]]
            r.append(rel[e](V[j], P_[na] - P_[nb]) / pscale)
            bal[na] += rho[e] * V[j]
            bal[nb] -= rho[e] * V[j]
        for j, e in enumerate(one):
            d = net.elems[e]
            n = ni[net.node_of[f"{e}.flowPort"]]
            bal[n] += Q[j]
            if d["kind"] == "ambient":
                r.append((P_[n] - d["params"]["constantAmbientPressure"]) / pscale)
            elif d["kind"] == "pressure_reference":
                r.append((P_[n] - d["params"]["p"]) / pscale)
            else:
                r.append(Q[j] / (vscale * rscale))
        return np.concatenate([np.array(r), bal / (vscale * rscale)])

    x = np.zeros(nP + nV + nQ)

    def jac(x):
        J = np.zeros((x.size, x.size))
        for i in range(x.size):
            h = 1e-6 * max(1.0, abs(x[i]))
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            J[:, i] = (resid(xp) - resid(xm)) / (2 * h)
        return J

    J = jac(x)
    for it in range(200):
        f = resid(x)
        nf = np.linalg.norm(f)
        if nf < 1e-15:
            break
        J = jac(x)
        dx = np.linalg.lstsq(J, -f, rcond=None)[0]
        lam = 1.0
        while lam > 1e-8 and np.linalg.norm(resid(x + lam * dx)) > (1 - 1e-4 * lam) * nf:
            lam /= 2
        x = x + lam * dx
        if np.linalg.norm(lam * dx) < 1e-15 * max(1.0, np.linalg.norm(x)):
            break
    if np.linalg.norm(resid(x)) > 1e-11:
        raise ValueError("the coolant loop's pressures and flows did not converge (reference)")
    if np.linalg.matrix_rank(J, tol=1e-10 * max(1.0, np.abs(J).max())) < x.size:
        raise RefError("the coolant loop's pressures or flows are not unique (a loop of volume-flow sources, or "
                       "pressure sources in parallel?)")
    P_, V, Q = unpack(x)
    for n, i in ni.items():
        out["p"][n] = float(P_[i])
    for j, e in enumerate(two):
        out["V"][e] = float(V[j])
        na, nb = net.node_of[f"{e}.flowPort_a"], net.node_of[f"{e}.flowPort_b"]
        out["dp"][e] = float(P_[ni[na]] - P_[ni[nb]])
        out["m"][f"{e}.flowPort_a"] = float(rho[e] * V[j])
        out["m"][f"{e}.flowPort_b"] = float(-rho[e] * V[j])
    for j, e in enumerate(one):
        out["m"][f"{e}.flowPort"] = float(Q[j])
    # flows the enthalpy equations use: a component without flow gets a tiny one (a -> b), so that its temperature
    # and the junctions stay determined (a stand-in: with no flow the mixing temperatures are not unique)
    tiny = 1e-12 * vscale * rscale
    out["m_eff"] = dict(out["m"])
    for e in two:
        if abs(out["m"][f"{e}.flowPort_a"]) <= tiny:
            out["exact"] = False
            out["why"].append(f"{net.elems[e]['comp']}: no flow")
            out["m_eff"][f"{e}.flowPort_a"] = 1e-9 * vscale * rho[e]
            out["m_eff"][f"{e}.flowPort_b"] = -1e-9 * vscale * rho[e]
    return out


def _semilinear(c, port, m, h_own_terms, src=None):
    """H_flow = semiLinear(m_flow, port.h, h): m > 0 (into the component) carries the node's h, m < 0 the
    component's own h (a linear functional, or a constant through src)."""
    H = c.hflow(port)
    tiny = 1e-15
    if m > tiny:
        c.eq({H: 1, c.hpot(port): -m})
    elif m < -tiny:
        row = {H: 1}
        for x, cf in h_own_terms.items():
            row[x] = row.get(x, 0) - m * cf
        c.eq(row, None, [(-m * src, Const(1.0))] if src is not None else None)
    else:
        c.eq({H: 1})


def _stamp_fluid(c: _Ctx):
    kn, p = c.d["kind"], c.p
    hyd = getattr(c.s, "hyd", None)
    if hyd is None:                                   # a stand-alone stamp (catalog tests): unit flows a -> b
        ports = [q for q, t in c.k["ports"].items() if t == "fluid"]
        m0 = {f"{c.e}.flowPort_a": 1e-3, f"{c.e}.flowPort_b": -1e-3, f"{c.e}.flowPort": 0.0}
        hyd = {"m": {f"{c.e}.{q}": m0[f"{c.e}.{q}"] for q in ports}, "V": {c.e: 1e-6}, "dp": {c.e: 1.0},
               "exact": False, "why": ["stand-alone"]}
        hyd["m_eff"] = hyd["m"]
    med = C.medium_props(p["medium"])
    rho, cp, cv = med["rho"], med["cp"], med["cv"]
    if not hyd["exact"] and not getattr(c.s, "fluid_noted", False):
        c.s.fluid_noted = True
        c.s.exact = False
        c.s.not_exact.append("coolant loop: " + ("; ".join(hyd["why"][:3]) or "not covered"))
    if kn in TWO_PORT_FLUID:
        a, b = "flowPort_a", "flowPort_b"
        ma = hyd["m"][f"{c.e}.{a}"]
        me = hyd["m_eff"][f"{c.e}.{a}"]
        # hydraulics: the port flows from the solution (mass balance), the pressures are fixed at the nodes
        c.eq({c.flow(a): 1}, None, [(-ma, Const(1.0))])
        c.eq({c.flow(a): 1, c.flow(b): 1})
        V, dp, T, Q = c.var("V_flow"), c.var("dp"), c.var("T"), c.var("Q_flow")
        c.eq({V: 1, c.flow(a): -1 / rho})
        c.eq({dp: 1, c.pot(a): -1, c.pot(b): 1})
        Ta, Tb, dT = c.var("T_a"), c.var("T_b"), c.var("dT")
        c.eq({Ta: 1, c.hpot(a): -1 / cp})
        c.eq({Tb: 1, c.hpot(b): -1 / cp})
        if me >= 0:
            c.eq({dT: 1, T: -1, Ta: 1})
        else:
            c.eq({dT: 1, Tb: -1, T: 1})
        for nm, x in (("V_flow", V), ("dp", dp), ("T", T), ("Q_flow", Q), ("T_a", Ta), ("T_b", Tb), ("dT", dT)):
            c.path(nm, {x: 1.0})
        # energy: m cv dT/dt = H_a + H_b + Q
        m_med = p.get("m") or 0.0
        if m_med > 1e-300:                           # Modelica.Constants.small
            c.eq({c.hflow(a): 1, c.hflow(b): 1, Q: 1}, {T: -m_med * cv})
        else:
            c.eq({c.hflow(a): 1, c.hflow(b): 1, Q: 1})
        if "T0" in c.k["inits"]:
            _init(c, "T0", {T: 1.0})                 # free only with medium inside (m > 0)
        _semilinear(c, a, me, {T: cp})
        _semilinear(c, b, -me, {T: cp})
        # Q: heat port and friction fed to the medium
        q_fric = 0.0
        if kn == "pipe":
            sl, VL, k = _friction(p)
            Vv = hyd["V"][c.e]
            pd = _fric_dp(Vv, sl, VL, k)
            q_fric = p["frictionLoss"] * Vv * pd
            pdv, qf = c.var("pressureDrop"), c.var("Q_friction")
            c.eq({pdv: 1, dp: -1}, None, [(rho * G_N * p["h_g"], Const(1.0))])
            c.eq({qf: 1}, None, [(-q_fric, Const(1.0))])
            c.path("pressureDrop", {pdv: 1.0})
            c.path("Q_friction", {qf: 1.0})
            c.path("T_q", {T: 1.0})                   # tapT = 1
            if c.enabled("heatPort"):
                c.eq({c.pot("heatPort"): 1, T: -1})
                c.eq({Q: 1, c.flow("heatPort"): -1}, None, [(-q_fric, Const(1.0))])
            else:
                c.eq({Q: 1}, None, [(-q_fric, Const(1.0))])
        elif kn == "valve":
            q_fric = p["frictionLoss"] * hyd["V"][c.e] * hyd["dp"][c.e]
            c.eq({Q: 1}, None, [(-q_fric, Const(1.0))])
        else:
            c.eq({Q: 1})
        if kn == "ideal_pump":
            fl = c.flow("flange_a")
            w = p["wNominal"]
            c.eq({fl: 1}, None, [(hyd["dp"][c.e] * hyd["V"][c.e] / w, Const(1.0))])     # tau w = -dp V (stand-in w)
            c.path("w", {c.var("w"): 1.0})
            c.eq({c.var("w"): 1}, {c.pot("flange_a"): -1})
        if kn == "volume_flow_sensor":
            c.eq({c.sig("y"): 1, V: -1})
    else:
        port = "flowPort"
        m = hyd["m"][f"{c.e}.{port}"]
        c.eq({c.flow(port): 1}, None, [(-m, Const(1.0))])
        if kn == "ambient":
            Tamb = p["constantAmbientTemperature"]
            _semilinear(c, port, m, {}, src=cp * Tamb)
            tp = c.var("T_port")
            c.eq({tp: 1, c.hpot(port): -1 / cp})
            c.path("T_port", {tp: 1.0})
        else:
            c.eq({c.hflow(port): 1})
            if kn == "fluid_temperature_sensor":
                c.eq({c.sig("y"): 1, c.hpot(port): -1 / cp})
            elif kn == "fluid_pressure_sensor":
                c.eq({c.sig("y"): 1, c.pot(port): -1})


def _fluid_nodes(s: "System", net, nodes: dict):
    """Node equations of the coolant loops: the pressure from the hydraulic solution (the mass balance holds in
    it), and the enthalpy balance sum(H_flow) = 0; a node without flow takes the mean h of its components
    (a stand-in: no unique mixing temperature)."""
    hyd = s.hyd
    for nid in sorted(nodes):
        eps = nodes[nid]
        s.eq({f"n{nid}": 1.0}, None, [(-hyd["p"][nid], Const(1.0))])
        if any(abs(hyd["m_eff"].get(ep, 0.0)) > 1e-15 for ep in eps):
            s.eq({f"{ep}#H": 1.0 for ep in sorted(eps)})
        else:
            s.exact = False
            s.not_exact.append(f"a coolant junction without flow ({', '.join(sorted(net.elems[ep.split('.')[0]]['comp'] for ep in eps)[:3])})")
            row = {f"n{nid}#h": 1.0}
            temps = [f"{ep.split('.')[0]}.T" for ep in eps if f"{ep.split('.')[0]}.T" in s.idx]
            for x in temps:
                cp = C.medium_props(net.elems[x.split('.')[0]]["params"]["medium"])["cp"]
                row[x] = row.get(x, 0) - cp / len(temps)
            s.eq(row, None, None if temps else [(-C.medium_props(net.elems[eps[0].split('.')[0]]["params"]["medium"])["cp"] * 293.15, Const(1.0))])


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


def _constant_driver(c: _Ctx, port):
    """The value of a constant block driving this signal input, or None."""
    net = c.net
    target = net.signal_of[f"{c.e}.{port}"]
    for e, d in net.elems.items():
        if d["kind"] == "constant" and net.signal_of.get(f"{e}.y") == target:
            return d["params"]["k"]
    return None


