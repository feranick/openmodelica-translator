"""ref.py — an independent implementation of the study's equations, without OpenModelica.

Built from the study (network.Net), never from the generated Modelica text, so a translation mistake shows up as
a mismatch. Each catalog kind writes its equations (the MSL 4.0.0 ones, read from the library's sources) into a
linear descriptor system in residual form

    A z + B dz/dt + G F(t) = 0

with z: node potentials, port flows, signals and component variables; F: the sources' time functions and their
derivatives. Then:
  - index reduction (the shuffle algorithm: rows whose derivative part vanishes are constraints; they are kept,
    and their time derivative replaces them) until B is regular; the constraints define the consistent states;
  - the dynamic degrees of freedom d = n - rank(constraints), and their coordinates w (z = z_p(t) + V w);
  - init_selection(): which initial values (capacitor voltages, mass positions and speeds, ...) are independent:
    exactly these get fixed=true in the Modelica model, the others are left to follow;
  - simulate(): piecewise between the sources' breakpoints (solve_ivp Radau, rtol 1e-10), the storage values
    carried across each breakpoint;
  - eigenvalues(), steady(), freq_response() (from the descriptor system: (A + j w B) Z = -G_u).
Coolant loops (Thermal.FluidHeatFlow): hydraulics() solves the pressures and flows first (algebraic, Newton on the
MSL friction, valve and source relations, constant sources); then the temperatures are linear in the system above
with those flows (upwind enthalpy flows, mixing at junctions, m cv dT/dt per component).
Nonlinear kinds (diode, limiters, LimPID, radiation, product, ...) get a linear stand-in with the same structure:
enough for init_selection and the singularity check, never for numbers (covered = False).
"""
from __future__ import annotations

import math
import os
import warnings

import numpy as np

from .ref_signals import (
    EPS,
    SQ2,
    Cascade,
    Const,
    Fn,
    Input,
    Pulse,
    Ramp,
    RefError,
    Sine,
    Step,
    Table,
    _ODEDense,
    _equil,
    _mm,
    _null_right,
    _particular_on,
    _rank_split,
)
from .ref_stamp import (
    AC_PARTS,
    G_N,
    PHI3,
    POLY,
    TWO_PORT_FLUID,
    System,
    _alpha,
    _cascades_to_nl,
    _clarke,
    _clarke_rows,
    _constant_driver,
    _Ctx,
    _flange_rel,
    _fluid_nodes,
    _fric_dp,
    _friction,
    _friction_torque,
    _heat_out,
    _init,
    _init_phase,
    _lim_pid,
    _loss_torque,
    _one_port,
    _ph,
    _pid,
    _ports_paths,
    _reduce_linear_hidden,
    _semilinear,
    _sig_used,
    _source_fn,
    _stamp,
    _stamp_ac,
    _stamp_dc_machine,
    _stamp_fluid,
    _stamp_machine,
    _stamp_mfluid,
    _stamp_poly,
    _tf,
    _valve_kv,
    hydraulics,
)

_REEXPORTS = (
    EPS, SQ2, Cascade, Fn, Pulse, Ramp, RefError, Sine, Step, Table,
    AC_PARTS, G_N, PHI3, POLY, TWO_PORT_FLUID, _alpha, _clarke, _clarke_rows,
    _constant_driver, _flange_rel, _fric_dp, _friction, _friction_torque,
    _heat_out, _init, _init_phase, _lim_pid, _loss_torque, _one_port, _ph,
    _pid, _ports_paths, _semilinear, _sig_used, _source_fn, _stamp_ac,
    _stamp_dc_machine, _stamp_fluid, _stamp_machine, _stamp_mfluid,
    _stamp_poly, _tf, _valve_kv,
)


def nonlinear_on() -> bool:
    """The nonlinear reference (machines, speed loads): on unless OMCT_REF_NONLINEAR is 0 / false / no / off."""
    return os.environ.get("OMCT_REF_NONLINEAR", "1").strip().lower() not in ("0", "false", "no", "off")


class Ref:
    """The study's equations, reduced; built from a network.Net without errors."""

    MAXORD = 4

    def __init__(self, net, free_inputs: dict | None = None, modes: dict | None = None, base=None, orient=None):
        self.net = net
        self.base = base or self
        s = System()
        s.modes = modes
        s.orient = dict(orient or {})
        self.sys = s
        s.hyd = hydraulics(net)
        self.hydraulics = s.hyd
        for e in sorted(net.elems):
            _stamp(_Ctx(s, net, e))
        # node balances (flows into the components at a node sum to zero); coolant nodes: see _fluid_nodes
        nodes, fluid, qsn = {}, {}, {}
        for ep, nid in net.node_of.items():
            pt = net.port_type(ep)
            if pt == "mfluid":
                continue                       # Modelica.Fluid nodes: not in the reference
            (fluid if pt == "fluid" else qsn if pt == "qs_pin" else nodes).setdefault(nid, []).append(ep)
        for nid in sorted(nodes):
            s.eq({f"{ep}#flow": 1.0 for ep in sorted(nodes[nid])})
        for nid in sorted(qsn):                  # quasi-static nodes: real and imaginary parts
            for part in ("#re", "#im"):
                s.eq({f"{ep}#flow{part}": 1.0 for ep in sorted(qsn[nid])})
        _fluid_nodes(s, net, fluid)
        # free (linearisation) inputs
        self.input_fns = {}
        for name, ep in sorted((net.free_inputs or {}).items()):
            f = Input(name)
            self.input_fns[name] = f
            s.eq({f"s{net.signal_of[ep]}": 1.0}, None, [(-1.0, f)])
        for f in s.cascades:
            f.ref = self.base
        self._casc_on, self._casc_frozen, self._in_stage1, self._stage1 = False, None, False, None
        self._mode_cache = {}
        self.events = sorted(s.pwl) if base is None else []     # piecewise-linear elements (base system)
        self.exact = s.exact
        self.not_exact = s.not_exact
        if s.nl and s.cascades:
            _cascades_to_nl(s)                # with a nonlinear system the heat of losses is a nonlinear term too
        if s.nl and s.pwl:
            self.exact = s.exact = False
            s.not_exact.append("piecewise-linear elements together with nonlinear machines (not combined)")
        n = len(s.vars)
        if len(s.rows) != n:
            raise RefError(f"{len(s.rows)} equations for {n} variables (a reference-implementation bug, or an "
                           f"unconnected signal input)")
        self.n = n
        nf = len(s.fns)
        K = self.MAXORD + 1
        A = np.zeros((n, n))
        B = np.zeros((n, n))
        G = np.zeros((n, nf * K))
        for i, (a, b, src) in enumerate(s.rows):
            for x, cf in a.items():
                A[i, s.idx[x]] += cf
            for x, cf in b.items():
                B[i, s.idx[x]] += cf
            for cf, f in src:
                G[i, s.fn_idx[id(f)] * K] += cf
        self.nonlinear = bool(s.nl)
        if self.nonlinear and not nonlinear_on():
            self.exact = False
            self.not_exact.append("nonlinear terms (AC machines and drives, speed-dependent loads): the nonlinear "
                                  "reference is switched off (OMCT_REF_NONLINEAR=0)")
        if self.nonlinear:
            # the nonlinear terms: kept for the integrator; their linearisation at z = 0 (angles 0, speeds 0) makes
            # the linear stand-in with the same states, for validation and the choice of initial values
            self._nl = [(r, fn, np.array([s.idx[d] for d in deps])) for r, fn, deps in s.nl]
            self.A_lin0, self.G_lin0 = A.copy(), G.copy()
            one = self.sys.fn(Const(1.0)) if not hasattr(self, "_one") else self._one
            self._one = one
            if len(s.fns) * K > G.shape[1]:
                G = np.hstack([G, np.zeros((n, len(s.fns) * K - G.shape[1]))])
            A_raw, G_raw = A.copy(), G.copy()
            z0 = np.zeros(n)
            g0 = self._g(z0)
            Jg0 = self._jg(z0)
            A = A + Jg0
            G[:, s.fn_idx[id(one)] * K] += g0
        self.A0, self.B0, self.G0 = A.copy(), B.copy(), G.copy()
        self.to_base = np.arange(n)

        def reduce_scaled(A, B, G):
            # rows scaled by powers of 2 (exact) to comparable size before the reduction mixes them
            rmax = np.maximum(np.abs(A).max(axis=1, initial=0), np.abs(B).max(axis=1, initial=0))
            rs = np.where(rmax > 0, 2.0 ** -np.round(np.log2(np.where(rmax > 0, rmax, 1.0))), 1.0)
            self._reduce(A * rs[:, None], B * rs[:, None], G * rs[:, None])
        try:
            reduce_scaled(A, B, G)
        except RefError:
            if not self.nonlinear:
                raise
            # the linearisation at 0 can lose couplings (a quasi-static machine's voltages are omega times its
            # fluxes: at omega = 0 they vanish): linearise at a generic point instead (structure only)
            zg = np.random.default_rng(20261021).uniform(0.3, 1.0, n) * np.where(np.arange(n) % 2, 1.0, -1.0)
            Jg = self._jg(zg)
            A = A_raw + Jg
            G = G_raw.copy()
            G[:, s.fn_idx[id(one)] * K] += self._g(zg) - _mm(Jg, zg)
            self.A0, self.G0 = A.copy(), G.copy()
            reduce_scaled(A, B, G)
        for f in s.cascades:                # their second derivatives are not available
            j = s.fn_idx[id(f)]
            cols = slice(j * K + 2, (j + 1) * K)
            big = 1e-9 * max(np.abs(self.P).max(initial=0), np.abs(self.Gz).max(initial=0), 1e-300)
            if np.abs(self.P[:, cols]).max(initial=0) > big or np.abs(self.Gz[:, cols]).max(initial=0) > big:
                self.exact = False
                self.not_exact.append("heat from losses into a network that needs its second derivative")
                break

    # ---- index reduction ------------------------------------------------------------------------------
    def _reduce(self, A, B, G):
        n, K = self.n, self.MAXORD + 1
        Hs, Hg = [], []
        for _ in range(self.MAXORD + 1):
            N, R = _rank_split(B)
            if N.shape[0] == 0:
                break
            NA, NG = _mm(N, A), _mm(N, G)
            Hs.append(NA)
            Hg.append(NG)
            # derivative of the constraints: NA dz/dt + NG F'(t) = 0
            NGs = np.zeros_like(NG)
            for j in range(NG.shape[1] // K):
                for o in range(K - 1):
                    NGs[:, j * K + o + 1] = NG[:, j * K + o]
                if np.any(NG[:, j * K + K - 1] != 0):
                    raise RefError("index too high for the reference implementation")
            A = np.vstack([_mm(R, A), np.zeros_like(NA)])
            B = np.vstack([_mm(R, B), NA])
            G = np.vstack([_mm(R, G), NGs])
        else:
            raise RefError("the system is singular (no unique solution): check grounds, fixed points, and loops of "
                           "sources")
        Nl, _ = _rank_split(B)
        if Nl.shape[0]:
            raise RefError("the system is singular (no unique solution)")
        Binv = np.linalg.solve(B, np.eye(n))
        self.Az = _mm(-Binv, A)
        self.Gz = _mm(-Binv, G)
        H = np.vstack(Hs) if Hs else np.zeros((0, n))
        Hgm = np.vstack(Hg) if Hg else np.zeros((0, G.shape[1]))
        V, rank = _null_right(H, n)
        self.H, self.Hg, self.V, self.d = H, Hgm, V, n - rank
        if H.shape[0]:
            r, c = _equil(H)
            Hp = (np.linalg.pinv(H * r[:, None] * c[None, :], rcond=1e-10) * c[:, None]) * r[None, :]
            self.P = _mm(-Hp, Hgm)           # z_p(t) = P F(t)
            # again with the columns scaled by the variables' sizes (flows of 1e-5 next to enthalpies of 1e6):
            # the same solution, accurate relative to each variable
            mag = np.abs(self.P).max(axis=1, initial=0)
            if np.any(mag > 0):
                mag = np.where(mag > 0, 2.0 ** np.round(np.log2(np.where(mag > 0, mag, 1.0))), 1.0)
                Hm = H * mag[None, :]
                r2, c2 = _equil(Hm)
                Hp2 = (np.linalg.pinv(Hm * r2[:, None] * c2[None, :], rcond=1e-10) * c2[:, None]) * r2[None, :]
                P2 = -(mag[:, None] * (_mm(Hp2, Hgm)))
                if np.max(np.abs(_mm(H, P2) + Hgm), initial=0) <= np.max(np.abs(_mm(H, self.P) + Hgm), initial=0) * 10 + 1e-300:
                    self.P = P2
            if np.max(np.abs(_mm(H, self.P) + Hgm), initial=0) > 1e-6 * max(1.0, np.max(np.abs(Hgm), initial=0)):
                raise RefError("the constraints are inconsistent (a loop of sources that disagree?)")
        else:
            self.P = np.zeros((n, G.shape[1]))
        self.Vp = np.linalg.pinv(V) if V.size else np.zeros((0, n))
        self.Ad = _mm(_mm(self.Vp, self.Az), V) if V.size else np.zeros((0, 0))

    # ---- sources ----------------------------------------------------------------------------------------
    def F(self, t, side=1, shift=0):
        K = self.MAXORD + 1
        out = np.zeros(len(self.sys.fns) * K)
        for j, f in enumerate(self.sys.fns):
            for o in range(K):
                out[j * K + o] = f.val(t, o + shift, side)
        return out

    def breaks(self, t0, t1, ends=False):
        """The sources' breakpoints inside (t0, t1); with ends, also those at t0 and t1."""
        b = set()
        lo, hi = (t0 - 1e-300, t1 + abs(t1) * 1e-15 + 1e-300) if ends else (t0, t1)
        for f in self.sys.fns:
            b.update(x for x in f.breaks(lo - abs(lo) * 1e-12 - 1e-12, hi + abs(hi) * 1e-12 + 1e-12) if
                     (t0 <= x <= t1 if ends else t0 < x < t1))
        return sorted(b)

    # ---- initial values ---------------------------------------------------------------------------------
    def init_selection(self):
        """(selected, dependent_given, missing): the candidate initial values in priority order (forced block
        states, values the study gives, then defaults; priority 1 before 2), each kept when independent of the
        ones before on the consistent states. missing = degrees of freedom left without one."""
        cands = sorted(self.sys.inits, key=lambda x: (0 if x["forced"] else 1 if x["given"] else 2,
                                                      x["priority"], x["elem"], x["name"]))
        selected, dep = [], []
        base = [self.H] if self.H.shape[0] else []
        cur = self._rank(base)
        for cd in cands:
            L = self._functional(cd["f"])[None, :]
            rk = self._rank(base + [L])
            if rk > cur:
                base.append(L)
                selected.append(cd)
                cur = rk
            elif cd["given"]:
                dep.append(cd)
        cur -= self.n - self.d
        self.selected = selected
        return selected, dep, self.d - cur

    def _rank(self, blocks):
        if not blocks:
            return 0
        M = np.vstack(blocks)
        r, c = _equil(M)
        sv = np.linalg.svd(M * r[:, None] * c[None, :], compute_uv=False)
        return int(np.sum(sv > 1e-9 * sv[0])) if sv.size and sv[0] > 0 else 0

    def _functional(self, f):
        L = np.zeros(self.n)
        for x, cf in f.items():
            L[self.sys.idx[x]] += cf
        return L

    def _w_from(self, t, values, side=1):
        """Dynamic coordinates w from the selected initial values at t."""
        if self.d == 0:
            return np.zeros(0)
        zp = _mm(self.P, self.F(t, side))
        Ls = np.array([self._functional(cd["f"]) for cd in self.selected])
        M = _mm(Ls, self.V)
        rhs = np.array(values) - _mm(Ls, zp)
        return np.linalg.solve(M, rhs)

    # ---- results ------------------------------------------------------------------------------------------
    # ---- nonlinear terms ------------------------------------------------------------------------------------
    def _g(self, z):
        out = np.zeros(self.n)
        for r, fn, dj in self._nl:
            out[r] += fn(z[dj])
        return out

    def _jg(self, z):
        J = np.zeros((self.n, self.n))
        for r, fn, dj in self._nl:
            for k, j in enumerate(dj):
                h = 1e-7 * max(1.0, abs(z[j]))
                zz = z[dj].copy()
                zz[k] += h
                zm = z[dj].copy()
                zm[k] -= h
                J[r, j] += (fn(zz) - fn(zm)) / (2 * h)
        return J

    def simulate(self, t_eval, t0=None):
        """{variable: array} on t_eval (sorted). Storage values carried across each source breakpoint and each
        switching of a piecewise-linear element (events). With losses heating a thermal network (Cascade sources):
        first without them (the loss sources do not depend on them), then with their heat from that solution."""
        if not self.sys.cascades:
            return self._run(t_eval, t0)
        self._stage1, self._casc_on, self._casc_frozen = None, False, None
        self._in_stage1 = True
        try:
            self._run(t_eval, t0)
        finally:
            self._in_stage1 = False
        self._stage1 = self._dense
        self._casc_on = True
        try:
            return self._run(t_eval, t0)
        finally:
            self._casc_on = False

    def _run(self, t_eval, t0):
        if getattr(self, "nonlinear", False):
            return self._simulate_nl(t_eval, t0)
        return self._simulate_events(t_eval, t0) if self.events else self._simulate(t_eval, t0)

    def _nl_ode(self):
        """The linear reduction of the system with the nonlinear terms as inputs u (residual rows: linear + u = 0,
        u = g(z)): z = P [F(t); u; u'] + V w, w' = Ad w + ... . Usable when no term needs u'' and the terms that read
        a part of z needing u' (the 'late' ones: a current-fed machine's voltages) neither drive the dynamics nor
        other terms; they are computed from the state afterwards. None otherwise."""
        if hasattr(self, "_nlode"):
            return self._nlode
        self._nlode = None
        s, n, K = self.sys, self.n, self.MAXORD + 1
        nf = len(s.fns)
        nu = len(self._nl)
        A = self.A_lin0
        B = self.B0
        G = np.zeros((n, (nf + nu) * K))
        G[:, :self.G_lin0.shape[1]] = self.G_lin0
        for j, (r, fn, dj) in enumerate(self._nl):
            G[r, (nf + j) * K] += 1.0
        sub = Ref.__new__(Ref)
        sub.n, sub.MAXORD = n, self.MAXORD
        rmax = np.maximum(np.abs(A).max(axis=1, initial=0), np.abs(B).max(axis=1, initial=0))
        rs = np.where(rmax > 0, 2.0 ** -np.round(np.log2(np.where(rmax > 0, rmax, 1.0))), 1.0)
        try:
            sub._reduce(A * rs[:, None], B * rs[:, None], G * rs[:, None])
        except RefError as exc:
            self._nlode_why = f"the reduction with the terms as inputs fails: {exc}"
            return None
        # the constrained part on the algebraic variables (columns without a derivative) where possible
        alg = ~np.any(B != 0, axis=0)
        P2 = _particular_on(sub.H, sub.Hg, alg)
        if P2 is not None:
            sub.P = P2
        self._nlode_why = "" if P2 is not None else "no particular solution on the algebraic variables (min-norm used)"
        P = sub.P
        col = lambda j, o: (nf + j) * K + o
        ucols = [col(j, 0) for j in range(nu)]
        d1 = [col(j, 1) for j in range(nu)]
        d2 = [col(j, o) for j in range(nu) for o in range(2, K)]
        big = 1e-9 * max(np.abs(P).max(initial=0), 1e-300)
        if np.abs(P[:, d2]).max(initial=0) > big:
            self._nlode_why += f"; u'' in z ({np.abs(P[:, d2]).max():.3g} > {big:.3g})"
            return None                                         # u'' in z
        nz = lambda cols: set(np.nonzero(np.abs(P[:, cols]).max(axis=1, initial=0) > big)[0].tolist()) if cols else set()
        # late terms: they read rows that need u', or rows that hold other late terms
        late = set()
        while True:
            bad = nz(d1) | nz([ucols[j] for j in late])
            more = {j for j, (_, _, dj) in enumerate(self._nl) if j not in late and bad & set(dj.tolist())}
            if not more:
                break
            late |= more
        L = sorted(late)
        if L and np.abs(P[:, [d1[j] for j in L]]).max(initial=0) > big:
            self._nlode_why += "; a late term needs its own derivative"
            return None                                         # a late term would need its own derivative
        if sub.d:
            Vp, Az, Gz = sub.Vp, sub.Az, sub.Gz
            # the dynamics' coefficients of u and u' (and u'', which must vanish)
            C0 = _mm(Vp, _mm(Az, P[:, ucols]) + Gz[:, ucols])
            C1 = _mm(Vp, _mm(Az, P[:, d1]) + Gz[:, d1] - P[:, ucols])
            C2 = _mm(Vp, _mm(Az, P[:, [col(j, 2) for j in range(nu)]]) + Gz[:, [col(j, 2) for j in range(nu)]] - P[:, d1])
            # rounding in these products scales with |Vp| |Az| |P|: the floor of what counts as zero
            mag = np.abs(Vp).max(initial=0) * max(np.abs(Az).max(initial=0), 1.0) * max(np.abs(P).max(initial=0), 1.0)
            sc = 1e-9 * max(1.0, np.abs(C0).max(initial=0), np.abs(sub.Ad).max(initial=0), mag * 1e-3)
            # the coefficient of each higher derivative u^(o), o >= 2, in w' (P's u^(o-1) column feeds it too:
            # judging Gz's column alone flags terms that cancel, as on Spark1)
            Cs = [C2] + [_mm(Vp, _mm(Az, P[:, [col(j, o) for j in range(nu)]]) + Gz[:, [col(j, o) for j in range(nu)]]
                               - P[:, [col(j, o - 1) for j in range(nu)]]) for o in range(3, K)]
            worst = max(np.abs(Co).max(initial=0) for Co in Cs)
            if worst > sc:
                self._nlode_why += f"; u'' (or higher) in the dynamics ({worst:.3g} > {sc:.3g})"
                return None
            if L and (np.abs(C0[:, L]).max(initial=0) > sc or np.abs(C1[:, L]).max(initial=0) > sc):
                self._nlode_why += "; a late term drives the dynamics"
                return None                                     # a late term drives the dynamics
            Mv = -C1
            Mv[:, L] = 0.0
        else:
            Mv = np.zeros((0, nu))
        sub.d1 = d1
        # u moving the constrained part along the dynamic coordinates (a voltage from a V/f controller across
        # inductors): the dynamics need u' = Jg z', solved with w' at each evaluation
        sub.Mv = Mv
        sub.need_ud = bool(sub.d and np.abs(Mv).max(initial=0) > 1e-9 * max(1.0, np.abs(P[:, ucols]).max(initial=0)))
        sub.late = L
        sub.early = [j for j in range(nu) if j not in late]
        # the outputs need u' of the early terms where z holds it (a current-fed machine's voltages)
        sub.need_ud_out = sub.need_ud or bool(nz(d1))
        sub.nf, sub.nu, sub.ucols = nf, nu, ucols
        self._nlode = sub
        return sub

    def _simulate_nl_ode(self, sub, t_eval, t0):
        """Integrate the nonlinear system as an ODE in the linear reduction's dynamic coordinates (solve_ivp Radau),
        u = g(z) solved at each evaluation (Newton on the few nonlinear terms)."""
        from scipy.integrate import solve_ivp
        n, K = self.n, self.MAXORD + 1
        nf, nu = sub.nf, sub.nu
        P, V, Vp, Ad, Az, Gz = sub.P, sub.V, sub.Vp, sub.Ad, sub.Az, sub.Gz
        Pu = P[:, sub.ucols]
        Fn_cols = nf * K

        def Fs(t, side, shift=0):
            out = np.zeros((nf + nu) * K)
            out[:Fn_cols] = self.F(t, side, shift)
            return out

        nl = self._nl
        E, Lt = sub.early, sub.late
        u_prev = [np.zeros(nu)]

        def jac_u(z, which=None):
            Jg = np.zeros((nu, n))
            for k in (range(nu) if which is None else which):
                _, fn, dj = nl[k]
                for q, j in enumerate(dj):
                    hh = 6e-6 * max(1.0, abs(z[j]))      # eps^(1/3): central differences to ~1e-11
                    zz = z[dj].copy()
                    zz[q] += hh
                    zm = z[dj].copy()
                    zm[q] -= hh
                    Jg[k, j] = (fn(zz) - fn(zm)) / (2 * hh)
            return Jg

        bigP = 1e-12 * max(np.abs(Pu).max(initial=0), 1e-300)
        dep_on = [set(np.nonzero(np.abs(Pu[dj]).max(axis=0, initial=0) > bigP)[0].tolist()) for _, _, dj in nl]
        topo_cache = {}

        def topo(which):
            """The terms of 'which' as strongly connected components in dependency order (Tarjan): each block
            reads only blocks before it; a block of one term without a self-loop is evaluated directly."""
            if which not in topo_cache:
                ws = set(which)
                index, low, stack, on, blocks = {}, {}, [], set(), []
                counter = [0]

                def strong(v):
                    index[v] = low[v] = counter[0]
                    counter[0] += 1
                    stack.append(v)
                    on.add(v)
                    for x in sorted(dep_on[v] & ws):
                        if x not in index:
                            strong(x)
                            low[v] = min(low[v], low[x])
                        elif x in on:
                            low[v] = min(low[v], index[x])
                    if low[v] == index[v]:
                        blk = []
                        while True:
                            x = stack.pop()
                            on.discard(x)
                            blk.append(x)
                            if x == v:
                                break
                        blocks.append(sorted(blk))
                for v in which:
                    if v not in index:
                        strong(v)
                topo_cache[which] = [(blk, len(blk) > 1 or blk[0] in dep_on[blk[0]]) for blk in blocks]
            return topo_cache[which]

        def solve_block(zF, blk, u):
            """Newton on one strongly connected block (plain iteration first while it contracts)."""
            w_ = np.array(blk)
            u0 = u[w_].copy()
            prev = None
            for it in range(4):
                z = zF + _mm(Pu, u)
                gu = np.array([nl[k][1](z[nl[k][2]]) for k in blk])
                d = np.max(np.abs(gu - u[w_]), initial=0)
                if d <= 1e-14 * max(1.0, np.max(np.abs(gu), initial=0)):
                    u[w_] = gu
                    return
                if prev is not None and d > 0.5 * prev:          # not contracting: Newton from the start value
                    u[w_] = u0
                    break
                prev = d
                u[w_] = gu
            for it in range(40):
                z = zF + _mm(Pu, u)
                gu = np.array([nl[k][1](z[nl[k][2]]) for k in blk])
                r = u[w_] - gu
                if np.max(np.abs(r), initial=0) <= 1e-13 * max(1.0, np.max(np.abs(gu), initial=0)):
                    break
                Jg = jac_u(z, blk)[w_]
                Mu = np.eye(len(blk)) - _mm(Jg, Pu[:, w_])
                u[w_] = u[w_] - np.linalg.solve(Mu, r)

        def solve_set(zF, which, u0):
            """u[which] = g(zF + Pu u)[which], the other entries of u0 fixed, block by block in dependency order."""
            u = u0.copy()
            if not which:
                return u
            for blk, loop in topo(tuple(which)):
                if not loop:
                    k = blk[0]
                    _, fn, dj = nl[k]
                    u[k] = fn(zF[dj] + _mm(Pu[dj], u))
                else:
                    solve_block(zF, blk, u)
            return u

        def solve_u(zF):
            u = solve_set(zF, E, np.where(np.isin(np.arange(nu), E), u_prev[0], 0.0))
            u_prev[0] = u
            return u

        VpPu = sub.Mv
        Pd1 = P[:, sub.d1]

        def zfull(t, w_, side):
            Fv = Fs(t, side)
            zF = _mm(P, Fv) + (_mm(V, w_) if sub.d else 0)
            u = solve_u(zF)
            return zF + _mm(Pu, u), Fv, u

        def closure(seed):
            """The terms whose u' is needed for those of seed: they and the early terms they read."""
            out, todo = set(), list(seed)
            while todo:
                k = todo.pop()
                if k in out or k not in Eset:
                    continue
                out.add(k)
                todo += list(dep_on[k])
            return sorted(out)

        Eset = set(E)
        bigM = 1e-12 * max(np.abs(VpPu).max(initial=0), 1e-300)
        R_dyn = closure(np.nonzero(np.abs(VpPu).max(axis=0, initial=0) > bigM)[0].tolist()) if sub.d else []
        R_out = closure(set(R_dyn) | set(np.nonzero(np.abs(Pd1).max(axis=0, initial=0) > 1e-12 * max(
            np.abs(Pd1).max(initial=0), 1e-300))[0].tolist()))

        def wdot(t, w_, side, z, Fv, u, want_ud=False):
            Fv = Fv.copy()
            Fv[sub.ucols] = u
            Fd = Fs(t, side, shift=1)
            zp = _mm(P, Fv)                         # the constrained part (with u); Ad w carries the rest
            a_ = _mm(Ad, w_) + _mm(Vp, _mm(Az, zp) + _mm(Gz, Fv) - _mm(P, Fd)) if sub.d else np.zeros(0)
            if not (sub.need_ud or want_ud):
                return a_, None
            # u' = Jg z' with z' = P F' + Pu u' + Pd1 u'' (none for the early terms) + V w', w' = a_ - Mv u'
            Jg = jac_u(z, R_out if want_ud else R_dyn)
            Mv = VpPu
            lhs = np.eye(nu) - _mm(Jg, Pu) + (_mm(_mm(Jg, V), Mv) if sub.d else 0)
            ud = np.linalg.solve(lhs, _mm(Jg, _mm(P, Fd) + (_mm(V, a_) if sub.d else 0)))
            return (a_ - _mm(Mv, ud) if sub.d else a_), ud

        def zfull_out(t, w_, side):
            """z at an output point: the early terms, their u' where z holds it, then the late terms."""
            z, Fv, u = zfull(t, w_, side)
            if not sub.need_ud_out and not Lt:
                return z, Fv, u
            _, ud = wdot(t, w_, side, z, Fv, u, want_ud=True)
            zF = z - _mm(Pu, u) + _mm(Pd1, ud)
            u = solve_set(zF, Lt, u)
            return zF + _mm(Pu, u), Fv, u

        def rhs_factory(b):
            def rhs(t, w_):
                side = -1 if t >= b else 1
                z, Fv, u = zfull(t, w_, side)
                return wdot(t, w_, side, z, Fv, u)[0]
            return rhs

        # initial values: the selected ones (the stand-in's choice), mapped to w by least squares through z
        Ls = np.array([self._functional(cd["f"]) for cd in self.selected]) if self.selected else np.zeros((0, n))
        vals = np.array([cd["value"] for cd in self.selected])

        def w_from(t, values, side=1):
            if not sub.d:
                return np.zeros(0)
            w_ = np.zeros(sub.d)
            for _ in range(20):
                z, _, _ = zfull_out(t, w_, side)
                r = _mm(Ls, z) - values
                if np.max(np.abs(r), initial=0) < 1e-12 * max(1.0, np.max(np.abs(values), initial=0)):
                    break
                Jw = np.zeros((len(values), sub.d))
                for k in range(sub.d):
                    e = np.zeros(sub.d)
                    hh = 1e-7 * max(1.0, abs(w_[k]))
                    e[k] = hh
                    Jw[:, k] = (_mm(Ls, zfull_out(t, w_ + e, side)[0]) - _mm(Ls, zfull_out(t, w_ - e, side)[0])) / (2 * hh)
                w_ = w_ - np.linalg.lstsq(Jw, r, rcond=None)[0]
            return w_

        t1 = float(t_eval[-1])
        w_ = w_from(t0, vals)
        Z = np.zeros((len(t_eval), n))
        edges = [t0] + self.breaks(t0, t1) + [t1]
        dense = []
        scale = max(1.0, float(np.max(np.abs(w_), initial=0)))
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            last = b == t1
            idx = np.nonzero((t_eval >= a) & ((t_eval < b) | (last & (t_eval <= b))))[0]
            if sub.d:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    sol = solve_ivp(rhs_factory(b), (a, b), w_, method="Radau", rtol=1e-8, atol=1e-10 * scale,
                                    dense_output=True, t_eval=t_eval[idx] if idx.size else None)
                if not sol.success:
                    raise RefError(f"integration failed: {sol.message}")
                w_end = sol.sol(b)
                for jj, i in enumerate(idx):
                    Z[i] = zfull_out(t_eval[i], sol.y[:, jj], -1 if t_eval[i] >= b else 1)[0]
                dense.append((a, b, _ODEDense(sol, zfull_out, b), None, self))
            else:
                w_end = w_
                for i in idx:
                    Z[i] = zfull_out(t_eval[i], w_, -1 if t_eval[i] >= b else 1)[0]
            if not last:
                z_left = zfull_out(b, w_end, -1)[0]
                w_ = w_from(b, _mm(Ls, z_left), side=1)
        self.t, self.Z = t_eval, Z
        self._dense = dense
        return self.values(Z)

    def _alt_orientation(self):
        """The same network with its PMSM cores written for a current feed (u = R v_dq, i_dq = R^T i_L), when that
        makes path (a) usable; the initial values chosen here carry over (same variables). None otherwise."""
        if self.sys.orient:
            return None
        pm = {e: "c" for e, d in self.net.elems.items() if d["kind"] in ("pmsm_core", "pmsm_damper_core")}
        if not pm:
            return None
        alt = Ref(self.net, orient=pm)
        if not alt.nonlinear or alt._nl_ode() is None:
            self._alt_why = getattr(alt, "_nlode_why", "")
            return None
        alt.selected = self.selected
        return alt

    def _simulate_nl(self, t_eval, t0=None):
        """The nonlinear system: as an ODE in the linear reduction's coordinates when the nonlinear terms do not need
        differentiating (_nl_ode), else with refnl.radau between the sources' breakpoints (consistent initial values
        from the selected ones, then from the left limits at each breakpoint)."""
        from . import refnl
        if not hasattr(self, "selected"):
            sel, dep, missing = self.init_selection()
            if missing:
                raise RefError(f"{missing} state(s) without an initial value")
        t_eval = np.asarray(t_eval, float)
        t0 = float(t_eval[0]) if t0 is None else float(t0)
        sub = self._nl_ode()
        if sub is not None:
            return self._simulate_nl_ode(sub, t_eval, t0)
        alt = self._alt_orientation()
        if alt is not None:
            out = alt._simulate_nl_ode(alt._nl_ode(), t_eval, t0)
            self.t, self._dense = alt.t, alt._dense
            return out
        t1 = float(t_eval[-1])
        n, K = self.n, self.MAXORD + 1
        s = self.sys
        A, B = self.A_lin0, self.B0
        G = self.G_lin0
        if G.shape[1] < len(s.fns) * K:
            G = np.hstack([G, np.zeros((n, len(s.fns) * K - G.shape[1]))])
        rmax = np.maximum(np.abs(A).max(axis=1, initial=0), np.abs(B).max(axis=1, initial=0))
        rs = np.where(rmax > 0, 2.0 ** -np.round(np.log2(np.where(rmax > 0, rmax, 1.0))), 1.0)
        As, Bs, Gs = A * rs[:, None], B * rs[:, None], G * rs[:, None]
        side = [1]

        # the original system: consistent initial values satisfy all of it
        def f(t, z):
            return -(_mm(As, z) + _mm(Gs, self.F(t, side[0])) + rs * self._g(z))

        def jac(t, z):
            return -(As + rs[:, None] * self._jg(z))

        sysm = refnl.System(Bs, f, jac)
        alg = [i for i in range(n) if not np.any(Bs[i])]
        # the integrated system: linear constraints on differential variables only (rigidly joined inertias, a
        # capacitor across a source) replaced by their time derivatives, as the shuffle algorithm does
        Ar, Br, Gr, Tg = _reduce_linear_hidden(As, Bs, Gs, rs, [r for r, _, _ in self._nl], K, self._jg(np.zeros(n)))

        bend = [np.inf]

        def fr(t, z):
            sd = -1 if t >= bend[0] else 1          # at the segment's end: the sources' values before the breakpoint
            return -(_mm(Ar, z) + _mm(Gr, self.F(t, sd)) + _mm(Tg, self._g(z)))

        def jacr(t, z):
            return -(Ar + _mm(Tg, self._jg(z)))

        sysr = refnl.System(Br, fr, jacr)
        Ls = np.array([self._functional(cd["f"]) for cd in self.selected]) if self.selected else np.zeros((0, n))

        def dF_dt(t):
            return _mm(Gs, self.F(t, side[0], shift=1))

        # first guess: the linear stand-in's consistent state
        wb = self._w_from(t0, [cd["value"] for cd in self.selected])
        zg = _mm(self.P, self.F(t0, 1)) + (_mm(self.V, wb) if self.d else 0)
        vals = np.array([cd["value"] for cd in self.selected])
        try:
            z = refnl.consistent(sysm, t0, zg, Ls, vals, alg, dF_dt)
        except refnl.DAEError as exc:
            raise RefError(str(exc)) from None
        # error weights: differential components constrained by the algebraic rows count as index 2
        algr = [i for i in range(n) if not np.any(Br[i])]
        diff = np.array([np.any(Br[:, j]) for j in range(n)])
        Jal = (-jacr(t0, z))[algr] if algr else np.zeros((0, n))
        i2 = np.zeros(n, bool)
        if Jal.size:
            U, sv, Vt = np.linalg.svd(Jal, full_matrices=False)
            rk = int(np.sum(sv > 1e-9 * (sv[0] if sv.size else 1)))
            Rw = Vt[:rk]
            for j in np.nonzero(diff)[0]:
                e = np.zeros(n)
                e[j] = 1.0
                i2[j] = np.linalg.norm(e - _mm(Rw.T, _mm(Rw, e))) < 1e-6
        edges = [t0] + self.breaks(t0, t1) + [t1]
        Z = np.zeros((len(t_eval), n))
        dense = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            side[0] = 1
            bend[0] = b
            last = b == t1
            try:
                steps, z_end = refnl.radau(sysr, a, b, z, rtol=1e-9, atol=np.full(n, 1e-9), index2=i2)
            except refnl.DAEError as exc:
                raise RefError(f"integration failed: {exc}") from None
            for st_ in steps:
                dense.append((st_.t0, st_.t0 + st_.h, st_, None, self))
            idx = np.nonzero((t_eval >= a) & ((t_eval < b) | (last & (t_eval <= b))))[0]
            j = 0
            for i in idx:
                ti = t_eval[i]
                while j < len(steps) - 1 and ti > steps[j].t0 + steps[j].h:
                    j += 1
                Z[i] = steps[j](ti) if steps else z
            if not last:
                side[0] = 1
                bend[0] = np.inf
                vals_b = _mm(Ls, z_end) if len(Ls) else np.zeros(0)
                try:
                    z = refnl.consistent(sysm, b, z_end, Ls, vals_b, alg, dF_dt)
                except refnl.DAEError as exc:
                    raise RefError(str(exc)) from None
        self.t, self.Z = t_eval, Z
        self._dense = dense
        return self.values(Z)

    def _stage1_state(self, t, side=1):
        """z and dz/dt (base indexing) of the first run (without the cascades' heat) at t."""
        segs = self._stage1
        seg = segs[-1]
        for sg in segs:
            a, b = sg[0], sg[1]
            if (a <= t < b) or (side < 0 and a < t <= b) or (t == b and sg is segs[-1]):
                seg = sg
                break
        a, b, sol, wconst, r = seg
        if hasattr(sol, "deriv"):             # a step of the nonlinear integrator: z directly
            return sol(t), sol.deriv(t)
        self._in_stage1 = True
        try:
            sd = -1 if (side < 0 or t >= b) else 1
            F0, F1 = r.F(t, sd), r.F(t, sd, shift=1)
            z, zd = _mm(r.P, F0), _mm(r.P, F1)
            if sol is not None:
                w = sol.sol(t)
                wd = _mm(r.Ad, w) + _mm(r.Vp, _mm(r.Az, _mm(r.P, F0)) + _mm(r.Gz, F0) - _mm(r.P, F1))
                z, zd = z + _mm(r.V, w), zd + _mm(r.V, wd)
            zb, zdb = np.zeros(self.n), np.zeros(self.n)
            zb[r.to_base], zdb[r.to_base] = z, zd
            return zb, zdb
        finally:
            self._in_stage1 = False

    def _wscale(self, w, t0, t1, edges):
        """One absolute scale for the dynamic coordinates: initial values, and how far the sources push them."""
        wscale = float(np.max(np.abs(w), initial=0))
        if self.d:
            span = t1 - t0
            for tt in np.linspace(t0, t1, 7).tolist() + list(edges):
                F0 = self.F(tt, 1)
                drive = _mm(self.Vp, _mm(self.Az, _mm(self.P, F0)) + _mm(self.Gz, F0) - _mm(self.P, self.F(tt, 1, shift=1)))
                wscale = max(wscale, float(np.max(np.abs(drive), initial=0)) * span)
                if np.linalg.cond(self.Ad) < 1e10:
                    wscale = max(wscale, float(np.max(np.abs(np.linalg.solve(self.Ad, drive)))))
        return wscale if wscale > 0 else 1.0

    def _rhs(self, b):
        def rhs(t, w_):
            side = -1 if t >= b else 1        # the solver evaluates at b: use the value before the breakpoint
            F0 = self.F(t, side)
            return _mm(self.Ad, w_) + _mm(self.Vp, _mm(self.Az, _mm(self.P, F0)) + _mm(self.Gz, F0) - _mm(self.P, self.F(t, side, shift=1)))
        return rhs

    def _simulate(self, t_eval, t0=None):
        from scipy.integrate import solve_ivp

        if not hasattr(self, "selected"):
            sel, dep, missing = self.init_selection()
            if missing:
                raise RefError(f"{missing} state(s) without an initial value")
        t_eval = np.asarray(t_eval, float)
        t0 = float(t_eval[0]) if t0 is None else float(t0)
        t1 = float(t_eval[-1])
        Ls = np.array([self._functional(cd["f"]) for cd in self.selected]) if self.selected else np.zeros((0, self.n))
        values = [cd["value"] for cd in self.selected]
        w = self._w_from(t0, values)
        Z = np.zeros((len(t_eval), self.n))
        edges = [t0] + self.breaks(t0, t1) + [t1]
        dense = []
        V, P, Ad = self.V, self.P, self.Ad
        wscale = self._wscale(w, t0, t1, edges)
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            rhs = self._rhs(b)
            last = b == t1
            idx = np.nonzero((t_eval >= a) & ((t_eval < b) | (last & (t_eval <= b))))[0]
            te = t_eval[idx]
            if self.d:
                sol = solve_ivp(rhs, (a, b), w, method="Radau", t_eval=te if te.size else None, rtol=1e-10,
                                atol=1e-12 * wscale, jac=Ad, dense_output=True)
                if not sol.success:
                    raise RefError(f"integration failed: {sol.message}")
                w_end = sol.sol(b)
                dense.append((a, b, sol, None, self))
                for j, i in enumerate(idx):
                    Z[i] = _mm(P, self.F(t_eval[i], 1)) + _mm(V, sol.y[:, j])
            else:
                w_end = w
                dense.append((a, b, None, w, self))
                for i in idx:
                    Z[i] = _mm(P, self.F(t_eval[i], 1))
            if last and self.d and not np.array_equal(self.F(b, -1), self.F(b, 1)) and idx.size and t_eval[idx[-1]] == b:
                # a source steps exactly at the end: the storage values carry over, the rest takes the new value
                z_left = _mm(P, self.F(b, -1)) + _mm(V, w_end)
                w_b = self._w_from(b, list(_mm(Ls, z_left)) if len(Ls) else [], side=1)
                Z[idx[-1]] = _mm(P, self.F(b, 1)) + _mm(V, w_b)
            if not last:
                # carry the storage values across the breakpoint
                z_left = _mm(P, self.F(b, -1)) + (_mm(V, w_end) if self.d else 0)
                w = self._w_from(b, list(_mm(Ls, z_left)) if len(Ls) else [], side=1)
        self.t, self.Z = t_eval, Z
        self._dense = dense
        return self.values(Z)

    # ---- piecewise-linear elements: modes and events --------------------------------------------------
    def mode_ref(self, modes: dict):
        """The system of one set of modes (built once): its variables in the base order (to_base)."""
        key = tuple(sorted(modes.items()))
        r = self._mode_cache.get(key)
        if r is None:
            r = Ref(self.net, modes=dict(modes), base=self)
            if set(r.sys.vars) != set(self.sys.vars):
                raise RefError("the modes of a piecewise-linear element change the variables (a reference bug)")
            r.to_base = np.array([self.sys.idx[v] for v in r.sys.vars])
            r.init_selection()
            r.guard_rows = [(g, r._functional(g["f"]), g["c"]) for g in r.sys.guards]
            self._mode_cache[key] = r
        return r

    @staticmethod
    def _gval(r, z_m, g):
        _, L, c0 = g
        return float(_mm(L, z_m) + c0)

    def _consistent(self, modes, t, z_base, given=None, side=1):
        """(mode ref, modes, w) at t whose guards all hold: starts from modes, switches the elements whose guard
        is violated (an event iteration, as at initialisation). Storage values: the given initial values, or those
        of z_base (the state just before)."""
        modes = dict(modes)
        seen = set()
        for _ in range(4 * len(modes) + 8):
            r = self.mode_ref(modes)
            vals = []
            for cd in r.selected:
                key = (cd["elem"], cd["name"])
                vals.append(given[key] if given is not None and key in given else
                            float(_mm(self._functional(cd["f"]), z_base)))
            w = r._w_from(t, vals, side=side)
            z_m = _mm(r.P, r.F(t, side)) + (_mm(r.V, w) if r.d else 0)
            scale = max(1.0, float(np.max(np.abs(z_m), initial=0)))
            bad = None
            for g in r.guard_rows:
                v = self._gval(r, z_m, g)
                if (g[0]["dir"] > 0 and v > 1e-9 * scale) or (g[0]["dir"] < 0 and v < -1e-9 * scale):
                    bad = g[0]
                    break
            if bad is None:
                return r, modes, w
            modes[bad["elem"]] = bad["to"]
            key = tuple(sorted(modes.items()))
            if key in seen:
                raise RefError(f"no consistent mode for the piecewise-linear elements at t = {t:g}")
            seen.add(key)
        raise RefError(f"no consistent mode for the piecewise-linear elements at t = {t:g}")

    def _simulate_events(self, t_eval, t0=None):
        """Integrate in one set of modes, stop where a guard crosses zero (solve_ivp events), switch that element,
        carry the storage values and go on; source breakpoints as in _simulate."""
        from scipy.integrate import solve_ivp
        from scipy.optimize import brentq
        if not hasattr(self, "selected"):
            sel, dep, missing = self.init_selection()
            if missing:
                raise RefError(f"{missing} state(s) without an initial value")
        maxev = int(os.environ.get("OMCT_REF_MAX_EVENTS", "5000"))
        t_eval = np.asarray(t_eval, float)
        t0 = float(t_eval[0]) if t0 is None else float(t0)
        t1 = float(t_eval[-1])
        given = {(cd["elem"], cd["name"]): cd["value"] for cd in self.selected}
        wb = self._w_from(t0, [cd["value"] for cd in self.selected])
        zb = _mm(self.P, self.F(t0, 1)) + (_mm(self.V, wb) if self.d else 0)
        r, modes, w = self._consistent(self.sys.pwl, t0, zb, given)
        Z = np.zeros((len(t_eval), self.n))
        edges = [t0] + self.breaks(t0, t1) + [t1]
        dense, nev = [], 0
        wscale = self._wscale(wb, t0, t1, edges)
        self.switches = []
        which, used = np.zeros(len(t_eval), dtype=np.int64), {}

        def z_at(r, t, w_, side=1):
            z = _mm(r.P, r.F(t, side)) + (_mm(r.V, w_) if r.d else 0)
            zb_ = np.zeros(self.n)
            zb_[r.to_base] = z
            return zb_

        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            last = b == t1
            t = a
            while True:
                idx = np.nonzero((t_eval >= t) & ((t_eval < b) | (last & (t_eval <= b))))[0]
                hit = None
                if r.d:
                    evs = []
                    for g in r.guard_rows:
                        def ev(tt, w_, g=g, r=r, b=b):
                            sd = -1 if tt >= b else 1
                            return self._gval(r, _mm(r.P, r.F(tt, sd)) + _mm(r.V, w_), g)
                        ev.terminal, ev.direction = True, g[0]["dir"]
                        evs.append(ev)
                    with warnings.catch_warnings():         # scipy's Radau divides by a zero error norm
                        warnings.simplefilter("ignore", RuntimeWarning)
                        sol = solve_ivp(r._rhs(b), (t, b), w, method="Radau", rtol=1e-10, atol=1e-12 * wscale,
                                        jac=r.Ad, dense_output=True, events=evs or None)
                    if not sol.success:
                        raise RefError(f"integration failed: {sol.message}")
                    te = b
                    for k, tk in enumerate(sol.t_events or []):
                        if len(tk) and tk[0] > t + 1e-14 * max(1.0, abs(t)) and tk[0] < te:
                            te, hit = float(tk[0]), r.guard_rows[k][0]
                    w_end = sol.sol(te)
                    dense.append((t, te, sol, None, r))
                else:
                    # no states: the guards follow the sources; find a crossing on a fine grid, then brentq
                    te, w_end = b, w
                    grid = np.linspace(t, b, 401)
                    for g in r.guard_rows:
                        vals = [self._gval(r, _mm(r.P, r.F(x, -1 if x >= b else 1)), g) for x in grid]
                        for j in range(1, len(grid)):
                            lo, hi = vals[j - 1], vals[j]
                            if (g[0]["dir"] > 0 and lo < 0 <= hi) or (g[0]["dir"] < 0 and lo > 0 >= hi):
                                tz = brentq(lambda x, g=g: self._gval(r, _mm(r.P, r.F(x, -1 if x >= b else 1)), g),
                                            grid[j - 1], grid[j], xtol=1e-15, rtol=4 * EPS)
                                if t + 1e-14 * max(1.0, abs(t)) < tz < te:
                                    te, hit = float(tz), g[0]
                                break
                    dense.append((t, te, None, w, r))
                stop = te if hit is not None else b
                for i in idx:
                    ti = t_eval[i]
                    if ti < stop or (hit is None and last and ti == b):
                        w_i = sol.sol(ti) if r.d else w
                        Z[i] = z_at(r, ti, w_i, -1 if (ti >= b and hit is None) else 1)
                        which[i] = id(r)
                        used[id(r)] = r
                if hit is None:
                    break
                nev += 1
                if nev > maxev:
                    raise RefError(f"more than {maxev} switchings (chattering?) before t = {te:g}")
                z_left = z_at(r, te, w_end, -1 if te >= b else 1)
                modes[hit["elem"]] = hit["to"]
                r, modes, w = self._consistent(modes, te, z_left)
                self.switches.append((te, hit["elem"], hit["to"]))
                t = te
            if not last:
                z_left = z_at(r, b, w_end if r.d else w, -1)
                r, modes, w = self._consistent(modes, b, z_left, side=1)
        self.t, self.Z = t_eval, Z
        self._dense = dense
        out = self.values(Z)
        for rid, rm in used.items():          # products (losses) as the active mode defines them
            m = which == rid
            if rm is self or not m.any():
                continue
            Zm = Z[m][:, rm.to_base]
            for path, pr in rm.sys.products.items():
                terms = pr if isinstance(pr, list) else [(1.0, pr[0], pr[1])]
                out[path][m] = sum(cf * (_mm(Zm, rm._functional(f1))) * (_mm(Zm, rm._functional(f2))) for cf, f1, f2 in terms)
        return out

    def values(self, Z):
        out = {}
        for path, f in self.sys.paths.items():
            out[path] = _mm(Z, self._functional(f))
        for path, pr in self.sys.products.items():
            terms = pr if isinstance(pr, list) else [(1.0, pr[0], pr[1])]
            out[path] = sum(cf * (_mm(Z, self._functional(f1))) * (_mm(Z, self._functional(f2))) for cf, f1, f2 in terms)
        for path, spec in self.sys.funcs.items():
            if spec[0] == "rms":
                fs = spec[1]
                out[path] = np.sqrt(sum((_mm(Z, self._functional(f))) ** 2 for f in fs) / len(fs))
            elif spec[0] == "call":
                _, fn, deps = spec
                out[path] = np.asarray(fn(*[Z[:, self.sys.idx[d]] for d in deps]), float) * np.ones(Z.shape[0])
        return out

    def eigenvalues(self):
        """Eigenvalues of the reduced (consistent) dynamics: d values."""
        if self.events or getattr(self, "nonlinear", False):
            raise RefError("piecewise-linear or nonlinear elements: the reference does not linearise them")
        if self.d == 0:
            return np.zeros(0, complex)
        return np.linalg.eigvals(self.Ad)

    def pencil_eigenvalues(self):
        """Finite generalised eigenvalues of A + s B (a cross-check of eigenvalues())."""
        from scipy.linalg import eig
        w = eig(self.A0, -self.B0, right=False)
        return w[np.isfinite(w)]

    def steady(self, t):
        """Steady state with the sources frozen at their values at t (derivatives 0): {variable: value}, or
        raises RefError when it is not unique (free integrators, rigid-body motion). Cascades: the losses of the
        steady state without them, then the steady state with that heat. Piecewise-linear elements: the modes
        whose guards hold at the steady state."""
        if getattr(self, "nonlinear", False):
            raise RefError("nonlinear machines: no steady state in the reference (AC quantities oscillate)")
        casc = self.sys.cascades
        if not casc:
            z = self._steady_modes(t)
        else:
            try:
                self._casc_frozen = {f.key: 0.0 for f in casc}
                z1 = self._steady_modes(t)
                self._casc_frozen = {f.key: float(sum(cf * (_mm(self._functional(f1), z1)) * (_mm(self._functional(f2), z1))
                                                      for cf, f1, f2 in f.terms)) for f in casc}
                z = self._steady_modes(t)
            finally:
                self._casc_frozen = None
        return {k: float(v[0]) for k, v in self.values(z[None, :]).items()}

    def _steady_modes(self, t):
        if not self.events:
            return self._steady_z(t)
        modes, seen = dict(self.sys.pwl), set()
        for _ in range(4 * len(modes) + 8):
            r = self.mode_ref(modes)
            zm = r._steady_z(t)
            scale = max(1.0, float(np.max(np.abs(zm), initial=0)))
            bad = next((g[0] for g in r.guard_rows if (g[0]["dir"] > 0 and self._gval(r, zm, g) > 1e-9 * scale) or
                        (g[0]["dir"] < 0 and self._gval(r, zm, g) < -1e-9 * scale)), None)
            if bad is None:
                z = np.zeros(self.n)
                z[r.to_base] = zm
                return z
            modes[bad["elem"]] = bad["to"]
            key = tuple(sorted(modes.items()))
            if key in seen:
                break
            seen.add(key)
        raise RefError("no steady state with consistent modes of the piecewise-linear elements")

    def _steady_z(self, t):
        K = self.MAXORD + 1
        F0 = self.F(t, 1)
        for j in range(len(self.sys.fns)):
            F0[j * K + 1:(j + 1) * K] = 0.0
        zp = _mm(self.P, F0)
        if self.d:
            if np.linalg.matrix_rank(self.Ad, tol=1e-10 * max(1.0, np.max(np.abs(self.Ad)))) < self.d:
                raise RefError("no unique steady state (a free integrator or rigid-body motion)")
            w = -np.linalg.solve(self.Ad, _mm(self.Vp, _mm(self.Az, zp) + _mm(self.Gz, F0)))
            z = zp + _mm(self.V, w)
        else:
            z = zp
        return z

    def freq_response(self, inp: str, out_functional: dict, freqs):
        """Complex gain from the free input 'inp' to a linear functional {Modelica path: coef} at freqs [Hz]."""
        if self.events or getattr(self, "nonlinear", False):
            raise RefError("piecewise-linear or nonlinear elements: the reference does not linearise them")
        K = self.MAXORD + 1
        j = self.sys.fn_idx[id(self.input_fns[inp])]
        g = self.G0[:, j * K]
        L = np.zeros(self.n)
        for path, cf in out_functional.items():
            L += cf * self._functional(self.sys.paths[path])
        out = []
        for f in np.atleast_1d(freqs):
            M = self.A0 + 2j * math.pi * f * self.B0
            Zc = np.linalg.solve(M, -g)
            out.append(_mm(L, Zc))
        return np.array(out)

    def functional(self, terms):
        """Linear functional for an output given as [(coef, Modelica path)]; None if a term is a product."""
        f = {}
        for cf, path in terms:
            if path not in self.sys.paths:
                return None
            for x, c in self.sys.paths[path].items():
                f[x] = f.get(x, 0.0) + cf * c
        return f
