"""ref_nonlinear.py — nonlinear ODE/DAE integration mixin for Ref.

Mixin class inherited by ``Ref`` in ``ref.py``: handles nonlinear term reduction as inputs
(``_nl_ode``), ODE integration with strongly-connected Newton blocks (``_simulate_nl_ode``),
PMSM current-feed re-orientation (``_alt_orientation``), and fallback Radau IIA DAE integration
via ``refnl`` (``_simulate_nl``).
"""
from __future__ import annotations

import warnings

import numpy as np

from .ref_signals import RefError, _ODEDense, _mm, _particular_on
from .ref_stamp import _reduce_linear_hidden


class _RefNonlinearMixin:
    """Nonlinear ODE reduction and Radau IIA DAE integration methods for Ref."""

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
        cls = self.__class__
        sub = cls.__new__(cls)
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
        alt = self.__class__(self.net, orient=pm)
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
