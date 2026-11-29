"""fluidref_thermal.py — thermal/energy balance, stream mixing, and thermal row assembly for FluidRef.

Mixin class inherited by ``FluidRef`` in ``fluidref.py``: handles thermal network setup, linear thermal
conductance solves, dynamic-pipe heat transfer and work terms, stream-connector mixing (``_energy`` and
``_h_outflow``), and thermal output row formatting (``_thermal_row``).
"""
from __future__ import annotations

import math

import numpy as np

from .fluidref_media import THERMAL, FluidRefError, local_alpha, medium_of, reg_step


class _FluidRefThermalMixin:
    """Thermal and energy-balance methods for FluidRef (FL9, FL11, FL12, FL14, FL15)."""

    def _thermal_setup(self, sysp):
        """Energy states and the thermal network: ideal mixing at each connection point (Modelica's stream
        connectors: the inflows' enthalpy weighted by their mass flows), isenthalpic static parts, a pump without a
        volume adding W / m_flow, storages with der(U) = Hb_flow + Qb_flow + Wb_flow (a vessel's Hb_flow includes
        m v^2/2 at ports with port_diameter), and a linear thermal network on the heat ports (IdealHeatTransfer of
        vessels: the port is at the fluid's T)."""
        net = self.net
        self.thermal, self.thermal_why = True, ""
        for e, d in net.elems.items():
            if d["kind"] in ("fl_boundary", "fl_mass_flow") and "T_in" in (d.get("enabled") or ()):
                self.thermal, self.thermal_why = False, f"{d['comp']}: input T_in (temperatures not in the reference)"
        for dp in self.dpipes:
            if dp["heat"] and dp["p"].get("heat_transfer", "ideal") not in ("constant", "local"):
                self.thermal, self.thermal_why = False, (f"{net.elems[dp['e']]['comp']}: ideal heat transfer (the "
                                                         f"volumes at the wall's temperature: not in the reference)")
        dyn = sysp.get("dynamics", "fixed_initial")
        if dyn != "fixed_initial" and (self.xvols or self.pvols):
            self.thermal, self.thermal_why = False, f"system dynamics {dyn} (temperatures from fixed_initial only)"
        if self.var and not self.thermal:
            raise FluidRefError(f"a liquid whose properties change with temperature, without its temperatures: "
                                f"{self.thermal_why}")
        self.h_bnd, self.T_bnd = {}, {}
        for e, d in net.elems.items():
            if d["kind"] in ("fl_boundary", "fl_mass_flow"):
                self.T_bnd[e] = float(d["params"]["T"])
                self.h_bnd[e] = medium_of(d["params"]).h(self.T_bnd[e])
        med0 = next((x["med"] for x in self.flows + self.tanks + self.xvols), medium_of({}))
        self.h_default = med0.h(self.T_amb)
        # the thermal network: nodes of heat ports; fixed by fixed_temperature, a capacitor or a vessel's heat port
        tnode = {}
        for ep, nid in net.node_of.items():
            if net.port_type(ep) == "heat":
                tnode[ep] = nid
        self.tnode = dict(tnode)
        self.cond, self.hflows, self.tfix, self.caps, self.tsens = [], [], {}, [], []

        def fix(n, how, who):
            if n in self.tfix and self.tfix[n] != how:
                raise FluidRefError(f"{who}: two parts fix one temperature (a fixed temperature, a capacitor or a "
                                    f"tank's heat port on one thermal node)")
            self.tfix[n] = how
        for e, d in sorted(net.elems.items()):
            k, p = d["kind"], d["params"]
            if k not in THERMAL:
                continue
            if k == "thermal_conductor":
                G = float(p["G"]) if p.get("G") is not None else float(p["k"]) * float(p["A"]) / float(p["L"])
                self.cond.append((self.tnode[f"{e}.port_a"], self.tnode[f"{e}.port_b"], G, e))
            elif k == "thermal_resistor":
                self.cond.append((self.tnode[f"{e}.port_a"], self.tnode[f"{e}.port_b"], 1.0 / float(p["R"]), e))
            elif k == "fixed_heat_flow":
                self.hflows.append((self.tnode[f"{e}.port"], float(p["Q_flow"]), float(p["alpha"]), float(p["T_ref"]), e))
            elif k == "fixed_temperature":
                fix(self.tnode[f"{e}.port"], ("T", float(p["T"])), d["comp"])
            elif k == "heat_capacitor":
                C_ = float(p["C"]) if p.get("C") is not None else float(p["m"]) * float(p["cp"])
                ci = len(self.caps)
                self.caps.append({"e": e, "C": C_, "T0": float(d["inits"]["T0"][0]), "n": self.tnode[f"{e}.port"]})
                fix(self.tnode[f"{e}.port"], ("cap", ci), d["comp"])
            elif k == "temperature_sensor":
                self.tsens.append((e, self.tnode[f"{e}.port"]))
        for ti, tk in enumerate(self.tanks):
            ep = f"{tk['e']}.heatPort"
            tk["hn"] = self.tnode.get(ep) if "heatPort" in (net.elems[tk["e"]].get("enabled") or ()) else None
            if tk["hn"] is not None:
                fix(tk["hn"], ("tank", ti), net.elems[tk["e"]]["comp"])
        for xi, xv in enumerate(self.xvols):         # a closed volume's heat port: IdealHeatTransfer, at medium.T
            xv["hn"] = None
            if xv["kind"] == "vol" and "heatPort" in (net.elems[xv["e"]].get("enabled") or ()):
                xv["hn"] = self.tnode.get(f"{xv['e']}.heatPort")
                if xv["hn"] is not None:
                    fix(xv["hn"], ("x", xi), net.elems[xv["e"]]["comp"])
        # a dynamic pipe's heat port: omct's ThermalCollector puts every heatPorts[i] at the wall node's T; each
        # volume is a node fixed at its T, joined to the wall by alpha_i pi D L/n nParallel (per instant: local)
        self.pcond = []
        for pi_, dp in enumerate(self.dpipes):
            if not dp["heat"] or dp["p"].get("heat_transfer") not in ("constant", "local"):
                continue
            wall = self.tnode.get(f"{dp['e']}.heat")
            for i in range(dp["n"]):
                vn = ("dpvol", dp["e"], i)
                fix(vn, ("x", dp["x0"] + i), net.elems[dp["e"]]["comp"])
                self.pcond.append((wall, vn, pi_, i))
        allt = set(self.tnode.values())
        self.tfree = sorted((n for n in allt if n not in self.tfix), key=str)
        self.has_tnet = bool(self.tnode)
        if (self.cond or self.hflows or self.caps or self.tsens) and not self.thermal:
            self.thermal_why += " (the thermal parts are then not computed either)"

    def _thermal_net(self, Tfix, extra=()):
        """Free node temperatures from the conductances (self.cond and extra, the pipes' of this instant) and heat
        flows (linear), and the heat into each fixing part {node: Q into the part fixing it}."""
        fi = {n: i for i, n in enumerate(self.tfree)}
        nf = len(fi)
        A, b = np.zeros((nf, nf)), np.zeros(nf)
        cond = list(self.cond) + list(extra)
        for na, nb, G, _ in cond:
            for n, m_ in ((na, nb), (nb, na)):
                if n in fi:
                    A[fi[n], fi[n]] += G
                    if m_ in fi:
                        A[fi[n], fi[m_]] -= G
                    else:
                        b[fi[n]] += G * Tfix[m_]
        for n, Q, al, Tr, _ in self.hflows:
            if n in fi:                       # injected Q (1 + al (T - Tr)) into the node
                A[fi[n], fi[n]] -= Q * al
                b[fi[n]] += Q * (1 - al * Tr)
        x = np.linalg.solve(A, b) if nf else np.zeros(0)
        T = dict(Tfix)
        T.update({n: x[i] for n, i in fi.items()})
        Qin = {n: 0.0 for n in Tfix}
        for na, nb, G, _ in cond:
            q = G * (T[na] - T[nb])              # from a to b
            if na in Qin:
                Qin[na] -= q
            if nb in Qin:
                Qin[nb] += q
        for n, Q, al, Tr, _ in self.hflows:
            if n in Qin:
                Qin[n] += Q * (1 + al * (T[n] - Tr))
        return T, Qin

    def _pump_power(self, i, m, pa, pb):
        """W_total: (pb - pa) V / eta, or MSL's quadraticPower (N/N0)^3 (rho/rho_nominal) P(V N0/N) per pump; rho the
        pump medium's, rho_nominal the density at p_default, T_default unless rho_power is given (FL5)."""
        f = self.flows[i]
        p, med = f["p"], f["med"]
        rho = med.d(self._Tpump[i])
        n0 = float(p["N_nominal"])
        n = float(p["N"]) if p.get("N") is not None else n0
        npar = float(p["nParallel"])
        if p.get("power") is not None:
            from .chains import quad_points
            pw, _ = quad_points(p["power"])
            c = np.linalg.solve(np.vander([r[0] for r in pw], 3, increasing=True), [r[1] for r in pw])
            rho_n = float(p["rho_power"]) if p.get("rho_power") is not None else med.d_nom
            vs = m / rho / npar * n0 / n
            return npar * (n / n0) ** 3 * (rho / rho_n) * (c[0] + c[1] * vs + c[2] * vs * vs)
        return (pb - pa) * (m / rho) / float(p["eta"])

    def _node_inflow(self, n, m):
        """The flows the elements and sources put into a hydraulic node."""
        q = 0.0
        for i, f in enumerate(self.flows):
            if f["b"] == n:
                q += m[i]
            if f["a"] == n:
                q -= m[i]
        for n_, ms, _, _ in self.sources:
            if n_ == n:
                q += ms
        return q

    def _vol_flows(self, m):
        """{(xvol index, j): ports[j].m_flow into a closed volume}: what the other components put into its
        connection point (one volume port there, no boundary, tank or source: __init__)."""
        q = self._q_orig(m)
        return {(xi, j): q.get(n0, 0.0) for xi, xv in enumerate(self.xvols) if xv["kind"] == "vol"
                for j, n0 in enumerate(xv["ports"], 1)}

    def _pipe_flow(self, dp, m, P):
        """A dynamic pipe's m_flows[1..n+1] (the volumes' mass changes included), vs, densities, port and volume
        pressures and dps_fg at one instant."""
        n, x0 = dp["n"], dp["x0"]
        sg = [m[i] for i in dp["segs"]]
        md = self._mdx[x0:x0 + n]
        mf = [sg[0] + md[0]] + sg + ([sg[-1] - md[n - 1]] if dp["st"] == "av_vb" else [])
        ds = [dp["med"].d(self._Tx[x0 + i], P[dp["vn"][i]]) for i in range(n)]
        A, npar = dp["A"], dp["npar"]
        vs = [0.5 * (mf[i] + mf[i + 1]) / ds[i] / A / npar for i in range(n)]
        dps = [P[self.flows[i]["a"]] - P[self.flows[i]["b"]] for i in dp["segs"]]
        return {"mf": mf, "vs": vs, "ds": ds, "pm": [P[v] for v in dp["vn"]], "pa": P[dp["na"]], "pb": P[dp["nb"]],
                "dps": dps}

    def _pipe_wb(self, dp, fl):
        """DynamicPipe's Wb_flows (vs A (dp/dx + friction - g dh d) nParallel, as MSL writes them per
        modelStructure)."""
        n, A, npar, g, dh = dp["n"], dp["A"], dp["npar"], self.g, dp["hi"]
        vs, pm, dps, pa, pb, ds = fl["vs"], fl["pm"], fl["dps"], fl["pa"], fl["pb"], fl["ds"]
        if n == 1:
            return [vs[0] * A * ((pb - pa) + sum(dps) - g * dh * ds[0]) * npar]
        W = [0.0] * n
        for i in range(1, n - 1):
            W[i] = vs[i] * A * ((pm[i + 1] - pm[i - 1]) / 2 + (dps[i - 1] + dps[i]) / 2 - g * dh * ds[i]) * npar
        W[0] = vs[0] * A * ((pm[1] - pm[0]) / 2 + dps[0] / 2 - g * dh * ds[0]) * npar
        if dp["st"] == "av_vb":
            W[n - 1] = vs[n - 1] * A * ((pm[n - 1] - pm[n - 2]) / 2 + dps[n - 2] / 2 - g * dh * ds[n - 1]) * npar
        else:
            W[n - 1] = vs[n - 1] * A * ((pb - pm[n - 2]) / 1.5 + dps[n - 2] / 2 + dps[n - 1] -
                                        g * dh * ds[n - 1]) * npar
        return W

    def _pipe_alphas(self, dp, fl):
        """Heat transfer coefficients of a dynamic pipe's volumes: alpha0 (constant) or LocalPipeFlowHeatTransfer
        with each volume's properties."""
        p, n = dp["p"], dp["n"]
        if p.get("heat_transfer") == "constant":
            return [float(p["alpha"])] * n
        med, D, x0 = dp["med"], dp["D"], dp["x0"]
        out = []
        for i, v in enumerate(fl["vs"], 1):
            T = self._Tx[x0 + i - 1]
            rho, mu, lam = fl["ds"][i - 1], med.mu(T), med.lam(T)
            Re = abs(v) * rho * D / mu
            Pr = mu * med.cp(T) / lam
            out.append(local_alpha(Re, Pr, D, dp["li"], (i - 0.5) if v >= 0 else (n - i + 0.5), lam))
        return out

    def _energy(self, Tc, m, P, ports=False):
        """(dU tanks, dU pump volumes, dU closed and pipe volumes, dT capacitors, details) at one instant, from the
        storages' state (_set_state) and this instant's flows. Mixing at each connection point of the network (the
        study's, not the joined hydraulic nodes). details['mdp'], ['mdx']: the volumes' mass changes these energies
        imply (V d'(T) dT/dt); ['hout'], ['instream']: the ports' h_outflow and inStream (ports, or T-dependent
        media)."""
        nt = len(self.tanks)
        Tt = self._Tt
        for xi in self.gstate:                    # a gas volume with its own mass takes its node's net inflow
            self._mdx[xi] = self._node_inflow(self.xvols[xi]["node"], m)
        ht = np.array([tk["med"].h(Tt[i]) for i, tk in enumerate(self.tanks)])
        Tp, Tx = self._Tp, self._Tx
        hp = np.array([pv["med"].h(Tp[j]) for j, pv in enumerate(self.pvols)])
        hx = np.array([xv["med"].h(Tx[j]) for j, xv in enumerate(self.xvols)])
        W = {}
        for i, f in enumerate(self.flows):
            if f["k"] == "fl_pump":
                W[i] = self._pump_power(i, m[i], P[f["a"]], P[f["b"]])
        # discharges into each connection point: (weight, constant h) or (weight, upstream node, added h), and the
        # port that discharges (inStream at a port excludes its own outflow)
        dis = {}

        def add(n, w, h=None, up=None, extra=0.0, own=None):
            if w > 0:
                dis.setdefault(n, []).append((w, h, up, extra, own))
        ff = self._fixed_flows(m)
        for e, j, n0 in self.fixed_ports:
            mp = ff[(e, j)]
            if e in self.h_bnd:
                add(n0, -mp, h=self.h_bnd[e], own=(e, j))
            else:
                ti = next(i for i, tk in enumerate(self.tanks) if tk["e"] == e)
                add(n0, -mp, h=ht[ti], own=(e, j))
        q_nosrc = None
        for n, ms, e, orig in self.sources:
            if len(orig) == 1:
                add(orig[0], ms, h=self.h_bnd[e], own=(e, 1))
            else:
                q_nosrc = self._q_orig(m, False) if q_nosrc is None else q_nosrc
                for j, n0 in enumerate(orig, 1):
                    add(n0, -q_nosrc.get(n0, 0.0), h=self.h_bnd[e], own=(e, j))
        vq = self._vol_flows(m)
        for (xi, j), mp in vq.items():
            add(self.xvols[xi]["ports"][j - 1], -mp, h=hx[xi], own=(self.xvols[xi]["e"], j))
        pflows = {}                   # a pump volume's port flows (into the pump): port_a, port_b
        for jv, pv in enumerate(self.pvols):
            i = pv["i"]
            pflows[i] = (m[i], -(m[i] - self._mdp[jv]))
        for i, f in enumerate(self.flows):
            mi = m[i]
            if f["k"] == "tank_port":
                add(f["a0"], -mi, h=ht[f["ti"]], own=f["own"])
                continue
            if f["k"] == "dp_seg":
                continue
            if "vol" in f:
                fa, fb = pflows[i]
                add(f["a0"], -fa, h=hp[f["vol"]], own=f["e"])
                add(f["b0"], -fb, h=hp[f["vol"]], own=f["e"])
                continue
            dst, src = (f["b0"], f["a0"]) if mi > 0 else (f["a0"], f["b0"])
            ex = W[i] / abs(mi) if i in W and abs(mi) > 0 else 0.0
            if f["k"] == "fl_pipe":          # StaticPipe: h_outflow(b) = inStream(a) - g height_ab, and back
                ex = -self.g * float(f["p"]["height_ab"]) * (1.0 if mi > 0 else -1.0)
            add(dst, abs(mi), up=src, extra=ex, own=f["e"])
        pfl = []
        for dp in self.dpipes:                   # a pipe's ports discharge its end volumes' h
            fl = self._pipe_flow(dp, m, P)
            pfl.append(fl)
            if fl["mf"][0] < 0:
                add(dp["a0"], -fl["mf"][0], h=hx[dp["x0"]], own=dp["e"])
            if fl["mf"][-1] > 0:
                add(dp["b0"], fl["mf"][-1], h=hx[dp["x0"] + dp["n"] - 1], own=dp["e"])
        keys = list(dict.fromkeys(list(self.nodes) + list(self.nodes_root) +
                                  [f[x] for f in self.flows for x in ("a0", "b0")]))
        ix = {n: i for i, n in enumerate(keys)}
        A, b = np.zeros((len(keys), len(keys))), np.zeros(len(keys))
        for n in keys:
            r = ix[n]
            items = dis.get(n, [])
            wsum = sum(w for w, *_ in items)
            if wsum <= 0:
                A[r, r], b[r] = 1.0, self.h_default
                continue
            A[r, r] = wsum
            for w, h, up, extra, _ in items:
                if up is None:
                    b[r] += w * h
                else:
                    A[r, ix[up]] -= w
                    b[r] += w * extra
        hmix = dict(zip(keys, np.linalg.solve(A, b)))
        hout, instream = self._h_outflow(dis, hmix, m, W, ht, hp, hx) if (ports or self.var) else ({}, None)
        # heat ports
        Tfix = {}
        for n, how in self.tfix.items():
            Tfix[n] = {"T": lambda v: v, "cap": lambda v: Tc[v], "tank": lambda v: Tt[v],
                       "x": lambda v: Tx[v]}[how[0]](how[1])
        alphas = [self._pipe_alphas(dp, pfl[pi_]) if dp["heat"] and dp["p"].get("heat_transfer") in
                  ("constant", "local") else None for pi_, dp in enumerate(self.dpipes)]
        extra = [(wall, vn, alphas[pi_][i] * math.pi * self.dpipes[pi_]["D"] * self.dpipes[pi_]["li"] *
                  self.dpipes[pi_]["npar"], None) for wall, vn, pi_, i in self.pcond]
        Tnet, Qin = self._thermal_net(Tfix, extra) if (self.tnode or extra) else ({}, {})
        dUt = np.zeros(nt)
        Qt = np.zeros(nt)
        for ti, tk in enumerate(self.tanks):
            H = 0.0
            for j in range(1, len(tk["ports"]) + 1):
                if (tk["e"], j) in ff:
                    mp = ff[(tk["e"], j)]
                    n0 = tk["ports"][j - 1]
                    H += mp * (hmix[n0] if mp > 0 else ht[ti])
            for j, i in tk["loss"]:
                f = self.flows[i]
                mi = m[i]
                Ap = math.pi / 4 * f["D"] ** 2
                # ports_E_flow: m v^2/2, v with the density of the actual stream (portVelocities)
                rho_s = tk["med"].d(self._pT[i][0]) if mi > 0 else tk["med"].d(Tt[ti])
                H += mi * (hmix[f["a0"]] if mi > 0 else ht[ti]) + mi * 0.5 * (mi / (rho_s * Ap)) ** 2
            Qt[ti] = Qin.get(tk["hn"], 0.0) if tk.get("hn") is not None else 0.0
            dUt[ti] = H + Qt[ti]
        dUp = np.zeros(len(self.pvols))
        for jv, pv in enumerate(self.pvols):
            i = pv["i"]
            f = self.flows[i]
            fa, fb = pflows[i]
            dUp[jv] = (fa * (hmix[f["a0"]] if fa > 0 else hp[jv]) + fb * (hmix[f["b0"]] if fb > 0 else hp[jv]) +
                       W[i])
        dUx = np.zeros(len(self.xvols))
        Qx = np.zeros(len(self.xvols))
        for xi, xv in enumerate(self.xvols):
            if xv["kind"] == "vol":
                H = sum(mp * (hmix[xv["ports"][j - 1]] if mp > 0 else hx[xi])
                        for (x_, j), mp in vq.items() if x_ == xi)
                Qx[xi] = Qin.get(xv["hn"], 0.0) if xv["hn"] is not None else 0.0
                dUx[xi] = H + Qx[xi]
        pdet = []
        sx = np.zeros(len(self.xvols))         # dE/d(dm/dt) of a pipe's end volume: its port's stream enthalpy
        for pi_, dp in enumerate(self.dpipes):
            fl, n, x0 = pfl[pi_], dp["n"], dp["x0"]
            h = hx[x0:x0 + n]
            mf = fl["mf"]
            H = [mf[0] * (hmix[dp["a0"]] if mf[0] > 0 else h[0])]
            H += [mf[i] * (h[i - 1] if mf[i] >= 0 else h[i]) for i in range(1, n)]
            H += [mf[n] * (h[n - 1] if mf[n] > 0 else hmix[dp["b0"]])]
            Hb = [H[i] - H[i + 1] for i in range(n)]
            sx[x0] = hmix[dp["a0"]] if mf[0] > 0 else h[0]          # port_a.m_flow = m_flows[2] + dm1/dt
            if dp["st"] == "av_vb":                                   # port_b.m_flow = -(m_flows[n] - dmn/dt)
                sx[x0 + n - 1] = h[n - 1] if mf[n] > 0 else hmix[dp["b0"]]
            Wb = self._pipe_wb(dp, fl)
            Qb = [Qin.get(("dpvol", dp["e"], i), 0.0) for i in range(n)]
            for i in range(n):
                Qx[x0 + i] = Qb[i]
                dUx[x0 + i] = Hb[i] + Wb[i] + Qb[i]
            pdet.append({"H": H, "Hb": Hb, "Wb": Wb, "Qb": Qb, "alphas": alphas[pi_], "mf": mf})
        dTc = np.array([Qin.get(c["n"], 0.0) / c["C"] for c in self.caps])

        def mdot(med, V, T, dU, p=None, s_=0.0, md0=0.0):
            """der(m) = V d'(T) dT/dt (p fixed) with der(U) = der(m) u + m u' dT/dt = E, where E took md0 through a
            port of stream enthalpy s_: E(md) = dU + s_ (md - md0), solved for md (a gas at a boundary couples
            strongly: a fixed point would not converge)."""
            if not med.var:
                return 0.0
            dd = med.dd(T, p)
            k = V * dd / (V * med.d(T, p) * med.du(T))
            return k * (dU - s_ * md0) / (1 + k * med.u(T) - k * s_)
        mdp = np.array([mdot(pv["med"], pv["V"], Tp[j], dUp[j]) for j, pv in enumerate(self.pvols)])
        mdx = np.array([self._mdx[j] if xv["mode"] == "state" else
                        mdot(xv["med"], xv["V"], Tx[j], dUx[j], self._px[j] if xv["med"].gas else None,
                             sx[j], self._mdx[j])
                        for j, xv in enumerate(self.xvols)])
        return dUt, dUp, dUx, dTc, {"hmix": hmix, "Tt": Tt, "Tp": Tp, "Tx": Tx, "hx": hx, "Tnet": Tnet, "Qin": Qin,
                                    "Qt": Qt, "Qx": Qx, "W": W, "pipes": pdet, "hout": hout, "instream": instream,
                                    "mdp": mdp, "mdx": mdx, "pflows": pflows}

    def _h_outflow(self, dis, hmix, m, W, ht, hp, hx):
        """({Modelica path of a port's h_outflow: value}, inStream(node, port)) as MSL defines them (FL12): a
        storage's ports carry its medium.h; a static part's port_a carries inStream at port_b and back
        (PartialTwoPortTransport); a pump without a volume carries medium.h = inStream(inlet) + W/|m| (its steady
        energy balance); pressure sensors Medium.h_default. inStream at a port (Modelica's stream connectors): the
        other ports' outflows at its connection point mixed by their flows; without any outflow there, the other
        port's h_outflow (two ports) or their mean."""
        net = self.net
        vals = {}
        for n, items in dis.items():
            vals[n] = [(own, w, h if up is None else hmix[up] + extra) for w, h, up, extra, own in items]
        H, rules, at = {}, [], {}            # rules: (path, own, kind, data) of the ports that depend on inStream

        def port(path, node, own, value=None, rule=None):
            at.setdefault(node, []).append((own, path))
            if rule is None:
                H[path] = value
            else:
                rules.append((path, own, rule))
        for e, j, n0 in self.fixed_ports:
            v = self.h_bnd[e] if e in self.h_bnd else ht[next(i for i, tk in enumerate(self.tanks) if tk["e"] == e)]
            port(f"{e}.ports[{j}].h_outflow", n0, (e, j), v)
        for _, _, e, orig in self.sources:
            for j, n0 in enumerate(orig, 1):
                port(f"{e}.ports[{j}].h_outflow", n0, (e, j), self.h_bnd[e])
        for xi, xv in enumerate(self.xvols):
            if xv["kind"] == "vol":
                for j, n0 in enumerate(xv["ports"], 1):
                    port(f"{xv['e']}.ports[{j}].h_outflow", n0, (xv["e"], j), hx[xi])
        for i, f in enumerate(self.flows):
            e, k = f["e"], f["k"]
            if k == "tank_port":
                port(f"{e}.ports[{f['j']}].h_outflow", f["a0"], f["own"], ht[f["ti"]])
            elif k == "dp_seg":
                continue
            elif "vol" in f:
                port(f"{e}.port_a.h_outflow", f["a0"], e, hp[f["vol"]])
                port(f"{e}.port_b.h_outflow", f["b0"], e, hp[f["vol"]])
            elif k == "fl_pump":
                port(f"{e}.port_a.h_outflow", f["a0"], e, rule=("pump", f, i))
                port(f"{e}.port_b.h_outflow", f["b0"], e, rule=("pump", f, i))
            else:
                gh = self.g * float(f["p"]["height_ab"]) if k == "fl_pipe" else 0.0
                port(f"{e}.port_a.h_outflow", f["a0"], e, rule=("pass", f["b0"], gh))
                port(f"{e}.port_b.h_outflow", f["b0"], e, rule=("pass", f["a0"], -gh))
        for dp in self.dpipes:
            port(f"{dp['e']}.port_a.h_outflow", dp["a0"], dp["e"], hx[dp["x0"]])
            port(f"{dp['e']}.port_b.h_outflow", dp["b0"], dp["e"], hx[dp["x0"] + dp["n"] - 1])
        for e, d in net.elems.items():       # PartialAbsoluteSensor, PartialRelativeSensor: h_default (20 degC)
            if d["kind"] in ("fl_pressure", "fl_relative_pressure"):
                hd = medium_of(d["params"]).h_default
                for pn in (("port",) if d["kind"] == "fl_pressure" else ("port_a", "port_b")):
                    port(f"{e}.{pn}.h_outflow", net.node_of[f"{e}.{pn}"], e, hd)

        def instream(n, own):
            its = [(w, hv) for o, w, hv in vals.get(n, ()) if o != own]
            ws = sum(w for w, _ in its)
            if ws > 0:
                return sum(w * hv for w, hv in its) / ws
            others = [H.get(pth) for o, pth in at.get(n, ()) if o != own]
            others = [v for v in others if v is not None]
            return sum(others) / len(others) if others else hmix.get(n, self.h_default)
        for _ in range(len(rules) + 1):       # a chain of parts without flow passes its ends' h along
            changed = False
            for path, own, rule in rules:
                if rule[0] == "pass":
                    v = instream(rule[1], own) + rule[2]
                else:
                    f, i = rule[1], rule[2]
                    mi = m[i]
                    v = (instream(f["a0"], own) + W[i] / mi if mi > 0 else
                         instream(f["b0"], own) + W[i] / -mi if mi < 0 else instream(f["a0"], own))
                if H.get(path) is None or abs(H[path] - v) > 1e-15 * max(1.0, abs(v)):
                    H[path], changed = v, True
            if not changed:
                break
        return H, instream

    def _thermal_row(self, x, m, P, en) -> dict:
        dUt, dUp, dUx, dTc, D = en
        out, net = dict(D["hout"]), self.net
        nt, nv, nx = self._split
        mt, Ut, Up, Ux, Tc = self._unpack(x)
        for ti, tk in enumerate(self.tanks):
            e = tk["e"]
            out[f"{e}.medium.T"] = D["Tt"][ti]
            out[f"{e}.U"] = Ut[ti]
            # OpenTank: Wb_flow = 0 (singleState media), Qb_flow = the heat port's, ports_E_flow: m v^2/2 at ports
            # with port_diameter (portsData_height 0; v with the actual stream's density), else 0
            out[f"{e}.Qb_flow"] = D["Qt"][ti]
            out[f"{e}.Wb_flow"] = 0.0
            if tk.get("hn") is not None:
                out[f"{e}.heatPort.T"] = out[f"{e}.medium.T"]
                out[f"{e}.heatPort.Q_flow"] = out[f"{e}.Qb_flow"]
            loss = dict(tk["loss"])
            for j in range(1, len(tk["ports"]) + 1):
                if j in loss:
                    i = loss[j]
                    f = self.flows[i]
                    Ap = math.pi / 4 * f["D"] ** 2
                    mm = m[i]
                    rho_s = tk["med"].d(self._pT[i][0]) if mm > 0 else tk["med"].d(D["Tt"][ti])
                    out[f"{e}.ports_E_flow[{j}]"] = mm * 0.5 * (mm / (rho_s * Ap)) ** 2
                else:
                    out[f"{e}.ports_E_flow[{j}]"] = 0.0
        pv_of = {pv["i"]: jv for jv, pv in enumerate(self.pvols)}
        for i, f in enumerate(self.flows):          # pumps (PartialPump: Wb_flow = W_total, no heat transfer)
            if f["k"] == "fl_pump":
                e = f["e"]
                out[f"{e}.U"] = Up[pv_of[i]] if i in pv_of else 0.0
                out[f"{e}.Qb_flow"] = 0.0
                out[f"{e}.Wb_flow"] = D["W"][i]
        for jv, pv in enumerate(self.pvols):
            out[f"{self.flows[pv['i']]['e']}.medium.T"] = D["Tp"][jv]
        for i, f in enumerate(self.flows):         # monitoring.state_in.T: inStream at port_a (NPSH, FL16)
            if f["k"] == "fl_pump":
                out[f"{f['e']}.monitoring.state_in.T"] = self._pT[i][0]
        for xi, xv in enumerate(self.xvols):
            if xv["kind"] != "vol":
                continue
            e = xv["e"]
            out[f"{e}.medium.T"] = D["Tx"][xi]
            out[f"{e}.U"] = Ux[xi]
            out[f"{e}.Qb_flow"] = D["Qx"][xi]
            out[f"{e}.Wb_flow"] = 0.0
            for j in range(1, len(xv["ports"]) + 1):           # no portsData: no kinetic energy at the ports
                out[f"{e}.ports_E_flow[{j}]"] = 0.0
            if xv["hn"] is not None:
                out[f"{e}.heatPort.T"] = out[f"{e}.medium.T"]
                out[f"{e}.heatPort.Q_flow"] = out[f"{e}.Qb_flow"]
        for pi_, dp in enumerate(self.dpipes):
            e, n, x0 = dp["e"], dp["n"], dp["x0"]
            det = D["pipes"][pi_]
            for i in range(n):
                k1 = i + 1
                out[f"{e}.mediums[{k1}].T"] = D["Tx"][x0 + i]
                out[f"{e}.mediums[{k1}].h"] = D["hx"][x0 + i]
                out[f"{e}.Us[{k1}]"] = Ux[x0 + i]
                for nm, key in (("Hb_flows", "Hb"), ("Wb_flows", "Wb"), ("Qb_flows", "Qb")):
                    out[f"{e}.{nm}[{k1}]"] = det[key][i]
            for i in range(n + 1):
                out[f"{e}.H_flows[{i + 1}]"] = det["H"][i]
            if dp["heat"] and dp["p"].get("heat_transfer") in ("constant", "local"):
                Tw = D["Tnet"].get(self.tnode.get(f"{e}.heat"), np.nan)
                for i in range(n):
                    out[f"{e}.heatTransfer.Q_flows[{i + 1}]"] = det["Qb"][i]
                    out[f"{e}.heatPorts[{i + 1}].Q_flow"] = det["Qb"][i]
                    out[f"{e}.heatPorts[{i + 1}].T"] = Tw
                    out[f"{e}.heatTransfer.alphas[{i + 1}]"] = det["alphas"][i]
                out[f"omct_{e}_coll.port_b.Q_flow"] = sum(det["Qb"])
                out[f"omct_{e}_coll.port_b.T"] = Tw
        for i, f in enumerate(self.flows):
            if f["k"] == "fl_temperature":       # TemperatureTwoPort: regStep(m_flow, T_a_inflow, T_b_inflow)
                Ta, Tb = self._pT[i]
                out[f"{f['e']}.T"] = reg_step(m[i], Ta, Tb, self.m_small)
        # thermal parts
        Tn = D["Tnet"]
        for ci, c in enumerate(self.caps):
            e = c["e"]
            out[f"{e}.T"] = Tc[ci]
            out[f"{e}.der_T"] = D["Qin"].get(c["n"], 0.0) / c["C"]
            out[f"{e}.port.T"] = out[f"{e}.T"]
            out[f"{e}.port.Q_flow"] = out[f"{e}.der_T"] * c["C"]
        for na, nb, G, e in self.cond:
            Ta, Tb = Tn[na], Tn[nb]
            out.update({f"{e}.port_a.T": Ta, f"{e}.port_b.T": Tb, f"{e}.dT": Ta - Tb, f"{e}.Q_flow": G * (Ta - Tb),
                        f"{e}.port_a.Q_flow": G * (Ta - Tb), f"{e}.port_b.Q_flow": -G * (Ta - Tb)})
        for n, Q, al, Tr, e in self.hflows:
            T_ = Tn[n]
            out.update({f"{e}.port.T": T_, f"{e}.port.Q_flow": -Q * (1 + al * (T_ - Tr))})
        for e, d in net.elems.items():
            if d["kind"] == "fixed_temperature":
                n = self.tnode[f"{e}.port"]
                out[f"{e}.port.T"] = Tn[n]
                out[f"{e}.port.Q_flow"] = D["Qin"].get(n, 0.0)
        for e, n in self.tsens:
            out[f"{e}.T"] = out[f"{e}.port.T"] = Tn[n]
        return out
