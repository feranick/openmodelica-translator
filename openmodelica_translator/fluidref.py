"""fluidref.py — the reference implementation for Modelica.Fluid liquid networks (V5 FL4).

An independent solver of the same equations MSL 4.0.0 writes for constant-density liquids, ported from the MSL
sources (tag v4.0.0) rather than reused: what OpenModelica must reproduce. Covered (covered(net)):

  media       water (ConstantPropertyLiquidWater), custom liquids {rho, cp, eta, lambda}, and (FL14) glycol47 and
              essotherm650 (Incompressible.TableBased: density, cp, conductivity and log viscosity quadratic in T;
              flows then depend on the temperatures, volumes' masses on their T); (FL15) the ideal gases air
              (DryAirNasa) and simple_air: a gas volume holds mass and energy and sets its node's pressure
              (p = m R T / V), or follows a boundary's pressure where it sits on one; fl_valve_gas
              (ValveCompressible, choked flow); densities at each port's p and T
  kinds       fl_boundary, fl_mass_flow, fl_pipe (friction detailed or nominal_laminar),
              fl_resistance (a > 0), fl_orifice, fl_valve (check valve too), fl_valve_linear, fl_pump (constant
              speed, check valve too, a volume too), fl_tank (port losses too; system dynamics fixed_initial),
              fl_dynamic_pipe (FL11: friction detailed or nominal_laminar, modelStructure av_vb or av_b; heat
              constant or local), fl_volume (FL11), fl_pressure, fl_temperature, fl_mass_flow_sensor,
              fl_volume_flow_sensor, fl_relative_pressure, fl_system
  thermal     temperatures (FL9): mixing at connection points, tanks, pump volumes, closed volumes and the volumes of
              dynamic pipes, a pump's W, a pipe's Wb_flows, and a linear thermal network on the heat ports
              (fixed_temperature, fixed_heat_flow, thermal_conductor, thermal_resistor, heat_capacitor,
              temperature_sensor); T_in inputs, a dynamic pipe's ideal heat transfer and system dynamics other than
              fixed_initial switch temperatures off
  not         anything else outside Modelica.Fluid, inputs that change the flows (p_in, m_flow_in, opening, w_in);
              T-dependent liquids and gases without temperatures (T_in, ideal pipe heat transfer, dynamics other
              than fixed_initial); two gas volumes on one connection point; gases in pumps or tanks

Hydraulics are algebraic (momentum steady, MSL's default): at each instant, node pressures and component flows from
a Newton solve of the component relations and the node mass balances (a node holding a volume takes its mass change
V d'(T) dT/dt); boundaries and tank ports fix pressures (p_ambient + rho g level: OpenTank without portsData); the
states are the tanks' masses and energies, the volumes' energies and the capacitors' temperatures (level_start,
T_start fixed), integrated with Radau (rtol 1e-10). With constant-density liquids the temperatures follow the flows;
with T-dependent ones each instant repeats hydraulics -> mixing and energy -> the port states (densities,
viscosities at inStream of each port, the pumps' medium, the volumes' T) and the volumes' mass changes until they
agree to 1e-11 K (FL14).

MSL relations ported (Modelica.Fluid 4.0.0, tag v4.0.0; planning.md V5 FL4):
  static     StaticPipe: port_b.h_outflow = inStream(port_a.h_outflow) - g height_ab and back (the potential energy)
  pipe       WallFriction.Detailed.massFlowRate_dp_staticHead: Detailed.Internal.m_flow_of_dp_fric outside dp_small
             of the static head (Hagen-Poiseuille below Re1 = min((745 e^(...))^0.97, 4000), Colebrook-White above,
             a log-log cubic Hermite up to Re2 = 4000), regFun3 within (not LaminarAndQuadraticTurbulent's Internal);
             NominalLaminarFlow: dp = rho g dh + dp_nominal/m_flow_nominal m
  orifice    m = regRoot2(dp, dp_small, rho/k, rho/k), k = 8 zeta / (pi^2 D^4)
  resistance m = rho sign(dp)(-b/2a + sqrt((b/2a)^2 + |dp|/a)) (b > 0); rho SmoothPower(dp/a, dp_min/a, 0.5) (b = 0)
  valve      m = rc(opening) Av regRoot2(dp, dp_small, rho, rho) (opening_actual = opening without the filter:
             leakageOpening only feeds the filter); Av = 27.7e-6 Kv, 24e-6 Cv, Av, or the op point
             m_nom / (rc(1) sqrt(rho) regRoot(dp_nom, dp_small)); rc linear, quadratic, equal percentage
  linear     m = opening m_nom / dp_nom dp
  check      valve: m = rc Av sqrt(rho) regRoot2(dp, dp_small, 1, 0, use_yd0, 0); pump (NoHomotopy): MSL's s,
             head = (N/N0)^2 H(s/rho N0/N) for s > 0, (N/N0)^2 H(0) - s (1 m per kg/s) else, m = nParallel max(s, 0)
  tank ports with port_diameter (use_portsData, VesselPortsData zeta_out 0.5, zeta_in 1.04): ports[i].p =
             p_static + 0.5/A_p^2 regSquare2(m, m_flow_small, (zeta_in - 1 + A_p^2/A^2)/rho pen,
             (zeta_out + 1 - A_p^2/A^2)/rho/pen), pen = regStep(level - 0.1 D, 1, 1e-3, 0.1 D)
  pump       p_b - p_a = rho g (N/N0)^2 H(V N0 / N); H linearFlow, quadraticFlow, polynomialFlow (linear outside the
             points); W = dp V / eta, or with a power curve (FL5) MSL's quadraticPower:
             W = (N/N0)^3 (rho/rho_nominal) P(V N0 / N), eta = dp V / W
  dynamic    DynamicPipe (PartialTwoPortFlow, FL11): nNodes volumes of length L/n; momentum steady (system default),
  pipe       so the flow model's nFM segments are static pipes in series between the volumes' pressures: av_vb
             (default) n-1 segments, port_a.p = mediums[1].p, port_b.p = mediums[n].p, pathLengths
             {1.5, 1, ..., 1, 1.5} L/n (L for n = 2); av_b n segments of L/n, the last to port_b; each segment
             DetailedPipeFlow (massFlowRate_dp_staticHead, dp_small/nFM, the segment's static head) or
             NominalLaminarFlow (dp_nominal/nFM); constant density: every m_flows equal. Energy per volume:
             der(Us) = Hb_flows + Wb_flows + Qb_flows, upwind H_flows (semiLinear), Wb_flows as DynamicPipe writes
             them (vs A (dp/dx + friction - g dh rho)), Qb_flows = ConstantFlowHeatTransfer alpha0 pi D L/n
             (T_wall - T_i) nParallel or LocalPipeFlowHeatTransfer (Gnielinski / Hausen spliced at Re 6150 +- 3850)
             through omct's ThermalCollector (every heatPorts[i] at the wall node's T)
  volume     ClosedVolume without portsData: every port at medium.p, U with the ports' enthalpy flows and an ideal
             heat port (heatPort.T = medium.T)
"""
from __future__ import annotations

import math

import numpy as np

from . import catalog as C
from .fluidref_media import (
    COVERED,
    CV2AV,
    EPS,
    HYDRAULIC_INPUTS,
    KV2AV,
    P_DEFAULT,
    P_REF_TABLE,
    P_REFERENCE,
    RE_TURBULENT,
    R_UNIVERSAL,
    T0_MEDIUM,
    T_DEFAULT,
    T_REFERENCE,
    TABLES,
    THERMAL,
    TWO_PORT,
    ZERO_DP,
    ConstLiquid,
    FluidRefError,
    IdealGas,
    TableLiquid,
    T_of_U,
    covered,
    cubic_hermite_d,
    local_alpha,
    m_flow_of_dp_fric,
    medium_of,
    pipe_detailed,
    pump_curve,
    reg_fun3,
    reg_root,
    reg_root2,
    reg_square2,
    reg_step,
    smooth_power,
    splice,
    valve_char,
)

__all__ = [
    "COVERED", "CV2AV", "EPS", "HYDRAULIC_INPUTS", "KV2AV", "P_DEFAULT", "P_REF_TABLE",
    "P_REFERENCE", "RE_TURBULENT", "R_UNIVERSAL", "T0_MEDIUM", "T_DEFAULT", "T_REFERENCE",
    "TABLES", "THERMAL", "TWO_PORT", "ZERO_DP", "ConstLiquid", "FluidRef", "FluidRefError",
    "IdealGas", "TableLiquid", "T_of_U", "covered", "cubic_hermite_d", "local_alpha",
    "m_flow_of_dp_fric", "medium_of", "pipe_detailed", "pump_curve", "reg_fun3", "reg_root",
    "reg_root2", "reg_square2", "reg_step", "smooth_power", "splice", "valve_char",
]

from .fluidref_thermal import _FluidRefThermalMixin  # noqa: E402


# ---- the network ----------------------------------------------------------------------------------------------------
class FluidRef(_FluidRefThermalMixin):
    """The liquid network of a covered study (covered(net)): simulate(t) -> {Modelica path: values}. Drop-in for
    ref.Ref where the runner and the fit use it (exact, not_exact, events, breaks, simulate, steady).

    At each instant (FL14): the hydraulics (flows, pressures) from the component relations and the node balances,
    where a node holding a volume takes its mass change (V d'(T) dT/dt); then the mixing at the connection points,
    the storages' energy balances, the port temperatures the relations use (densities, viscosities) and the volumes'
    mass changes; the two repeated until they agree (one pass for constant-density liquids)."""

    exact, events, fluid = True, [], True

    def __init__(self, net):
        ok, why = covered(net)
        if not ok:
            raise FluidRefError(why)
        self.net, self.not_exact = net, []
        sysp = next((d["params"] for d in net.elems.values() if d["kind"] == "fl_system"), {})
        self.g = float(sysp.get("g", 9.80665))
        self.p_amb = float(sysp.get("p_ambient", 101325.0))
        self.dp_small = float(sysp.get("dp_small", 1.0))
        self.m_small = float(sysp.get("m_flow_small", 0.01))
        self.T_amb = float(sysp.get("T_ambient", 293.15))
        self.p_start = self.p_amb                       # System.p_start = p_ambient
        # nodes: the network's, with a mass-flow source's ports joined (they share its medium.p: PartialSource)
        parent = {}

        def find(n):
            while parent.get(n, n) != n:
                n = parent[n]
            return n
        for e, d in sorted(net.elems.items()):
            if d["kind"] in ("fl_mass_flow", "fl_volume"):     # a closed volume's ports: all at medium.p
                ns = [net.node_of[f"{e}.port[{j}]"] for j in range(1, d.get("multi_n", {}).get("port", 0) + 1)]
                for n in ns[1:]:
                    a, b = find(ns[0]), find(n)
                    if a != b:
                        parent[b] = a
        self.find = lambda ep: find(net.node_of[ep])
        self.nodes_root = {n: find(n) for n in set(net.node_of.values())}
        self.nodes, self.fixed, self.tanks, self.sources, self.flows, self.fixed_ports = {}, {}, [], [], [], []
        self.xvols, self.dpipes, self.pvols = [], [], []     # closed volumes and pipe volumes; pump volumes

        def node(ep):
            n = self.find(ep)
            self.nodes.setdefault(n, len(self.nodes))
            return n

        def T_start(p):
            return float(p["T_start"]) if p.get("T_start") is not None else self.T_amb
        for e, d in sorted(net.elems.items()):
            k, p = d["kind"], d["params"]
            nports = d.get("multi_n", {}).get("port", 0)
            if k == "fl_boundary":
                for j in range(1, nports + 1):
                    self._fix(node(f"{e}.port[{j}]"), ("p", float(p["p"])))
                    self.fixed_ports.append((e, j, net.node_of[f"{e}.port[{j}]"]))
            elif k == "fl_tank":
                med = medium_of(p)
                ti = len(self.tanks)
                ports = [node(f"{e}.port[{j}]") for j in range(1, nports + 1)]
                tk = {"e": e, "A": float(p["crossArea"]), "med": med, "nodes": ports, "loss": [],
                      "h0": max(float(p["level_start"]), EPS), "T_start": T_start(p),
                      "ports": [net.node_of[f"{e}.port[{j}]"] for j in range(1, nports + 1)]}
                self.tanks.append(tk)
                D = p.get("port_diameter")
                for j, n_ in enumerate(ports, 1):
                    if D is None:          # use_portsData false: ports[i].p = vessel_ps_static[i]
                        self._fix(n_, ("tank", ti))
                        self.fixed_ports.append((e, j, net.node_of[f"{e}.port[{j}]"]))
                        continue
                    # use_portsData: a loss between the port and the static pressure (an element of its own,
                    # m = ports[j].m_flow into the tank, from the port's node to a node at the static pressure)
                    st = ("tank_static", e, j)
                    self.nodes.setdefault(st, len(self.nodes))
                    self._fix(st, ("tank", ti))
                    tk["loss"].append((j, len(self.flows)))
                    self.flows.append({"e": e, "k": "tank_port", "p": p, "med": med, "ti": ti, "own": (e, j),
                                       "D": float(D), "a": n_, "b": st, "a0": net.node_of[f"{e}.port[{j}]"],
                                       "b0": st, "j": j})
            elif k == "fl_mass_flow":
                if nports:
                    self.sources.append((node(f"{e}.port[1]"), float(p["m_flow"]), e,
                                         [net.node_of[f"{e}.port[{j}]"] for j in range(1, nports + 1)]))
            elif k == "fl_volume":
                if nports:
                    node(f"{e}.port[1]")
                self.xvols.append({"kind": "vol", "e": e, "V": float(p["V"]), "med": medium_of(p),
                                   "T_start": T_start(p), "node": self.find(f"{e}.port[1]") if nports else None,
                                   "p_start": float(p["p_start"]) if p.get("p_start") is not None else self.p_start,
                                   "ports": [net.node_of[f"{e}.port[{j}]"] for j in range(1, nports + 1)]})
            elif k == "fl_dynamic_pipe":
                self._dpipe(e, d, node, T_start(p))
            elif k in TWO_PORT:
                f = {"e": e, "k": k, "p": p, "med": medium_of(p), "own": e,
                     "a": node(f"{e}.port_a"), "b": node(f"{e}.port_b"),
                     "a0": net.node_of[f"{e}.port_a"], "b0": net.node_of[f"{e}.port_b"]}
                if k == "fl_pump" and float(p.get("V") or 0) > 0:
                    # PartialPump with a volume: port_b.p = medium.p, its mass at port_b's node
                    f["vol"] = len(self.pvols)
                    self.pvols.append({"i": len(self.flows), "V": float(p["V"]), "med": f["med"],
                                       "T_start": T_start(p), "node": f["b"]})
                self.flows.append(f)
            elif k == "fl_pressure":
                node(f"{e}.port")
            elif k == "fl_relative_pressure":
                node(f"{e}.port_a"), node(f"{e}.port_b")
        # a gas volume sets its node's pressure from its mass and energy (states m, U; FL15), unless a boundary
        # already does (a pipe's end volume at a boundary: m follows p and T, as a T-dependent liquid's volume)
        self.gstate = []
        for xi, xv in enumerate(self.xvols):
            xv["mode"] = "follow"
            if not xv["med"].gas or xv["node"] is None:
                continue
            how = self.fixed.get(xv["node"])
            if how is None:
                xv["mode"] = "state"
                self._fix(xv["node"], ("x", xi))
                self.gstate.append(xi)
            elif how[0] != "p":
                raise FluidRefError(f"{net.elems[xv['e']]['comp']}: two gas volumes (or a tank) on one connection point "
                                    f"(not in the reference)")
        for f in self.flows:
            if f["med"].gas and f["k"] in ("fl_pump", "tank_port"):
                raise FluidRefError(f"{net.elems[f['e']]['comp']}: a gas in a pump or tank (not in the reference)")
        touched = {f[x] for f in self.flows for x in ("a", "b")} | {s[0] for s in self.sources}
        self.free = [n for n in self.nodes if n not in self.fixed and n in touched]
        dead = [n for n in self.nodes if n not in self.fixed and n not in touched]
        if dead:
            raise FluidRefError("a connection point with only sensors on it (no pressure)")
        # a closed volume's port flows come from what the other components put into its connection points: one
        # volume port there and no boundary, tank or multi-port source
        other = [n for _, _, n in self.fixed_ports] + [n0 for s in self.sources if len(s[3]) > 1 for n0 in s[3]]
        vports = [n0 for xv in self.xvols if xv["kind"] == "vol" for n0 in xv["ports"]]
        for xv in self.xvols:
            if xv["kind"] == "vol" and any(n0 in other or vports.count(n0) > 1 for n0 in xv["ports"]):
                raise FluidRefError(f"{net.elems[xv['e']]['comp']}: a closed volume's port on a connection point "
                                    f"with a boundary, a tank, a source of several ports or another volume port (not in the "
                                    f"reference)")
        self.var = any(x["med"].var for x in self.flows + self.tanks + self.xvols + self.pvols)
        self._x = None
        # per instant: the port temperatures the relations use, the volumes' mass changes, pumps' medium T
        self._pT = [[self.T_amb, self.T_amb] for _ in self.flows]
        self._Tpump = {i: self.T_amb for i, f in enumerate(self.flows) if f["k"] == "fl_pump"}
        self._mdp = np.zeros(len(self.pvols))
        self._mdx = np.zeros(len(self.xvols))
        self._px = np.array([xv["p_start"] if "p_start" in xv else self.p_amb for xv in self.xvols], float)
        self._thermal_setup(sysp)

    def _dpipe(self, e, d, node, T0):
        """A DynamicPipe (PartialTwoPortFlow, momentum steady): its volumes' hydraulic nodes (port_a's node is
        mediums[1]'s; av_vb: port_b's is mediums[n]'s) and the flow model's segments between them."""
        net, p = self.net, d["params"]
        n, st = int(p["nNodes"]), p.get("_structure") or "av_vb"
        med = medium_of(p)
        L, D, npar = float(p["length"]), float(p["diameter"]), float(p["nParallel"])
        A = math.pi * D * D / 4
        li, hi = L / n, float(p["height_ab"]) / n            # lengths = L/n, dheights = height_ab dxs
        na, nb = node(f"{e}.port_a"), node(f"{e}.port_b")
        a0, b0 = net.node_of[f"{e}.port_a"], net.node_of[f"{e}.port_b"]
        if st == "av_vb":
            vn = [na] + [("dpipe", e, i) for i in range(2, n)] + [nb]
            if n == 2:
                pl, dh = [2 * li], [2 * hi]
            else:
                pl = [1.5 * li] + [li] * (n - 3) + [1.5 * li]
                dh = [1.5 * hi] + [hi] * (n - 3) + [1.5 * hi]
            ends = list(zip(vn[:-1], vn[1:]))
        else:                                                   # av_b
            vn = [na] + [("dpipe", e, i) for i in range(2, n + 1)]
            pl, dh = [li] * n, [hi] * n
            ends = list(zip(vn, vn[1:] + [nb]))
        for v in vn:
            self.nodes.setdefault(v, len(self.nodes))
        pi_ = len(self.dpipes)
        x0 = len(self.xvols)
        segs = []
        for k, (u, v) in enumerate(ends):
            segs.append(len(self.flows))
            self.flows.append({"e": e, "k": "dp_seg", "p": p, "med": med, "a": u, "b": v, "own": e,
                               "a0": a0 if k == 0 else u, "b0": b0 if k == len(ends) - 1 else v,
                               "L": pl[k], "dh": dh[k], "nFM": len(ends), "pipe": pi_, "seg": k,
                               "xa": x0 + k, "xb": x0 + k + 1 if k + 1 < n else None})
        pa0 = float(p["p_a_start"]) if p.get("p_a_start") is not None else self.p_start
        pb0 = float(p["p_b_start"]) if p.get("p_b_start") is not None else pa0
        ps0 = np.linspace(pa0, pb0, n) if n > 1 else [pa0]     # PartialDistributedVolume ps_start
        for i in range(n):
            self.xvols.append({"kind": "pipe", "e": e, "pipe": pi_, "i": i, "V": A * li * npar, "med": med,
                               "T_start": T0, "node": vn[i], "p_start": float(ps0[i])})
        self.dpipes.append({"e": e, "n": n, "st": st, "vn": vn, "na": na, "nb": nb, "a0": a0, "b0": b0,
                            "segs": segs, "x0": x0, "med": med, "A": A, "D": D, "li": li, "hi": hi,
                            "npar": npar, "p": p, "heat": "heat" in (d.get("enabled") or ())})

    def _fix(self, n, how):
        if n in self.fixed and self.fixed[n] != how:
            raise FluidRefError("two fixed pressures at one connection point (boundaries or tanks joined directly)")
        self.fixed[n] = how

    def breaks(self, t0, t1, ends=False):
        return []

    def _m_of(self, x):
        """Mass flows from the unknowns: a pump with a check valve solves for MSL's s (m = nParallel max(s, 0))."""
        m = np.array(x, float)
        for i, f in enumerate(self.flows):
            if f["k"] == "fl_pump" and f["p"].get("checkValve"):
                m[i] = float(f["p"]["nParallel"]) * max(x[i], 0.0)
        return m

    # ---- the storages' state ------------------------------------------------------------------------------------------
    def _set_state(self, mt, Ut, Up, Ux, Mg=()):
        """Temperatures, masses and levels of the storages from the states (tank masses and energies, the volumes'
        energies, gas volumes' masses: their pressure p = m R T / V); without temperatures (thermal off) the
        storages stay at their start temperatures."""
        th = self.thermal
        self._Tt = np.array([T_of_U(tk["med"], Ut[i], m=max(mt[i], EPS)) if th else tk["T_start"]
                             for i, tk in enumerate(self.tanks)])
        self._mt = np.asarray(mt, float)
        self._levels = np.array([self._mt[i] / (tk["med"].d(self._Tt[i]) * tk["A"]) for i, tk in enumerate(self.tanks)])
        self._Tp = np.array([T_of_U(pv["med"], Up[j], V=pv["V"]) if th else pv["T_start"]
                             for j, pv in enumerate(self.pvols)])
        Tx = []
        gi = {xi: k for k, xi in enumerate(self.gstate)}
        for j, xv in enumerate(self.xvols):
            if not th:
                Tx.append(xv["T_start"])
            elif j in gi:                                  # a gas volume with its own mass
                m = max(Mg[gi[j]], EPS)
                T = T_of_U(xv["med"], Ux[j], m=m)
                Tx.append(T)
                self._px[j] = m / xv["V"] * xv["med"].R * T
            else:
                pv = self._p_fixed(xv["node"]) if xv["med"].gas else None
                if xv["med"].gas:
                    self._px[j] = pv
                Tx.append(T_of_U(xv["med"], Ux[j], V=xv["V"], p=pv))
        self._Tx = np.array(Tx)
        for j, pv in enumerate(self.pvols):
            self._Tpump[pv["i"]] = self._Tp[j]
        for i, f in enumerate(self.flows):            # a pipe segment's states are its volumes'
            if f["k"] == "dp_seg":
                self._pT[i][0] = self._Tx[f["xa"]]
                if f["xb"] is not None:
                    self._pT[i][1] = self._Tx[f["xb"]]

    def _props(self, i, pa=None, pb=None):
        """(rho_a, rho_b, mu_a, mu_b) at a flow element's two states this instant (cached for one solve; a gas's
        densities at the port pressures pa, pb)."""
        med = self.flows[i]["med"]
        pc = getattr(self, "_pc", None)
        if pc is not None and not med.gas:
            return pc[i]
        Ta, Tb = self._pT[i]
        if med.gas:
            return med.d(Ta, pa), med.d(Tb, pb), med.mu(Ta), med.mu(Tb)
        return med.d(Ta), med.d(Tb), med.mu(Ta), med.mu(Tb)

    # ---- one instant: hydraulics ------------------------------------------------------------------------------------
    def _p_fixed(self, n, levels=None):
        pf = getattr(self, "_pfix", None)
        if pf and n in pf:
            return pf[n]
        how = self.fixed[n]
        if how[0] == "p":
            return how[1]
        if how[0] == "x":                            # a gas volume's own pressure
            return self._px[how[1]]
        ti = how[1]
        tk = self.tanks[ti]
        return max(0.0, self._levels[ti]) * self.g * tk["med"].d(self._Tt[ti]) + self.p_amb

    def _valve_Av(self, p, med):
        ch, rg = p["characteristic"], float(p.get("rangeability") or 20.0)
        if p.get("Kv") is not None:
            return float(p["Kv"]) * KV2AV
        if p.get("Cv") is not None:
            return float(p["Cv"]) * CV2AV
        if p.get("Av") is not None:
            return float(p["Av"])
        # CvTypes.OpPoint at opening_nominal 1, rho_nominal = density at p_default, T_default
        return float(p["m_flow_nominal"]) / (valve_char(ch, 1.0, rg) * math.sqrt(med.d_nom) *
                                             reg_root(float(p["dp_nominal"]), self.dp_small))

    def _relation(self, i, m, pa, pb):
        """Residual of one component: kg/s where MSL writes m_flow = f(dp), Pa/1e5 where it writes a pressure.
        Densities and viscosities at the component's states: inStream at each port (PartialTwoPortTransport), the
        volumes' for a pipe segment, the pump's medium."""
        f = self.flows[i]
        k, p, med = f["k"], f["p"], f["med"]
        dp = pa - pb
        if k == "tank_port":       # PartialLumpedVessel, use_portsData (VesselPortsData zeta_out 0.5, zeta_in 1.04)
            D = f["D"]
            Ap, Av = math.pi / 4 * D * D, float(p["crossArea"])
            ti = f["ti"]
            level = self._levels[ti]
            pen = reg_step(level - 0.1 * D, 1.0, 1e-3, 0.1 * D)
            rho_in, rho_t = med.d(self._pT[i][0]), med.d(self._Tt[ti])     # portInDensities, medium.d
            k_in = (1.04 - 1 + Ap ** 2 / Av ** 2) / rho_in * pen
            k_out = (0.5 + 1 - Ap ** 2 / Av ** 2) / rho_t / pen
            return (dp - 0.5 / Ap ** 2 * reg_square2(m, self.m_small, k_in, k_out)) / 1e5
        if k in ZERO_DP:
            return dp / 1e5
        if k == "fl_pump":
            rho = med.d(self._Tpump[i])                   # PartialPump: rho = medium.d
            n0 = float(p["N_nominal"])
            n = float(p["N"]) if p.get("N") is not None else n0
            pts = p["curve"]
            V, H = [r[0] for r in pts], [r[1] for r in pts]
            if p.get("checkValve"):          # m here is MSL's s (NoHomotopy): closed for s <= 0
                if m > 0:
                    head = (n / n0) ** 2 * pump_curve(m / rho * n0 / n, V, H)
                else:
                    head = (n / n0) ** 2 * pump_curve(0.0, V, H) - m
            else:
                vs = m / rho / float(p["nParallel"])
                head = (n / n0) ** 2 * pump_curve(vs * n0 / n, V, H)
            return ((pb - pa) - rho * self.g * head) / 1e5
        rho_a, rho_b, mu_a, mu_b = self._props(i, pa, pb)
        if k == "fl_valve_gas":
            return m - self._valve_gas(p, med, pa, pb, rho_a, rho_b)
        if k in ("dp_seg", "fl_pipe"):
            if k == "dp_seg":            # one segment of a dynamic pipe's flow model (dps_fg = p_i - p_(i+1), steady)
                gh, nfm, L = self.g * f["dh"], f["nFM"], f["L"]
            else:
                gh, nfm, L = self.g * float(p["height_ab"]), 1, float(p["length"])
            if p["friction"] == "nominal_laminar":     # upwind density in the static head (useUpstreamScheme)
                return (dp - gh * (rho_a if m > 0 else rho_b) -
                        float(p["dp_nominal"]) / nfm / float(p["m_flow_nominal"]) * m) / 1e5
            return m - float(p["nParallel"]) * pipe_detailed(dp, rho_a, mu_a, L, float(p["diameter"]),
                                                             float(p["roughness"]), self.dp_small / nfm, gh,
                                                             rho_b, mu_b)
        if k == "fl_orifice":
            D, z = float(p["diameter"]), float(p["zeta"])
            kk = 8 * z / (math.pi ** 2 * D ** 4)              # lossConstant_D_zeta
            return m - reg_root2(dp, self.dp_small, rho_a / kk, rho_b / kk)
        if k == "fl_resistance":
            a, b = float(p["a"]), float(p.get("b") or 0.0)
            rho = reg_step(dp, rho_a, rho_b, self._resistance_dp_small(p, med))
            if b > 0:
                v = (math.copysign(1.0, dp) if dp != 0 else 0.0) * (-b / (2 * a) + math.sqrt((b / (2 * a)) ** 2
                                                                                          + abs(dp) / a))
            else:
                dmin = self._resistance_dp_small(p, med)
                v = smooth_power(dp / a, max(EPS, dmin) / a, 0.5)
            return m - rho * v
        if k == "fl_valve":
            ch, rg = p["characteristic"], float(p.get("rangeability") or 20.0)
            rc = valve_char(ch, float(p["opening"]), rg)   # opening_actual = opening (no filter: no leakage limit)
            Av = self._valve_Av(p, med)
            if p.get("checkValve"):
                return m - rc * Av * math.sqrt(rho_a) * reg_root2(dp, self.dp_small, 1.0, 0.0, True, 0.0)
            return m - rc * Av * reg_root2(dp, self.dp_small, rho_a, rho_b)
        if k == "fl_valve_linear":
            return m - float(p["opening"]) * float(p["m_flow_nominal"]) / float(p["dp_nominal"]) * dp
        raise FluidRefError(f"no relation for {k}")

    def _valve_gas(self, p, med, pa, pb, rho_a, rho_b):
        """ValveCompressible (IEC 534): x = dp / max(pa, pb), xs = x within +-Fxt (Fxt_full, xtCharacteristic one),
        Y = 1 - |xs| / (3 Fxt), m = rc Av Y regRoot2(p xs, dp_small, d_a, d_b); a check valve sqrt(d_a) regRoot(p xs)
        for xs >= 0; OpPoint: Av from m_flow_nominal at p_nominal, dp_nominal, rho_nominal (p_default, T_default)."""
        ch, rg = p["characteristic"], float(p.get("rangeability") or 20.0)
        rc = valve_char(ch, float(p["opening"]), rg)
        Fxt = float(p["Fxt_full"])
        if p.get("Kv") is not None:
            Av = float(p["Kv"]) * KV2AV
        elif p.get("Cv") is not None:
            Av = float(p["Cv"]) * CV2AV
        elif p.get("Av") is not None:
            Av = float(p["Av"])
        else:
            pn = float(p["p_nominal"])
            xn = float(p["dp_nominal"]) / pn
            xsn = Fxt if xn > Fxt else xn
            Yn = 1 - abs(xsn) / (3 * Fxt)
            Av = float(p["m_flow_nominal"]) / (valve_char(ch, 1.0, rg) * Yn * math.sqrt(med.d_nom) *
                                               reg_root(pn * xsn, self.dp_small))
        pp = max(pa, pb)
        xs = max(-Fxt, min((pa - pb) / pp, Fxt))
        Y = 1 - abs(xs) / (3 * Fxt)
        if p.get("checkValve"):
            return rc * Av * Y * math.sqrt(rho_a) * (reg_root(pp * xs, self.dp_small) if xs >= 0 else 0.0)
        return rc * Av * Y * reg_root2(pp * xs, self.dp_small, rho_a, rho_b)

    def _resistance_dp_small(self, p, med):
        """GenericResistances.VolumeFlowRate's dp_small: dp_volumeFlowRate_DP at m_flow_small with the density at
        reference_p, reference_T (dp_min 1e-10)."""
        a, b = float(p["a"]), float(p.get("b") or 0.0)
        vs = self.m_small / med.d_ref
        if b > 0:
            return a * vs * vs + b * vs
        return a * smooth_power(vs, (1e-10 / a) ** 0.5, 2)

    def _storage_at(self):
        """{hydraulic node: the mass its volumes take (kg/s)} this instant."""
        out = {}
        for j, pv in enumerate(self.pvols):
            out[pv["node"]] = out.get(pv["node"], 0.0) + self._mdp[j]
        for j, xv in enumerate(self.xvols):
            if xv["node"] is not None:
                out[xv["node"]] = out.get(xv["node"], 0.0) + self._mdx[j]
        return out

    def _solve(self, levels=None):
        from scipy.optimize import root
        nf, fi = len(self.flows), {n: i for i, n in enumerate(self.free)}
        store = self._storage_at()
        self._pc = None
        self._pc = [None if self.flows[i]["med"].gas else self._props(i) for i in range(nf)]   # fixed in a solve
        self._pfix = {}
        self._pfix = {n: self._p_fixed(n) for n in self.fixed}

        def pressures(x):
            return {n: (x[nf + fi[n]] * 1e5 if n in fi else self._p_fixed(n)) for n in self.nodes}

        def res(x):
            P = pressures(x)
            r = np.empty(nf + len(fi))
            for i, f in enumerate(self.flows):
                r[i] = self._relation(i, x[i], P[f["a"]], P[f["b"]])
            mf = self._m_of(x[:nf])
            bal = np.zeros(len(fi))
            for i, f in enumerate(self.flows):
                if f["a"] in fi:
                    bal[fi[f["a"]]] -= mf[i]
                if f["b"] in fi:
                    bal[fi[f["b"]]] += mf[i]
            for n, m, _, _ in self.sources:
                if n in fi:
                    bal[fi[n]] += m
            for n, md in store.items():
                if n in fi:
                    bal[fi[n]] -= md
            r[nf:] = bal
            return r
        if self._x is not None:
            x0 = self._x
        else:
            pf = [self._p_fixed(n) for n in self.fixed] or [self.p_amb]
            x0 = np.concatenate([np.full(nf, 1e-3), np.full(len(fi), float(np.mean(pf)) / 1e5)])
        best = None
        for method, opts in (("hybr", {"xtol": 1e-15, "maxfev": 50000}),
                             ("lm", {"xtol": 1e-15, "ftol": 1e-15, "maxiter": 50000})):
            sol = root(res, x0, method=method, options=opts)
            err = float(np.max(np.abs(res(sol.x)))) if sol.x.size else 0.0
            if best is None or err < best[1]:
                best = (sol.x, err)
            if err < 1e-11:
                break
        self._pc, self._pfix = None, None
        if best[1] > 1e-8:
            raise FluidRefError(f"the hydraulics did not converge (residual {best[1]:.3g})")
        self._x = best[0]
        self._s = best[0][:nf]
        return self._m_of(best[0][:nf]), pressures(best[0])

    def _q_orig(self, m, sources=True):
        """{network node: the flow the components put into it}: flow elements (-m at port_a, +m at port_b, a
        volume at a port taking its mass change) and, with sources, single-port mass-flow sources. A boundary's or
        tank's port takes it (Sum m_flow = 0)."""
        q = {}
        for i, f in enumerate(self.flows):
            q[f["a0"]] = q.get(f["a0"], 0.0) - m[i]
            q[f["b0"]] = q.get(f["b0"], 0.0) + m[i]
        for j, pv in enumerate(self.pvols):                     # port_b.m_flow = -(port_a.m_flow - dm/dt)
            b0 = self.flows[pv["i"]]["b0"]
            q[b0] -= self._mdp[j]
        for dp in self.dpipes:                                  # port_a.m_flow = m_flows[2] + dm1/dt (and port_b)
            q[dp["a0"]] -= self._mdx[dp["x0"]]
            if dp["st"] == "av_vb":
                q[dp["b0"]] -= self._mdx[dp["x0"] + dp["n"] - 1]
        if sources:
            for _, ms, _, orig in self.sources:
                if len(orig) == 1:
                    q[orig[0]] = q.get(orig[0], 0.0) + ms
        return q

    def _fixed_flows(self, m):
        """{(element, j): ports[j].m_flow} of the boundaries and tanks (into the component; a node's flow shared
        equally when several such ports meet there)."""
        q = self._q_orig(m)
        share = {}
        for _, _, n in self.fixed_ports:
            share[n] = share.get(n, 0) + 1
        return {(e, j): q.get(n, 0.0) / share[n] for e, j, n in self.fixed_ports}

    def _tank_inflows(self, m, P=None):
        ff = self._fixed_flows(m)
        return np.array([sum(ff[(tk["e"], j)] for j in range(1, len(tk["ports"]) + 1) if (tk["e"], j) in ff) +
                         sum(m[i] for _, i in tk["loss"]) for tk in self.tanks])

    # Thermal setup, mixing, energy balances, and _thermal_row live in fluidref_thermal._FluidRefThermalMixin.

    def _update_props(self, en) -> float:
        """Take the port temperatures, pumps' medium temperatures and volumes' mass changes an energy pass gives;
        the largest change (K, or kg/s scaled) for the instant's fixed point."""
        en = en[4]
        ins, H = en["instream"], en["hout"]
        dmax = 0.0
        for i, f in enumerate(self.flows):
            med, k = f["med"], f["k"]
            if k == "dp_seg":
                if f["xb"] is None:                      # av_b's last segment: state_b = inStream at port_b
                    T = med.T_h(ins(f["b0"], f["own"]))
                    dmax = max(dmax, abs(T - self._pT[i][1]))
                    self._pT[i][1] = T
                continue
            if k == "tank_port":
                new = [med.T_h(ins(f["a0"], f["own"])), self._pT[i][1]]
            else:
                new = [med.T_h(ins(f["a0"], f["own"])), med.T_h(ins(f["b0"], f["own"]))]
            dmax = max(dmax, abs(new[0] - self._pT[i][0]), abs(new[1] - self._pT[i][1]))
            self._pT[i] = new
            if k == "fl_pump" and "vol" not in f:        # medium.h of a pump without a volume
                T = med.T_h(H[f"{f['e']}.port_b.h_outflow"])
                dmax = max(dmax, abs(T - self._Tpump[i]))
                self._Tpump[i] = T
        M = max(1.0, float(np.max(np.abs(self._s))) if getattr(self, "_s", None) is not None and self._s.size else 1.0)
        for old, new in ((self._mdp, en["mdp"]), (self._mdx, en["mdx"])):
            if old.size:                       # 1e-13 of the flows counts as 1e-11 K
                dmax = max(dmax, float(np.max(np.abs(new - old))) / M * 100.0)
                old[:] = new
        return dmax

    def _instant(self, x, ports=False):
        """Flows, pressures and the energy details at one instant of the states x (the coupled fixed point for
        T-dependent liquids and gases)."""
        nt, nv, nx = self._split
        mt, Ut, Up, Ux, Tc = self._unpack(x)
        self._set_state(mt, Ut, Up, Ux, self._Mg)
        if not self.thermal:
            m, P = self._solve()
            return m, P, None
        for _ in range(100):
            m, P = self._solve()
            en = self._energy(Tc, m, P, ports=ports)
            if not self.var:
                if ports:                                # the port temperatures the outputs use
                    self._update_props(en)
                return m, P, en
            if self._update_props(en) < 1e-11:
                return m, P, en
        raise FluidRefError("the flows and temperatures did not agree at one instant (T-dependent liquid)")

    def _unpack(self, x):
        """(tank masses, tank U, pump-volume U, volume U, capacitor T); the gas volumes' masses (after the volumes'
        U) go to self._Mg."""
        nt, nv, nx = self._split
        o = 2 * nt + nv
        ng = len(self.gstate)
        if not self.thermal:
            self._Mg = np.zeros(0)
            return x[:nt], np.zeros(nt), np.zeros(nv), np.zeros(nx), np.zeros(0)
        self._Mg = x[o + nx:o + nx + ng]
        return x[:nt], x[nt:2 * nt], x[2 * nt:o], x[o:o + nx], x[o + nx + ng:]

    # ---- over time --------------------------------------------------------------------------------------------------
    def simulate(self, t_eval, t0=None) -> dict:
        from scipy.integrate import solve_ivp
        t = np.asarray(t_eval, float)
        self._x = None
        nt, nv, nx, nc = len(self.tanks), len(self.pvols), len(self.xvols), len(self.caps)
        self._split = (nt, nv, nx)
        th = self.thermal
        self._mdp[:], self._mdx[:] = 0.0, 0.0
        m0 = np.array([tk["med"].d(tk["T_start"]) * tk["A"] * tk["h0"] for tk in self.tanks])
        U0 = np.array([m0[i] * tk["med"].u(tk["T_start"]) for i, tk in enumerate(self.tanks)])
        V0 = np.array([pv["V"] * pv["med"].d(pv["T_start"]) * pv["med"].u(pv["T_start"]) for pv in self.pvols])
        def p0(xv):                       # a gas volume: p_start (own mass) or its boundary's p
            if not xv["med"].gas:
                return None
            return xv["p_start"] if xv["mode"] == "state" else self._p_fixed(xv["node"])
        X0 = np.array([xv["V"] * xv["med"].d(xv["T_start"], p0(xv)) * xv["med"].u(xv["T_start"]) for xv in self.xvols])
        G0 = np.array([self.xvols[xi]["V"] * self.xvols[xi]["med"].d(self.xvols[xi]["T_start"],
                                                                      self.xvols[xi]["p_start"]) for xi in self.gstate])
        C0 = np.array([c["T0"] for c in self.caps])
        if self.gstate and not th:
            raise FluidRefError("a gas volume without its temperatures")
        x0 = np.concatenate([m0] + ([U0, V0, X0, G0, C0] if th else []))

        def rhs(_, x):
            m, P, en = self._instant(x)
            dm = self._tank_inflows(m) if nt else np.zeros(0)
            if not th:
                return dm
            dUt, dUp, dUx, dTc, _ = en
            dMg = np.array([self._mdx[xi] for xi in self.gstate])
            return np.concatenate([dm, dUt, dUp, dUx, dMg, dTc])
        ts = float(t[0] if t0 is None else t0)
        X = np.repeat(x0[:, None], t.size, axis=1)
        if x0.size and t[-1] > ts:
            sc = np.concatenate([np.maximum(m0, 1.0) * 1e-12] +
                                ([np.maximum(np.abs(U0), 1.0) * 1e-12, np.maximum(np.abs(V0), 1.0) * 1e-12,
                                  np.maximum(np.abs(X0), 1.0) * 1e-12, np.maximum(G0, 1e-6) * 1e-10,
                                  np.full(nc, 1e-9)] if th else []))
            sol = solve_ivp(rhs, (ts, float(t[-1])), x0, t_eval=t[t >= ts], method="Radau", rtol=1e-10, atol=sc)
            if not sol.success:
                raise FluidRefError(f"the tank levels and temperatures did not integrate: {sol.message}")
            X[:, t >= ts] = sol.y
        if nt and np.any(X[:nt] < 0):
            raise FluidRefError("a tank ran empty (below its ports: MSL's inflow-only mode, not in the reference)")
        self._x = None
        rows = []
        for j in range(t.size):
            m, P, en = self._instant(X[:, j], ports=True)
            rows.append(self._row(X[:, j], m, P, en))
        keys = list(dict.fromkeys(k for r in rows for k in r))
        return {k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys}

    def steady(self, t1=None) -> dict:
        """Without tanks the hydraulics are algebraic: the state at any time. With tanks: RefError (no steady
        state is implied; the caller runs to the end instead)."""
        from .ref import RefError
        if self.tanks or (self.thermal and (self.pvols or self.xvols or self.caps)):
            raise RefError("tank levels or temperatures: no algebraic steady state")
        v = self.simulate(np.array([0.0]))
        return {k: float(x[0]) for k, x in v.items()}

    def _row(self, x, m, P, en) -> dict:
        """{Modelica path: value} at one instant (after _instant)."""
        out, g, net = {}, self.g, self.net
        nt, nv, nx = self._split
        mt, Ut, Up, Ux, Tc = self._unpack(x)
        for i, f in enumerate(self.flows):
            e, k, p, med = f["e"], f["k"], f["p"], f["med"]
            mm, pa, pb = m[i], P[f["a"]], P[f["b"]]
            if k == "tank_port":
                out.update({f"{e}.ports[{f['j']}].m_flow": mm, f"{e}.ports[{f['j']}].p": pa})
                continue
            if k == "dp_seg":
                j = f["seg"] + 1
                out.update({f"{e}.flowModel.m_flows[{j}]": mm, f"{e}.flowModel.dps_fg[{j}]": pa - pb})
                continue
            out.update({f"{e}.port_a.m_flow": mm, f"{e}.port_b.m_flow": -mm, f"{e}.port_a.p": pa,
                        f"{e}.port_b.p": pb})
            rho_a, rho_b, _, _ = self._props(i, pa, pb)
            if k in ("fl_resistance", "fl_orifice", "fl_valve", "fl_valve_gas", "fl_valve_linear", "fl_pipe",
                     "fl_volume_flow_sensor"):
                # PartialTwoPortTransport's V_flow, VolumeFlowRate sensor: m_flow / regStep(m_flow, d_a, d_b)
                out[f"{e}.V_flow"] = mm / reg_step(mm, rho_a, rho_b, self.m_small)
            if k == "fl_mass_flow_sensor":
                out[f"{e}.m_flow"] = mm
            if k == "fl_pump":
                rho = med.d(self._Tpump[i])
                n0 = float(p["N_nominal"])
                n = float(p["N"]) if p.get("N") is not None else n0
                dpp = pb - pa
                npar = float(p["nParallel"])
                W = self._pump_power(i, mm, pa, pb)
                eta = dpp * (mm / rho / npar) / (W / npar) if p.get("power") is not None else float(p["eta"])
                out[f"{e}.m"] = rho * float(p.get("V") or 0.0)
                out[f"{e}.monitoring.state_in.p"] = pa              # PartialPump's monitoring (NPSH, FL16)
                out.update({f"{e}.m_flow": mm, f"{e}.V_flow": mm / rho, f"{e}.dp_pump": dpp,
                            f"{e}.head": dpp / (rho * g), f"{e}.eta": eta,
                            f"{e}.W_total": W, f"{e}.N": n * C.W_RPM})
                if "vol" in f:                  # port_b.m_flow = -(port_a.m_flow - der(m))
                    out[f"{e}.port_b.m_flow"] = -(mm - self._mdp[f["vol"]])
        for dp in self.dpipes:
            e, n, x0 = dp["e"], dp["n"], dp["x0"]
            fl = self._pipe_flow(dp, m, P)
            out.update({f"{e}.port_a.m_flow": fl["mf"][0], f"{e}.port_b.m_flow": -fl["mf"][n],
                        f"{e}.port_a.p": fl["pa"], f"{e}.port_b.p": fl["pb"]})
            for i in range(n + 1):
                out[f"{e}.m_flows[{i + 1}]"] = fl["mf"][i]
            for i in range(n):
                out[f"{e}.mediums[{i + 1}].p"] = fl["pm"][i]
                out[f"{e}.mediums[{i + 1}].d"] = fl["ds"][i]
                out[f"{e}.vs[{i + 1}]"] = fl["vs"][i]
                out[f"{e}.ms[{i + 1}]"] = self.xvols[x0 + i]["V"] * fl["ds"][i]
        vq = self._vol_flows(m)
        for xi, xv in enumerate(self.xvols):
            if xv["kind"] == "vol":
                e = xv["e"]
                d = xv["med"].d(self._Tx[xi], self._px[xi] if xv["med"].gas else None)
                if xv["node"] is not None:
                    out[f"{e}.medium.p"] = P[xv["node"]]
                out[f"{e}.m"] = xv["V"] * d
                out[f"{e}.medium.d"] = d
                for j in range(1, len(xv["ports"]) + 1):
                    out[f"{e}.ports[{j}].m_flow"] = vq[(xi, j)]
                    if xv["node"] is not None:
                        out[f"{e}.ports[{j}].p"] = out[f"{e}.medium.p"]
        for j, tk in enumerate(self.tanks):
            e, A = tk["e"], tk["A"]
            out[f"{e}.level"] = self._levels[j]
            out[f"{e}.V"] = A * self._levels[j]
            out[f"{e}.m"] = self._mt[j]
            out[f"{e}.medium.d"] = tk["med"].d(self._Tt[j])
        # vessels', boundaries' and sources' ports: ports[j].p, ports[j].m_flow (into the component)
        ff = self._fixed_flows(m)
        for e, j, n in self.fixed_ports:
            out[f"{e}.ports[{j}].p"] = P[self.nodes_root[n]]
            out[f"{e}.ports[{j}].m_flow"] = ff[(e, j)]
        for n, ms, e, orig in self.sources:
            q = self._q_orig(m, False)
            for j, n0 in enumerate(orig, 1):
                out[f"{e}.ports[{j}].p"] = P[n]
                out[f"{e}.ports[{j}].m_flow"] = -ms if len(orig) == 1 else q.get(n0, 0.0)
        for e, d in net.elems.items():
            if d["kind"] == "fl_pressure":
                n = self.find(f"{e}.port")
                out[f"{e}.p"] = out[f"{e}.port.p"] = P[n]
                out[f"{e}.port.m_flow"] = 0.0
            if d["kind"] == "fl_relative_pressure":
                na, nb = self.find(f"{e}.port_a"), self.find(f"{e}.port_b")
                out[f"{e}.p_rel"] = P[na] - P[nb]
                out[f"{e}.port_a.m_flow"] = out[f"{e}.port_b.m_flow"] = 0.0
        if self.thermal:
            out.update(self._thermal_row(x, m, P, en))
        return out


