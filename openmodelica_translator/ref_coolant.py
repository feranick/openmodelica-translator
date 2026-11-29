"""ref_coolant.py — coolant loop (Thermal.FluidHeatFlow) hydraulics and stampers for the reference solver.

Extracted from ref_stamp.py; re-exported by ref_stamp.py and ref.py for backward compatibility.
"""
from __future__ import annotations

import math

import numpy as np

from . import catalog as C
from .ref_signals import Const, RefError, _constant_driver, _init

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


def _stamp_fluid(c):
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


def _fluid_nodes(s, net, nodes: dict):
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
