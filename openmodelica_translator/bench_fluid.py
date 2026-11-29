"""bench_fluid.py — Modelica.Fluid (V5) benchmark studies with closed-form and reference checks.

Extracted from bench.py; re-exported by bench.py for backward compatibility.
"""
from __future__ import annotations

import math

import numpy as np

# ---- Modelica.Fluid (V5 FL3, FL4): closed forms; liquids also with the reference (fluidref) ----------------------
LIQ = {"rho": 1000.0, "cp": 4000.0, "eta": 1e-3}       # a custom constant-property liquid: round numbers
G = 9.80665


def _fl_drain():
    """Torricelli through an orifice: A dh/dt = -A_o sqrt(2 g h / zeta) -> sqrt(h) = sqrt(h0) - A_o/(2A) sqrt(2g/zeta) t."""
    A, d, zeta, h0, T = 0.5, 0.03, 1.0, 2.0, 200.0
    Ao = math.pi * d * d / 4
    st = {"components": {"tank": {"kind": "fl_tank", "height": 3, "crossArea": A, "level_start": h0, "medium": LIQ},
                         "o": {"kind": "fl_orifice", "diameter": d, "zeta": zeta}, "out": {"kind": "fl_boundary"}},
          "connect": [["tank.port", "o.port_a"], ["o.port_b", "out.port"]],
          "outputs": {"level": "tank.level", "m": "o.m_flow"},
          "analysis": {"kind": "transient", "stop_time": T, "intervals": 200, "tolerance": 1e-8}}
    h = (math.sqrt(h0) - Ao / (2 * A) * math.sqrt(2 * G / zeta) * T) ** 2
    return st, [("outputs.level.final", h, 1e-4, "Torricelli: sqrt(h) falls linearly"),
                ("outputs.m.initial", LIQ["rho"] * Ao * math.sqrt(2 * G * h0 / zeta), 1e-4, "m = rho A_o sqrt(2 g h0 / zeta)"),
                ("checks.mass.error_rel", 0.0, {"abs": 1e-5}, "mass balance: the tank loses what flows out")]


def _fl_laminar():
    """Hagen-Poiseuille: m = rho pi d^4 dp / (128 mu L) (Re ~ 31: laminar)."""
    d, L, dp = 0.01, 10.0, 10.0
    st = {"components": {"a": {"kind": "fl_boundary", "p": 101325.0 + dp, "medium": LIQ},
                         "pipe": {"kind": "fl_pipe", "length": L, "diameter": d, "roughness": 0.0},
                         "b": {"kind": "fl_boundary", "p": 101325.0}},
          "connect": [["a.port", "pipe.port_a"], ["pipe.port_b", "b.port"]],
          "outputs": {"m": "pipe.m_flow"}, "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10}}
    return st, [("outputs.m.final", LIQ["rho"] * math.pi * d ** 4 * dp / (128 * LIQ["eta"] * L), 1e-4,
                 "Hagen-Poiseuille (MSL's detailed friction is laminar below Re ~ 745)")]


def _fl_pump_system():
    """A pump's quadratic curve H = 20 - 2e5 V^2 on a resistance dp = a V^2: rho g H(V) = a V^2."""
    a = 1e9
    rg = LIQ["rho"] * G
    V = math.sqrt(20 * rg / (a + 2e5 * rg))
    st = {"components": {"src": {"kind": "fl_boundary", "medium": LIQ},
                         "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1500 rpm"},
                         "r": {"kind": "fl_resistance", "a": a, "b": 0.0}, "out": {"kind": "fl_boundary"}},
          "connect": [["src.port", "pump.port_a"], ["pump.port_b", "r.port_a"], ["r.port_b", "out.port"]],
          "outputs": {"V": "pump.V_flow", "head": "pump.head"},
          "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10}}
    return st, [("outputs.V.final", V, 1e-4, "the curve meets the system: rho g (20 - 2e5 V^2) = a V^2"),
                ("outputs.head.final", a * V * V / rg, 1e-4, "head = a V^2 / (rho g)")]


def _fl_valve():
    """ValveIncompressible sized by Kv, fully open: m = 27.7e-6 Kv sqrt(rho dp) (MSL: Av = Kv 27.7e-6)."""
    Kv, dp = 10.0, 1e5
    st = {"components": {"a": {"kind": "fl_boundary", "p": 101325.0 + dp, "medium": LIQ},
                         "v": {"kind": "fl_valve", "Kv": Kv, "dp_nominal": dp, "m_flow_nominal": 3.0, "opening": 1.0},
                         "b": {"kind": "fl_boundary", "p": 101325.0}},
          "connect": [["a.port", "v.port_a"], ["v.port_b", "b.port"]],
          "outputs": {"m": "v.m_flow"}, "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10}}
    return st, [("outputs.m.final", 27.7e-6 * Kv * math.sqrt(LIQ["rho"] * dp), 1e-6, "the Kv mapping (Av = 27.7e-6 Kv)")]


def _fl_heated_pipe():
    """A dynamic pipe of n mixed volumes at a wall of Tw, heat alpha (Tw - T_k) on A/n each, upwind: at steady
    state T_k = (m cp T_(k-1) + alpha A_k Tw) / (m cp + alpha A_k)."""
    m, Tin, Tw, d, L, n, alpha = 0.2, 300.0, 350.0, 0.05, 10.0, 5, 500.0
    Ak = math.pi * d * L / n
    T = Tin
    for _ in range(n):
        T = (m * LIQ["cp"] * T + alpha * Ak * Tw) / (m * LIQ["cp"] + alpha * Ak)
    st = {"components": {"src": {"kind": "fl_mass_flow", "m_flow": m, "T": Tin, "medium": LIQ},
                         "pipe": {"kind": "fl_dynamic_pipe", "length": L, "diameter": d, "nNodes": n,
                                  "heat_transfer": "constant", "alpha": alpha},
                         "wall": {"kind": "fixed_temperature", "T": Tw},
                         "Ts": {"kind": "fl_temperature"}, "out": {"kind": "fl_boundary", "T": Tin}},
          "connect": [["src.port", "pipe.port_a"], ["pipe.port_b", "Ts.port_a"], ["Ts.port_b", "out.port"],
                      ["pipe.heat", "wall.port"]],
          "outputs": {"T": "Ts.T", "Q": "pipe.heat.Q_flow"},
          "analysis": {"kind": "transient", "stop_time": 1200, "intervals": 120}}
    return st, [("outputs.T.final", T, {"abs": 2e-3}, f"{n} mixed volumes in series, constant alpha"),
                ("outputs.Q.final", m * LIQ["cp"] * (T - Tin), 1e-3, "the wall's heat = m cp (T_out - T_in)"),
                ("checks.mass.ok", 1, {"abs": 0.5}, "mass balance"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance (the wall's heat)"),
                ("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers dynamic pipes (FL11)"),
                ("checks.reference.ok", 1, {"abs": 0.5}, "OpenModelica = the reference")]


def _fl_air_fill():
    """An adiabatic volume filled with air at its own temperature: m cv T = m0 cv T0 + mdot cp Tin t, so
    T = T0 (m0 + gamma mdot t) / (m0 + mdot t) (gamma of DryAirNasa near 300-360 K: 1.400, within 0.1 %)."""
    V, p0, T0, mdot, t1 = 0.1, 1e5, 300.0, 0.01, 10.0
    R, gamma = 287.0512, 1.3998
    m0 = p0 * V / (R * T0)
    T = T0 * (m0 + gamma * mdot * t1) / (m0 + mdot * t1)
    st = {"components": {"src": {"kind": "fl_mass_flow", "m_flow": mdot, "T": T0, "medium": "air"},
                         "vol": {"kind": "fl_volume", "V": V, "p_start": p0, "T_start": T0}},
          "connect": [["src.port", "vol.port"]],
          "outputs": {"T": "vol.T", "p": "vol.p", "m": "vol.m"},
          "analysis": {"kind": "transient", "stop_time": t1, "intervals": 100}}
    return st, [("outputs.T.final", T, {"abs": 0.3}, "adiabatic filling (cp, cv of DryAirNasa vary 0.1 % here)"),
                ("outputs.m.final", m0 + mdot * t1, 1e-5, "m = m0 + mdot t (carbonio: 7e-7)"),
                ("checks.mass.error_rel", 0.0, {"abs": 1e-5}, "mass balance")]


def _fl_turbulent():
    """Colebrook-White is explicit in dp: lambda2 = 2 dp D^3 rho / (L mu^2), Re = -2 sqrt(lambda2)
    log10(2.51/sqrt(lambda2) + 0.27 roughness/D), m = pi D mu Re / 4 (MSL's detailed friction above Re 4000)."""
    d, L, rough, dp = 0.02, 10.0, 2.5e-5, 1e4
    lam2 = 2 * dp * d ** 3 * LIQ["rho"] / (L * LIQ["eta"] ** 2)
    Re = -2 * math.sqrt(lam2) * math.log10(2.51 / math.sqrt(lam2) + 0.27 * rough / d)
    st = {"components": {"a": {"kind": "fl_boundary", "p": 101325.0 + dp, "medium": LIQ},
                         "pipe": {"kind": "fl_pipe", "length": L, "diameter": d, "roughness": rough},
                         "b": {"kind": "fl_boundary", "p": 101325.0}},
          "connect": [["a.port", "pipe.port_a"], ["pipe.port_b", "b.port"]],
          "outputs": {"m": "pipe.m_flow"}, "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10}}
    return st, [("outputs.m.final", math.pi * d * LIQ["eta"] * Re / 4, 1e-6, f"Colebrook-White at Re {Re:.0f}")]


def _fl_two_tanks():
    """Two open tanks joined by a pipe with dp = k m (nominal_laminar): h1 - h2 decays with
    tau = k / (g (1/A1 + 1/A2))."""
    A1, A2, h1, h2, k, T = 1.0, 0.5, 2.0, 0.5, 2e4, 3000.0
    tau = k / (G * (1 / A1 + 1 / A2))
    d0 = h1 - h2
    hm = (A1 * h1 + A2 * h2) / (A1 + A2)
    dT = d0 * math.exp(-T / tau)
    st = {"components": {"t1": {"kind": "fl_tank", "height": 3, "crossArea": A1, "level_start": h1, "medium": LIQ},
                         "pipe": {"kind": "fl_pipe", "length": 5, "diameter": 0.05, "friction": "nominal_laminar",
                                  "dp_nominal": k, "m_flow_nominal": 1.0},
                         "t2": {"kind": "fl_tank", "height": 3, "crossArea": A2, "level_start": h2}},
          "connect": [["t1.port", "pipe.port_a"], ["pipe.port_b", "t2.port"]],
          "outputs": {"h1": "t1.level", "h2": "t2.level", "m": "pipe.m_flow"},
          "analysis": {"kind": "transient", "stop_time": T, "intervals": 300, "tolerance": 1e-8}}
    return st, [("outputs.h1.final", hm + A2 / (A1 + A2) * dT, 1e-5, f"levels equalise, tau = {tau:.0f} s"),
                ("outputs.h2.final", hm - A1 / (A1 + A2) * dT, 1e-5, "the volume is conserved"),
                ("checks.mass.error_rel", 0.0, {"abs": 1e-5}, "mass balance")]


def _fl_network():
    """A pump network without a closed form, judged against the reference (FL4): a pump lifts water through
    a pipe in the transition region in parallel with an orifice and an equal-percentage valve, then a generic
    resistance into an open tank that fills."""
    st = {"components": {"src": {"kind": "fl_boundary", "p": 1.2e5},
                         "pump": {"kind": "fl_pump", "curve": [[0, 12], [0.002, 10], [0.004, 5]],
                                  "N_nominal": "1450 rpm", "N": "1400 rpm"},
                         "pipe": {"kind": "fl_pipe", "length": 20, "diameter": 0.003, "height_ab": 1.0},
                         "o": {"kind": "fl_orifice", "diameter": 0.012, "zeta": 2.0},
                         "v": {"kind": "fl_valve", "Kv": 3.0, "dp_nominal": 1e5, "m_flow_nominal": 1.0,
                               "characteristic": "equal_percentage", "opening": 0.6},
                         "r": {"kind": "fl_resistance", "a": 2e9, "b": 1e6},
                         "ms": {"kind": "fl_mass_flow_sensor"}, "dp": {"kind": "fl_relative_pressure"},
                         "tank": {"kind": "fl_tank", "height": 10, "crossArea": 0.05, "level_start": 0.2}},
          "connect": [["src.port", "pump.port_a"], ["pump.port_b", "pipe.port_a"], ["pump.port_b", "o.port_a"],
                      ["o.port_b", "v.port_a"], ["pipe.port_b", "r.port_a"], ["v.port_b", "r.port_a"],
                      ["r.port_b", "ms.port_a"], ["ms.port_b", "tank.port"], ["dp.port_a", "pump.port_b"],
                      ["dp.port_b", "r.port_a"]],
          "outputs": {"m": "ms.m_flow", "m_pipe": "pipe.m_flow", "m_valve": "v.m_flow", "level": "tank.level",
                      "head": "pump.head", "W": "pump.W", "dp": "dp.p_rel"},
          "analysis": {"kind": "transient", "stop_time": 60, "intervals": 120}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the Fluid reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference")]


def _cfdt_pump_result(V, rpm, name, rho=1000.0):
    """A cfd-translator pump result shaped like run_studies' (results.flow, pump, rotating), from the pump
    H = 20 - 2e5 V^2 m, P = 500 + 1e5 V W at 1450 rpm (affinity laws at other speeds)."""
    s = 1450.0 / rpm
    H, P = (20 - 2e5 * (V * s) ** 2) / s ** 2, (500 + 1e5 * V * s) / s ** 3
    return {"name": name, "ok": True, "reliable": True,
            "results": {"flow": {"inlet": {"Q": V, "mdot": rho * V}, "outlet": {"Q": -V, "mdot": -rho * V}},
                        "pump": {"head_m": H, "flow_m3h": V * 3600, "power_W": P, "efficiency": rho * G * V * H / P},
                        "rotating": {"impeller": {"rpm": rpm}}, "total_pressure_drop": -rho * G * H}}


def _fl_cfdt_pump():
    """The cfdt chain (FL5): four cfd-translator pump results (one at 1200 rpm, moved to 1450 by the affinity laws)
    give the head and power curves; the pump at 1300 rpm on dp = a V^2: rho g r^2 (20 - 2e5 (V/r)^2) = a V^2,
    W = r^3 (500 + 1e5 V / r), eta = rho g V H / W (r = 1300/1450)."""
    pts = [_cfdt_pump_result(0.002, 1450, "q2"), _cfdt_pump_result(0.005, 1450, "q5"),
           _cfdt_pump_result(0.006, 1200, "q6_1200"), _cfdt_pump_result(0.008, 1450, "q8")]
    a, r = 3.0e9, 1300.0 / 1450.0
    rg = LIQ["rho"] * G
    V = math.sqrt(20 * r * r * rg / (a + 2e5 * rg))
    H = a * V * V / rg
    W = r ** 3 * (500 + 1e5 * V / r)
    st = {"components": {"src": {"kind": "fl_boundary", "medium": LIQ},
                         "pump": {"kind": "fl_pump", "cfdt": pts, "N": "1300 rpm"},
                         "r": {"kind": "fl_resistance", "a": a}, "out": {"kind": "fl_boundary"}},
          "connect": [["src.port", "pump.port_a"], ["pump.port_b", "r.port_a"], ["r.port_b", "out.port"]],
          "outputs": {"V": "pump.V_flow", "head": "pump.head", "W": "pump.W", "eta": "pump.eta"},
          "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10}}
    return st, [("outputs.V.final", V, 1e-6, "the curve from cfdt meets the system at 1300 rpm"),
                ("outputs.head.final", H, 1e-6, "head = a V^2 / (rho g)"),
                ("outputs.W.final", W, 1e-6, "the power curve from cfdt (MSL quadraticPower), N^3"),
                ("outputs.eta.final", rg * V * H / W, 1e-6, "eta = rho g V H / W")]


# total pressure drops of a 20 mm x 200 mm pipe, rho 1000, mu 0.01, uniform inflow (developing laminar flow):
# cfd-translator 2026.11.18.9 on carbonio, run_fl5_pipe_chain1 (OpenFOAM 14, 13520 cells, all reliable)
CFDT_PIPE = {"pipe_u05": (1.56827e-05, 8.37266), "pipe_u10": (3.13655e-05, 17.3712), "pipe_u15": (4.70482e-05, 26.9747),
             "pipe_u20": (6.2731e-05, 37.1391)}


def _fl_cfdt_resistance():
    """The cfdt chain (FL5): fl_resistance fitted to three cfd-translator pipe results (0.05, 0.1, 0.2 m/s) predicts
    the fourth (0.15 m/s): the flow at its total pressure drop. Exact against the fitted law
    V = (-b + sqrt(b^2 + 4 a dp)) / 2a, and within the fit's error against cfd-translator's own flow."""
    from scipy.optimize import nnls

    def res(name):
        Q, dp = CFDT_PIPE[name]
        return {"name": name, "ok": True, "reliable": True,
                "results": {"total_pressure_drop": dp, "flow": {"inlet": {"Q": Q, "mdot": 1000 * Q},
                                                                "outlet": {"Q": -Q, "mdot": -1000 * Q}}}}
    fit = ["pipe_u05", "pipe_u10", "pipe_u20"]
    Vs = np.array([CFDT_PIPE[n][0] for n in fit])
    dps = np.array([CFDT_PIPE[n][1] for n in fit])
    A = np.column_stack([Vs * Vs, Vs])
    sc = A.max(axis=0)
    x, _ = nnls(A / sc, dps)
    a, b = (float(v) for v in x / sc)
    Q15, dp15 = CFDT_PIPE["pipe_u15"]
    V = (-b + math.sqrt(b * b + 4 * a * dp15)) / (2 * a)
    liq = {"rho": 1000.0, "cp": 4000.0, "eta": 0.01}
    st = {"components": {"a": {"kind": "fl_boundary", "p": 101325.0 + dp15, "medium": liq},
                         "r": {"kind": "fl_resistance", "cfdt": {"results": [res(n) for n in fit], "mu": 0.01}},
                         "b": {"kind": "fl_boundary"}},
          "connect": [["a.port", "r.port_a"], ["r.port_b", "b.port"]], "outputs": {"V": "r.V_flow"},
          "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10}}
    return st, [("outputs.V.final", V, 1e-6, "the fitted law dp = a V^2 + b V at the held-out point"),
                ("outputs.V.final", Q15, 5e-3, "cfd-translator's own flow at 0.15 m/s (carbonio: 7.9e-4)")]


def _fl_valve_circuit(**valve):
    return {"components": {"a": {"kind": "fl_boundary", "p": 101325.0 + 1e5, "medium": LIQ},
                           "v": {"kind": "fl_valve", "dp_nominal": 1e5, "m_flow_nominal": 3.0, **valve},
                           "b": {"kind": "fl_boundary", "p": 101325.0}},
            "connect": [["a.port", "v.port_a"], ["v.port_b", "b.port"]], "outputs": {"m": "v.m_flow"},
            "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10}}


def _fl_sweep_opening():
    """A sweep over a lifted value (the valve's constant opening, FL6): one build; linear valve,
    m = opening 27.7e-6 Kv sqrt(rho dp)."""
    st = _fl_valve_circuit(Kv=10.0, opening=1.0)
    st["sweep"] = {"params": {"v.opening": [0.25, 0.5, 1.0]}, "report": ["outputs.m.final"]}
    m1 = 27.7e-6 * 10 * math.sqrt(LIQ["rho"] * 1e5)
    checks = [(f"sweep.table.{i}.values.outputs.m.final", y * m1, 1e-6, f"m = {y:g} x Av sqrt(rho dp)")
              for i, y in enumerate((0.25, 0.5, 1.0))]
    checks.append(("sweep.builds", 0.5, {"abs": 0.5}, "every point runs on one build (0 with the reference solver)"))
    checks.append(("sweep.checks.mass.failed", 0, {"abs": 0.5}, "every point's mass balance (FL13)"))
    checks.append(("sweep.checks.fluid_energy.failed", 0, {"abs": 0.5}, "every point's energy balance (FL13)"))
    return st, checks


def _fl_fit_kv():
    """A fit of a Modelica.Fluid value (FL6): Kv from a measured steady flow, Kv = m / (27.7e-6 sqrt(rho dp))."""
    st = _fl_valve_circuit(Kv=5.0)
    m = 27.7e-6 * 12.0 * math.sqrt(LIQ["rho"] * 1e5)
    st["fit"] = {"params": {"v.Kv": {"initial": 5, "min": 1, "max": 50}}, "steady": [{"values": {"m": m}}]}
    return st, [("fit.params.v.Kv.value", 12.0, 1e-6, "Kv = m / (27.7e-6 sqrt(rho dp))")]


def _fl_check_valve():
    """Check valves (FL7): a valve with checkValve forward (m = 27.7e-6 Kv sqrt(rho dp)) and backward (m = 0: MSL's
    regRoot2 with k2 = 0); a pump with checkValve against a head above and below its shutoff head (20 m):
    closed, m = 0 and head = the outlet's; open, H(V) = 20 - 2e5 V^2 = the outlet's head."""
    rg = LIQ["rho"] * G
    st = {"components": {"a": {"kind": "fl_boundary", "p": 2e5, "medium": LIQ},
                         "v": {"kind": "fl_valve", "Kv": 10.0, "dp_nominal": 1e5, "m_flow_nominal": 3.0,
                               "checkValve": True},
                         "b": {"kind": "fl_boundary", "p": 1e5},
                         "src": {"kind": "fl_boundary", "p": 1e5, "medium": LIQ},
                         "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]],
                                  "N_nominal": "1450 rpm", "checkValve": True, "V": 0.001},
                         "out": {"kind": "fl_boundary", "p": 1e5 + 25 * rg}},
          "connect": [["a.port", "v.port_a"], ["v.port_b", "b.port"], ["src.port", "pump.port_a"],
                      ["pump.port_b", "out.port"]],
          "outputs": {"m_valve": "v.m_flow", "m_pump": "pump.m_flow", "head": "pump.head"},
          "analysis": {"kind": "transient", "stop_time": 1, "intervals": 10},
          "sweep": {"params": {"b.p": [1e5, 3e5], "out.p": [1e5 + 25 * rg, 1e5 + 10 * rg]}, "mode": "zip",
                    "report": ["outputs.m_valve.final", "outputs.m_pump.final", "outputs.head.final"]}}
    Vo = math.sqrt((20 - 10) / 2e5)
    return st, [("sweep.table.0.values.outputs.m_valve.final", 27.7e-6 * 10 * math.sqrt(LIQ["rho"] * 1e5), 1e-6,
                 "check valve forward: as without it"),
                ("sweep.table.1.values.outputs.m_valve.final", 0.0, {"abs": 1e-9}, "check valve backward: closed"),
                ("sweep.table.0.values.outputs.m_pump.final", 0.0, {"abs": 1e-9},
                 "pump check valve: 25 m above a 20 m shutoff head, closed"),
                ("sweep.table.0.values.outputs.head.final", 25.0, 1e-6, "its head is the outlet's"),
                ("sweep.table.1.values.outputs.m_pump.final", LIQ["rho"] * Vo, 1e-6, "open: 20 - 2e5 V^2 = 10 m")]


def _fl_tank_port_drain():
    """A tank draining through a port with losses (FL7: use_portsData, zeta_out 0.5): rho g h = (1.5 - r^2)
    m^2 / (2 rho A_p^2), r = A_p/A, so sqrt(h) falls linearly at A_p/(2A) sqrt(2 g / (1.5 - r^2))."""
    A, d, h0, T = 0.5, 0.03, 2.0, 200.0
    Ap = math.pi * d * d / 4
    c = Ap / (2 * A) * math.sqrt(2 * G / (1.5 - (Ap / A) ** 2))
    st = {"components": {"tank": {"kind": "fl_tank", "height": 3, "crossArea": A, "level_start": h0, "medium": LIQ,
                                  "port_diameter": d},
                         "out": {"kind": "fl_boundary"}},
          "connect": [["tank.port", "out.port"]],
          "outputs": {"level": "tank.level", "m": "out.port.m_flow"},
          "analysis": {"kind": "transient", "stop_time": T, "intervals": 200, "tolerance": 1e-8}}
    h = (math.sqrt(h0) - c * T) ** 2
    return st, [("outputs.level.final", h, 1e-6, "sqrt(h) falls linearly with the port loss (zeta_out 0.5)"),
                ("outputs.m.initial", LIQ["rho"] * Ap * math.sqrt(2 * G * h0 / (1.5 - (Ap / A) ** 2)), 1e-6,
                 "m = rho A_p sqrt(2 g h0 / (1.5 - r^2))"),
                ("checks.mass.error_rel", 0.0, {"abs": 1e-5}, "mass balance")]


def _fl_loop_reference():
    """A closed loop judged against the reference (FL7): an open tank with port losses (port_diameter, 3 ports)
    feeds two pumps in parallel (the second at a lower speed), a pipe and a valve back into the tank. (Pumps with
    check valves need a volume, which a closed liquid loop cannot have in OpenModelica 1.27.2: fl_check_valve
    runs them in open circuits.)"""
    pump = {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1500 rpm"}
    st = {"components": {"tank": {"kind": "fl_tank", "height": 5, "crossArea": 2, "level_start": 1,
                                  "port_diameter": 0.05},
                         "pump": pump, "pump2": dict(pump, N="1300 rpm"),
                         "pipe": {"kind": "fl_pipe", "length": 20, "diameter": 0.05},
                         "v": {"kind": "fl_valve", "Kv": 20, "dp_nominal": 1e5, "m_flow_nominal": 5, "opening": 0.8}},
          "connect": [["tank.port", "pump.port_a"], ["tank.port", "pump2.port_a"], ["pump.port_b", "pipe.port_a"],
                      ["pump2.port_b", "pipe.port_a"], ["pipe.port_b", "v.port_a"], ["v.port_b", "tank.port"]],
          "outputs": {"m": "pump.m_flow", "m2": "pump2.m_flow", "head": "pump.head", "dp": "pipe.dp",
                      "p_in": "tank.port[1].p", "level": "tank.level"},
          "analysis": {"kind": "transient", "stop_time": 10, "intervals": 20}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the Fluid reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.mass.error_rel", 0.0, {"abs": 1e-5}, "mass balance")]


def _fl_heated_tank():
    """The Fluid energy balance (FL8): a closed tank of a constant-property liquid (u = cv (T - T0), cv = cp)
    heated at Q: T = T_start + Q t / (rho A h cp); the balance (heat in = internal energy) to rounding."""
    A, h0, Q, T0, T = 0.5, 1.0, 5000.0, 290.0, 600.0
    st = {"components": {"tank": {"kind": "fl_tank", "height": 3, "crossArea": A, "level_start": h0, "T_start": T0,
                                  "medium": LIQ},
                         "src": {"kind": "fl_mass_flow", "m_flow": 0.0},
                         "heater": {"kind": "fixed_heat_flow", "Q_flow": Q}},
          "connect": [["src.port", "tank.port"], ["heater.port", "tank.heatPort"]],
          "outputs": {"T": "tank.T"}, "analysis": {"kind": "transient", "stop_time": T, "intervals": 60}}
    return st, [("outputs.T.final", T0 + Q * T / (LIQ["rho"] * A * h0 * LIQ["cp"]), 1e-6, "T rises at Q / (m cp)"),
                ("checks.fluid_energy.error_rel", 0.0, {"abs": 1e-6}, "the heat in = the internal energy's rise")]


def _fl_pump_heating():
    """Temperatures in the reference (FL9): a pump with a volume (V 0.05 m3, starting at 290 K) lifts water 10 m
    between two boundaries; its power W = rho g H V / eta warms the flow: m_v cv dT/dt = m cp (T_in - T) + W
    (cv = cp), T = T_in + W / (m cp) + (T_start - T_in - W / (m cp)) exp(-m t / m_v); a sensor after it reads T."""
    rho, cp, g = LIQ["rho"], LIQ["cp"], G
    H, eta, Vp, Tin, T0, T = 10.0, 0.8, 0.05, 300.0, 290.0, 20.0
    V = math.sqrt((20 - H) / 2e5)
    m = rho * V
    W = rho * g * H * V / eta
    Tinf = Tin + W / (m * cp)
    Tend = Tinf + (T0 - Tinf) * math.exp(-m * T / (rho * Vp))
    st = {"components": {"src": {"kind": "fl_boundary", "p": 101325.0, "T": Tin, "medium": LIQ},
                         "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1450 rpm",
                                  "V": Vp, "T_start": T0, "eta": eta},
                         "Ts": {"kind": "fl_temperature"}, "out": {"kind": "fl_boundary", "p": 101325.0 + rho * g * H}},
          "connect": [["src.port", "pump.port_a"], ["pump.port_b", "Ts.port_a"], ["Ts.port_b", "out.port"]],
          "outputs": {"T": "Ts.T", "m": "pump.m_flow"},
          "analysis": {"kind": "transient", "stop_time": T, "intervals": 100, "tolerance": 1e-8}}
    return st, [("outputs.m.final", m, 1e-6, "the curve at 10 m: 20 - 2e5 V^2 = 10"),
                ("outputs.T.final", Tend, {"abs": 1e-5}, "the pump volume's temperature: W heats the flow")]


def _fl_thermal_reference():
    """Temperatures judged against the reference (FL9): water at 300 K pumped (W heats it) into a tank (290 K)
    heated by 20 kW and tied by a conductor to a capacitor (350 K) with its own heater (5 kW, alpha 0.002); the
    tank drains through an orifice; temperature sensors before and after the tank."""
    st = {"components": {
        "src": {"kind": "fl_boundary", "p": 101325, "T": 300.0, "medium": LIQ},
        "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1450 rpm"},
        "Ts1": {"kind": "fl_temperature"}, "pipe": {"kind": "fl_pipe", "length": 10.0, "diameter": 0.05},
        "tank": {"kind": "fl_tank", "height": 5, "crossArea": 0.5, "level_start": 1, "T_start": 290.0},
        "heater": {"kind": "fixed_heat_flow", "Q_flow": 20000.0}, "g": {"kind": "thermal_conductor", "G": 50.0},
        "cap": {"kind": "heat_capacitor", "C": 1e5, "T0": 350.0},
        "hc": {"kind": "fixed_heat_flow", "Q_flow": 5000.0, "alpha": 0.002, "T_ref": 300.0},
        "tsc": {"kind": "temperature_sensor"}, "o": {"kind": "fl_orifice", "diameter": 0.03, "zeta": 1.0},
        "Ts2": {"kind": "fl_temperature"}, "out": {"kind": "fl_boundary", "T": 280.0}},
        "connect": [["src.port", "pump.port_a"], ["pump.port_b", "Ts1.port_a"], ["Ts1.port_b", "pipe.port_a"],
                    ["pipe.port_b", "tank.port"], ["tank.port", "o.port_a"], ["o.port_b", "Ts2.port_a"],
                    ["Ts2.port_b", "out.port"], ["tank.heatPort", "heater.port"], ["tank.heatPort", "g.port_a"],
                    ["g.port_b", "cap.port"], ["hc.port", "cap.port"], ["tsc.port", "cap.port"]],
        "outputs": {"T_tank": "tank.T", "T1": "Ts1.T", "T2": "Ts2.T", "Tcap": "cap.T", "Qg": "g.Q_flow", "Tsc": "tsc.T",
                    "level": "tank.level", "Qport": "tank.heatPort.Q_flow"},
        "analysis": {"kind": "transient", "stop_time": 600, "intervals": 120}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the Fluid reference covers it, temperatures too"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_pump_into_tank():
    """A pump with a volume and a check valve straight into a tank (FL10: OpenModelica 1.27.2 failed to initialise
    this while the pump volume preferred p as a state), judged against the reference: the tank fills, the pump's
    work warms the water. Tolerance 1e-8: at 1e-6 OpenModelica's tank T was 1.4e-4 off (carbonio, .20); at 1e-8
    2.4e-6."""
    st = {"components": {"src": {"kind": "fl_boundary", "p": 101325.0, "T": 300.0, "medium": LIQ},
                         "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1450 rpm",
                                  "V": 0.002, "checkValve": True, "T_start": 300.0},
                         "tank": {"kind": "fl_tank", "height": 12, "crossArea": 0.5, "level_start": 1, "T_start": 290.0}},
          "connect": [["src.port", "pump.port_a"], ["pump.port_b", "tank.port"]],
          "outputs": {"m": "pump.m_flow", "level": "tank.level", "T": "tank.T"},
          "analysis": {"kind": "transient", "stop_time": 300, "intervals": 60, "tolerance": 1e-8}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_heated_loop():
    """A heated closed loop of water (FL10: volumes on closed constant-density loops were refused before): a tank,
    a pump with a volume and a check valve, a heated dynamic pipe (wall 350 K, alpha 500) after a valve; the
    balances and the reference judge it (FL11: the reference has dynamic pipes; OpenModelica at tolerance 1e-8 was
    1.3e-9 off it on carbonio, run_fl11_probe1)."""
    st = {"components": {"tank": {"kind": "fl_tank", "height": 5, "crossArea": 1.0, "level_start": 1,
                                  "T_start": 293.15, "medium": LIQ},
                         "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1450 rpm",
                                  "V": 0.001, "checkValve": True},
                         "v": {"kind": "fl_valve", "Kv": 20, "dp_nominal": 1e5, "m_flow_nominal": 5, "opening": 0.8},
                         "pipe": {"kind": "fl_dynamic_pipe", "length": 10.0, "diameter": 0.05, "nNodes": 3,
                                  "heat_transfer": "constant", "alpha": 500.0},
                         "wall": {"kind": "fixed_temperature", "T": 350.0}},
          "connect": [["tank.port", "pump.port_a"], ["pump.port_b", "v.port_a"], ["v.port_b", "pipe.port_a"],
                      ["pipe.port_b", "tank.port"], ["pipe.heat", "wall.port"]],
          "outputs": {"m": "pump.m_flow", "T": "tank.T", "Q": "pipe.heat.Q_flow"},
          "analysis": {"kind": "transient", "stop_time": 600, "intervals": 120, "tolerance": 1e-8}}
    return st, [("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy: the wall's heat and the pump's work stored"),
                ("checks.mass.ok", 1, {"abs": 0.5}, "mass balance"),
                ("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers it (FL11)"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference")]


def _fl_pipe_loop_reference():
    """FL11: a closed loop with a rising dynamic pipe right after the pump (modelStructure av_b), local heat
    transfer (Gnielinski / Hausen in MSL's LocalPipeFlowHeatTransfer) from a 340 K wall, a valve back to the tank;
    judged against the reference (carbonio run_fl11_probe1: tank T 1.9e-9, Q 2.4e-8 off at tolerance 1e-8)."""
    st = {"components": {"tank": {"kind": "fl_tank", "height": 5, "crossArea": 1.0, "level_start": 1,
                                  "T_start": 293.15, "medium": LIQ},
                         "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1450 rpm"},
                         "pipe": {"kind": "fl_dynamic_pipe", "length": 10.0, "diameter": 0.04, "nNodes": 3,
                                  "height_ab": 1.0, "heat_transfer": "local"},
                         "v": {"kind": "fl_valve", "Kv": 20, "opening": 0.6, "dp_nominal": 1e5, "m_flow_nominal": 5},
                         "wall": {"kind": "fixed_temperature", "T": 340.0}},
          "connect": [["tank.port", "pump.port_a"], ["pump.port_b", "pipe.port_a"], ["pipe.port_b", "v.port_a"],
                      ["v.port_b", "tank.port"], ["pipe.heat", "wall.port"]],
          "outputs": {"m": "pump.m_flow", "T": "tank.T", "Q": "pipe.heat.Q_flow", "pb": "pipe.p_b"},
          "analysis": {"kind": "transient", "stop_time": 300, "intervals": 30, "tolerance": 1e-8}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_volume_reference():
    """FL11: a closed volume with two ports (a source in, a laminar dynamic pipe out) and a heat port through a
    conductor to 350 K; temperatures before and after the pipe judged against the reference (carbonio
    run_fl11_probe2: 1.8e-9)."""
    st = {"components": {"src": {"kind": "fl_mass_flow", "m_flow": 0.05, "T": 300.0, "medium": LIQ},
                         "vol": {"kind": "fl_volume", "V": 0.01, "T_start": 330.0},
                         "Ts": {"kind": "fl_temperature"},
                         "pipe": {"kind": "fl_dynamic_pipe", "length": 5.0, "diameter": 0.02, "nNodes": 2,
                                  "friction": "nominal_laminar", "dp_nominal": 2e4, "m_flow_nominal": 0.1,
                                  "T_start": 305.0},
                         "Ts2": {"kind": "fl_temperature"}, "out": {"kind": "fl_boundary", "T": 280.0},
                         "g": {"kind": "thermal_conductor", "G": 50.0}, "amb": {"kind": "fixed_temperature", "T": 350.0}},
          "connect": [["src.port", "vol.port"], ["vol.port", "Ts.port_a"], ["Ts.port_b", "pipe.port_a"],
                      ["pipe.port_b", "Ts2.port_a"], ["Ts2.port_b", "out.port"], ["vol.heatPort", "g.port_a"],
                      ["g.port_b", "amb.port"]],
          "outputs": {"Tv": "vol.T", "Ts": "Ts.T", "T2": "Ts2.T", "Q": "g.Q_flow", "p": "vol.p"},
          "analysis": {"kind": "transient", "stop_time": 50, "intervals": 5, "tolerance": 1e-8}}
    return st, [("outputs.p.final", 101325.0 + 2e4 / 0.1 * 0.05, 1e-9, "p = p_out + dp_nominal m / m_nominal"),
                ("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_glycol_loop():
    """FL14: glycol47 (MSL TableBased: density, cp, viscosity polynomials in T) in a closed loop: a tank with port
    losses, a pump, a rising dynamic pipe right after it (av_b) with local heat transfer from 360 K, a valve; flows
    follow the temperatures. Judged against the reference (carbonio run_fl14_probe2: tank T 8e-8, Q 5e-7 off at
    tolerance 1e-8)."""
    st = {"components": {"tank": {"kind": "fl_tank", "height": 5, "crossArea": 1.0, "level_start": 1, "T_start": 300.0,
                                  "medium": "glycol47", "port_diameter": 0.06},
                         "pump": {"kind": "fl_pump", "curve": [[0, 20], [0.005, 15], [0.01, 0]], "N_nominal": "1450 rpm"},
                         "pipe": {"kind": "fl_dynamic_pipe", "length": 10.0, "diameter": 0.04, "nNodes": 3,
                                  "height_ab": 1.0, "heat_transfer": "local"},
                         "v": {"kind": "fl_valve", "Kv": 20, "opening": 0.6, "dp_nominal": 1e5, "m_flow_nominal": 5},
                         "w": {"kind": "fixed_temperature", "T": 360.0}},
          "connect": [["tank.port", "pump.port_a"], ["pump.port_b", "pipe.port_a"], ["pipe.port_b", "v.port_a"],
                      ["v.port_b", "tank.port"], ["pipe.heat", "w.port"]],
          "outputs": {"m": "pump.m_flow", "T": "tank.T", "Q": "pipe.heat.Q_flow", "l": "tank.level"},
          "analysis": {"kind": "transient", "stop_time": 300, "intervals": 10, "tolerance": 1e-8}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers T-dependent liquids (FL14)"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.mass.ok", 1, {"abs": 0.5}, "mass balance (a closed loop: the stored mass's own error)"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_essotherm_pipe():
    """FL14: essotherm650 (viscosity over four decades) through a rising dynamic pipe heated from 500 K with local
    heat transfer (laminar: Hausen); outlet temperature, heat and inlet pressure against the reference (carbonio
    run_fl14_probe2: 2e-12)."""
    st = {"components": {"src": {"kind": "fl_mass_flow", "m_flow": 0.5, "T": 400.0, "medium": "essotherm650"},
                         "pipe": {"kind": "fl_dynamic_pipe", "length": 8.0, "diameter": 0.03, "nNodes": 4,
                                  "heat_transfer": "local", "T_start": 400.0, "height_ab": 2.0},
                         "w": {"kind": "fixed_temperature", "T": 500.0}, "Ts": {"kind": "fl_temperature"},
                         "b": {"kind": "fl_boundary", "T": 400.0}},
          "connect": [["src.port", "pipe.port_a"], ["pipe.port_b", "Ts.port_a"], ["Ts.port_b", "b.port"],
                      ["pipe.heat", "w.port"]],
          "outputs": {"T": "Ts.T", "Q": "pipe.heat.Q_flow", "pa": "pipe.p_a"},
          "analysis": {"kind": "transient", "stop_time": 120, "intervals": 12, "tolerance": 1e-8}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_static_head():
    """FL14: a static pipe rising 1 m: MSL's StaticPipe gives port_b.h_outflow = inStream(port_a.h_outflow) - g
    height_ab, so the energy balance needs the rise's work -m g height_ab (carbonio run_fl14_probe2 e1_static:
    1.6e-5 off without it); essotherm650 at 150 degC in, 200 degC at the far boundary."""
    st = {"components": {"a": {"kind": "fl_boundary", "p": 3e5, "T": 423.15, "medium": "essotherm650"},
                         "pipe": {"kind": "fl_pipe", "length": 5.0, "diameter": 0.04, "height_ab": 1.0},
                         "o": {"kind": "fl_orifice", "diameter": 0.03, "zeta": 1.5},
                         "r": {"kind": "fl_resistance", "a": 1e8, "b": 1e5}, "b": {"kind": "fl_boundary", "T": 473.15}},
          "connect": [["a.port", "pipe.port_a"], ["pipe.port_b", "o.port_a"], ["o.port_b", "r.port_a"],
                      ["r.port_b", "b.port"]],
          "outputs": {"m": "pipe.m_flow", "pb": "pipe.p_b", "pr": "r.p_a"},
          "analysis": {"kind": "transient", "stop_time": 1, "intervals": 2, "tolerance": 1e-8}}
    return st, [("outputs.m.final", 0.2876681864585172, 1e-6, "carbonio run_fl14_probe2 (the reference: 8.5e-15)"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance with the rise's work"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference")]


def _fl_gas_valve_volume():
    """FL15: air (DryAirNasa) from 3 bar through a gas valve (ValveCompressible) into a 50 l volume that empties
    through an orifice: the volume's pressure and temperature (it heats by compression, then cools) against the
    reference (carbonio run_fl15_probe1: p 4.6e-8, T 1e-8 at tolerance 1e-8)."""
    st = {"components": {"a": {"kind": "fl_boundary", "p": 3e5, "T": 300.0, "medium": "air"},
                         "v": {"kind": "fl_valve_gas", "Kv": 1.0, "p_nominal": 3e5, "dp_nominal": 1e5,
                               "m_flow_nominal": 0.1},
                         "vol": {"kind": "fl_volume", "V": 0.05, "p_start": 1e5, "T_start": 300.0},
                         "o": {"kind": "fl_orifice", "diameter": 0.005, "zeta": 1.0},
                         "b": {"kind": "fl_boundary", "p": 1e5, "T": 300.0}},
          "connect": [["a.port", "v.port_a"], ["v.port_b", "vol.port"], ["vol.port", "o.port_a"], ["o.port_b", "b.port"]],
          "outputs": {"p": "vol.p", "T": "vol.T", "mv": "v.m_flow", "mo": "o.m_flow"},
          "analysis": {"kind": "transient", "stop_time": 20, "intervals": 10, "tolerance": 1e-8}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers gases (FL15)"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_gas_choked():
    """FL15: a 6 bar supply through an equal-percentage gas valve sized at its operating point (choked: x above
    Fxt), a 200 l volume cooled through a conductor, a gas check valve to 1 bar (carbonio run_fl15_probe2: 1e-10)."""
    st = {"components": {"a": {"kind": "fl_boundary", "p": 6e5, "T": 330.0, "medium": "air"},
                         "v": {"kind": "fl_valve_gas", "p_nominal": 6e5, "dp_nominal": 4e5, "m_flow_nominal": 0.2,
                               "opening": 0.7, "characteristic": "equal_percentage"},
                         "vol": {"kind": "fl_volume", "V": 0.2, "p_start": 1.2e5, "T_start": 300.0},
                         "cv": {"kind": "fl_valve_gas", "Kv": 2.0, "p_nominal": 3e5, "dp_nominal": 1e5,
                                "m_flow_nominal": 0.1, "checkValve": True},
                         "b": {"kind": "fl_boundary", "p": 1e5, "T": 300.0},
                         "g": {"kind": "thermal_conductor", "G": 20.0}, "amb": {"kind": "fixed_temperature", "T": 290.0}},
          "connect": [["a.port", "v.port_a"], ["v.port_b", "vol.port"], ["vol.port", "cv.port_a"], ["cv.port_b", "b.port"],
                      ["vol.heatPort", "g.port_a"], ["g.port_b", "amb.port"]],
          "outputs": {"p": "vol.p", "T": "vol.T", "mv": "v.m_flow", "mc": "cv.m_flow"},
          "analysis": {"kind": "transient", "stop_time": 30, "intervals": 10, "tolerance": 1e-8}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.mass.ok", 1, {"abs": 0.5}, "mass balance")]


def _fl_gas_pipe():
    """FL15: a mass-flow source fills a 100 l air volume that feeds a gas valve and a rising, cooled 4-node dynamic
    pipe into the atmosphere (the pipe's last volume at the boundary's pressure; carbonio run_fl15_probe2: Q 4.5e-7,
    the others 7e-8)."""
    st = {"components": {"src": {"kind": "fl_mass_flow", "m_flow": 0.08, "T": 320.0, "medium": "air"},
                         "vol": {"kind": "fl_volume", "V": 0.1, "p_start": 2e5, "T_start": 300.0},
                         "v": {"kind": "fl_valve_gas", "Kv": 3.0, "p_nominal": 2e5, "dp_nominal": 5e4,
                               "m_flow_nominal": 0.1},
                         "pipe": {"kind": "fl_dynamic_pipe", "length": 30.0, "diameter": 0.05, "nNodes": 4,
                                  "heat_transfer": "constant", "alpha": 30.0, "T_start": 300.0, "p_a_start": 1.5e5,
                                  "p_b_start": 1e5, "height_ab": 5.0},
                         "w": {"kind": "fixed_temperature", "T": 300.0}, "b": {"kind": "fl_boundary", "p": 1e5, "T": 300.0}},
          "connect": [["src.port", "vol.port"], ["vol.port", "v.port_a"], ["v.port_b", "pipe.port_a"],
                      ["pipe.port_b", "b.port"], ["pipe.heat", "w.port"]],
          "outputs": {"p": "vol.p", "T": "vol.T", "m": "v.m_flow", "pa": "pipe.p_a", "Q": "pipe.heat.Q_flow"},
          "analysis": {"kind": "transient", "stop_time": 40, "intervals": 10, "tolerance": 1e-8}}
    return st, [("checks.reference.covered", 1, {"abs": 0.5}, "the reference covers it"),
                ("checks.reference.max_error_rel", 0.0, {"abs": 1e-4}, "OpenModelica = the reference"),
                ("checks.fluid_energy.ok", 1, {"abs": 0.5}, "energy balance")]


def _fl_npsh_lift():
    """FL16, FL17: 80 degC water lifted 3 m to a pump (tank level 1 m, the pump 4 m above the tank's port): NPSH
    available = (p_in + rho v^2/2 - p_vap(T_in)) / (rho g) = 1.143 m (the reference; by hand from its p_in, v and
    IF97's p_vap) against NPSH3 2.39 m at 15.8 m3/h (linear between the curve's flows): ratio 0.477, status 'below',
    warned, reliable. Onset: p_in - eye_dip 3 kPa - pulse_amplitude 1.5 kPa = 47.99 kPa, 0.6 kPa above p_vap (no
    cavitation onset) and 53.3 kPa below p_ambient (air release)."""
    st = {"components": {"tank": {"kind": "fl_tank", "height": 3, "crossArea": 2.0, "level_start": 1, "T_start": 353.15},
                         "pipe": {"kind": "fl_pipe", "length": 6, "diameter": 0.04, "height_ab": 4.0},
                         "pump": {"kind": "fl_pump", "curve": [[0, 25], [0.004, 22], [0.008, 12]], "N_nominal": "2900 rpm",
                                  "npsh_required": [[0.002, 1.5], [0.006, 3.0], [0.01, 5.0]], "inlet_diameter": 0.04,
                                  "eye_dip": 3000, "pulse_amplitude": 1500},
                         "v": {"kind": "fl_valve", "Kv": 15, "dp_nominal": 1e5, "m_flow_nominal": 4},
                         "b": {"kind": "fl_boundary", "p": 1.5e5, "T": 353.15}},
          "connect": [["tank.port", "pipe.port_a"], ["pipe.port_b", "pump.port_a"], ["pump.port_b", "v.port_a"],
                      ["v.port_b", "b.port"]],
          "outputs": {"m": "pump.m_flow", "p": "pump.port_a.p"},
          "analysis": {"kind": "transient", "stop_time": 60, "intervals": 6, "tolerance": 1e-8}}
    return st, [("npsh.pump.NPSHa_min_m", 1.1427307251012755, 1e-4, "NPSH available (the reference's)"),
                ("npsh.pump.short", 1, {"abs": 0.5}, "below NPSH3: warned"),
                ("npsh.pump.ratio_min", 0.47728200078016436, 1e-4, "NPSHa / NPSH3 (status 'below')"),
                ("npsh.pump.T_in_at_min_K", 353.15 - 9.80665 * 4.0 / 4184, {"abs": 1e-5},
                 "the inlet T: the tank's less g height_ab / cp (StaticPipe)"),
                ("npsh.pump.onset.air_margin_min_Pa", 52493.23150138828 - 4500 - 101325, 1e-4,
                 "p_in - dip - amplitude - p_ambient: air release"),
                ("npsh.pump.onset.cavitation_onset", 0, {"abs": 0.5}, "0.6 kPa above the vapour pressure")]


FLUID_CASES = {"fl_drain_torricelli": _fl_drain, "fl_pipe_laminar": _fl_laminar, "fl_pump_system_curve": _fl_pump_system,
               "fl_valve_kv": _fl_valve, "fl_heated_pipe": _fl_heated_pipe, "fl_air_fill": _fl_air_fill,
               "fl_pipe_turbulent": _fl_turbulent, "fl_two_tanks": _fl_two_tanks, "fl_network_reference": _fl_network,
               "fl_cfdt_pump": _fl_cfdt_pump, "fl_cfdt_resistance": _fl_cfdt_resistance,
               "fl_sweep_opening": _fl_sweep_opening, "fl_fit_kv": _fl_fit_kv, "fl_check_valve": _fl_check_valve,
               "fl_tank_port_drain": _fl_tank_port_drain, "fl_loop_reference": _fl_loop_reference,
               "fl_heated_tank": _fl_heated_tank, "fl_pump_heating": _fl_pump_heating,
               "fl_thermal_reference": _fl_thermal_reference, "fl_pump_into_tank": _fl_pump_into_tank,
               "fl_heated_loop": _fl_heated_loop, "fl_pipe_loop_reference": _fl_pipe_loop_reference,
               "fl_volume_reference": _fl_volume_reference, "fl_glycol_loop": _fl_glycol_loop,
               "fl_essotherm_pipe": _fl_essotherm_pipe, "fl_static_head": _fl_static_head,
               "fl_gas_valve_volume": _fl_gas_valve_volume, "fl_gas_choked": _fl_gas_choked, "fl_gas_pipe": _fl_gas_pipe,
               "fl_npsh_lift": _fl_npsh_lift}
# judged on OpenModelica only: checks of OpenModelica's run against the reference (checks.reference); reference
# runs check their own energy balance since FL12 (fl_heated_tank runs there), gases since FL15 (fl_air_fill)
FLUID_OMC_ONLY = {"fl_heated_pipe", "fl_network_reference", "fl_loop_reference",
                  "fl_thermal_reference", "fl_pump_into_tank", "fl_heated_loop", "fl_pipe_loop_reference",
                  "fl_volume_reference", "fl_glycol_loop", "fl_essotherm_pipe", "fl_static_head", "fl_gas_valve_volume",
                  "fl_gas_choked", "fl_gas_pipe"}
