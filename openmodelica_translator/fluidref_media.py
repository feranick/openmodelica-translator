"""fluidref_media.py — MSL 4.0.0 fluid utilities, friction/valve/pump relations, coverage checks, and media models.

Extracted from fluidref.py so media property models and regularised MSL utilities live in a focused module;
fluidref.py re-exports all symbols for backward compatibility.
"""
from __future__ import annotations

import math

import numpy as np

from . import catalog as C

KV2AV, CV2AV, RE_TURBULENT = 27.7e-6, 24.0e-6, 4000.0
EPS = 2.220446049250313e-16
COVERED = {"fl_system", "fl_boundary", "fl_mass_flow", "fl_pipe", "fl_resistance", "fl_orifice", "fl_valve",
           "fl_valve_linear", "fl_pump", "fl_tank", "fl_pressure", "fl_temperature", "fl_mass_flow_sensor",
           "fl_volume_flow_sensor", "fl_relative_pressure", "fl_dynamic_pipe", "fl_volume", "fl_valve_gas"}
TWO_PORT = {"fl_pipe", "fl_resistance", "fl_orifice", "fl_valve", "fl_valve_gas", "fl_valve_linear", "fl_pump",
            "fl_temperature",
            "fl_mass_flow_sensor", "fl_volume_flow_sensor"}
ZERO_DP = {"fl_temperature", "fl_mass_flow_sensor", "fl_volume_flow_sensor"}
# thermal parts the reference solves with the fluid's temperatures (FL9): a linear network on the storages' heat ports
THERMAL = {"fixed_temperature", "fixed_heat_flow", "thermal_conductor", "thermal_resistor", "heat_capacitor",
           "temperature_sensor"}
T0_MEDIUM = 273.15          # PartialSimpleMedium T0 (ConstantPropertyLiquidWater): h = cp (T - T0), u = cv (T - T0)


class FluidRefError(ValueError):
    pass


# ---- MSL utilities (Modelica.Fluid.Utilities, Dissipation) --------------------------------------------------------
def reg_root(x, delta=0.01):
    return x / (x * x + delta * delta) ** 0.25


def _poly3_d0(x, x1, y1, y1d, y0d):
    a1 = x1 * y0d
    a2 = 3 * y1 - x1 * y1d - 2 * a1
    a3 = y1 - a2 - a1
    xx = x / x1
    return xx * (a1 + xx * (a2 + xx * a3))


def _reg_root2_utility(x, x1, k1, k2, use_yd0=False, yd0=1.0):
    sk1, sk2 = (math.sqrt(k1) if k1 > 0 else 0.0), (math.sqrt(k2) if k2 > 0 else 0.0)
    if k2 > 0:
        x2 = -x1 * (k2 / k1)
    elif k1 > 0:
        x2 = -x1
    else:
        return 0.0
    if x <= x2:
        return -sk2 * math.sqrt(abs(x))
    y1 = sk1 * math.sqrt(x1)
    y2 = -sk2 * math.sqrt(abs(x2))
    y1d = sk1 / math.sqrt(x1) / 2
    y2d = sk2 / math.sqrt(abs(x2)) / 2
    if use_yd0:
        y0d = yd0
    else:
        w = x2 / x1
        y0d = ((3 * y2 - x2 * y2d) / w - (3 * y1 - x1 * y1d) * w) / (2 * x1 * (1 - w))
    w1 = sk1 * math.sqrt(8.75 / x1)
    w2 = sk2 * math.sqrt(8.75 / abs(x2))
    y0d = min(y0d, 0.9 * min(w1, w2))
    if x >= 0:
        return y1 * _poly3_d0(x / x1, 1, 1, y1d * x1 / y1, y0d * x1 / y1)
    return y1 * _poly3_d0(x / x1, x2 / x1, y2 / y1, y2d * x1 / y1, y0d * x1 / y1)


def reg_root2(x, x_small, k1, k2, use_yd0=False, yd0=1.0):
    """Utilities.regRoot2."""
    if x >= x_small:
        return math.sqrt(k1) * math.sqrt(x)
    if x <= -x_small:
        return -math.sqrt(k2) * math.sqrt(abs(x))
    if k1 >= k2:
        return _reg_root2_utility(x, x_small, k1, k2, use_yd0, yd0)
    return -_reg_root2_utility(-x, x_small, k2, k1, use_yd0, yd0)


def _reg_square2_utility(x, x1, k1, k2):
    x2 = -x1
    if x <= x2:
        return -k2 * x * x
    y1, y2 = k1 * x1 * x1, -k2 * x2 * x2
    y1d, y2d = k1 * 2 * x1, -k2 * 2 * x2
    w = x2 / x1
    y0d = ((3 * y2 - x2 * y2d) / w - (3 * y1 - x1 * y1d) * w) / (2 * x1 * (1 - w))
    ww = 0.9 * min(math.sqrt(5) * k1 * x1, math.sqrt(5) * k2 * abs(x2))
    if ww < y0d:
        y0d = ww
    return _poly3_d0(x, x1, y1, y1d, y0d) if x >= 0 else _poly3_d0(x, x2, y2, y2d, y0d)


def reg_square2(x, x_small, k1, k2):
    """Utilities.regSquare2 (use_yd0 = false): k1 x|x| for x >= 0, k2 x|x| below, cubic within x_small."""
    if x >= x_small:
        return k1 * x * x
    if x <= -x_small:
        return -k2 * x * x
    if k1 >= k2:
        return _reg_square2_utility(x, x_small, k1, k2)
    return -_reg_square2_utility(-x, x_small, k2, k1)


def reg_step(x, y1, y2, x_small=1e-5):
    """Utilities.regStep."""
    if x > x_small:
        return y1
    if x < -x_small:
        return y2
    if x_small > 0:
        return (x / x_small) * ((x / x_small) ** 2 - 3) * (y2 - y1) / 4 + (y1 + y2) / 2
    return (y1 + y2) / 2


def smooth_power(x, deltax, pw):
    """Dissipation.Utilities.Functions.General.SmoothPower."""
    ad = abs(deltax)
    c3 = (pw - 1) / 2 * ad ** (pw - 3)
    c1 = (3 - pw) / 2 * ad ** (pw - 1)
    if x >= ad:
        return x ** pw
    if x <= -ad:
        return -((-x) ** pw)
    return (c1 + c3 * x * x) * x


def cubic_hermite_d(x, x1, x2, y1, y2, y1d, y2d):
    """Utilities.cubicHermite_withDerivative: (y, dy/dx)."""
    h = x2 - x1
    if not abs(h) > 0:
        return (y1 + y2) / 2, math.copysign(math.inf, y2 - y1) if y2 != y1 else 0.0
    t = (x - x1) / h
    a3, a2 = t ** 3, t ** 2
    h00, h10, h01, h11 = 2 * a3 - 3 * a2 + 1, a3 - 2 * a2 + t, -2 * a3 + 3 * a2, a3 - a2
    h00d, h10d, h01d, h11d = 6 * (a2 - t), 3 * a2 - 4 * t + 1, 6 * (t - a2), 3 * a2 - 2 * t
    return (y1 * h00 + h * y1d * h10 + y2 * h01 + h * y2d * h11,
            y1 * h00d / h + y1d * h10d + y2 * h01d / h + y2d * h11d)


def reg_fun3(x, x0, x1, y0, y1, y0d, y1d):
    """Utilities.regFun3: (y, c)."""
    sm = 100 * EPS
    h0 = x1 - x0
    d0 = (y1 - y0) / h0
    if abs(d0) <= 0:
        return y0 + d0 * (x - x0), 0.0
    if abs(y1d + y0d - 2 * d0) < sm:
        y = y0 + (x - x0) * (y0d + (x - x0) / h0 * ((-2 * y0d - y1d + 3 * d0) + (x - x0) * (y0d + y1d - 2 * d0) / h0))
        a = (x0 + x1) / 2
        c = 3 * (y0d + y1d - 2 * d0) * (a - x0) ** 2 / h0 ** 2 + 2 * (-2 * y0d - y1d + 3 * d0) * (a - x0) / h0 + y0d
        return y, c
    xstar = 1 / 3 * (-3 * x0 * y0d - 3 * x0 * y1d + 6 * x0 * d0 - 2 * h0 * y0d - h0 * y1d + 3 * h0 * d0) / (
        -y0d - y1d + 2 * d0)
    mu = xstar - x0
    eta = x1 - xstar
    omega = 3 * (y0d + y1d - 2 * d0) * (xstar - x0) ** 2 / h0 ** 2 + 2 * (-2 * y0d - y1d + 3 * d0) * (xstar - x0) / h0 + y0d
    aux01 = 0.25 * math.copysign(1.0, d0) * min(abs(omega), abs(d0))
    single = False
    if abs(y0d - y1d) <= sm:
        aux02 = y0d
        if y1 > y0 + y0d * (x1 - x0):
            single = True
    elif abs(y1d + y0d - 2 * d0) < sm:
        aux02 = (6 * d0 * (y1d + y0d - 1.5 * d0) - y1d * y0d - y1d ** 2 - y0d ** 2) * (
            1 if (y1d + y0d - 2 * d0) >= 0 else -1) * math.inf
    else:
        aux02 = (6 * d0 * (y1d + y0d - 1.5 * d0) - y1d * y0d - y1d ** 2 - y0d ** 2) / (3 * (y1d + y0d - 2 * d0))
    if (((mu > 0) and (eta < h0) and (d0 * omega <= 0)) or (abs(aux01) < abs(aux02) and aux02 * d0 >= 0) or
            (abs(aux01) < abs(0.1 * d0))) and not single:
        c = aux01
        if abs(c) < abs(aux02) and aux02 * d0 >= 0:
            c = aux02
        if abs(c) < abs(0.1 * d0):
            c = 0.1 * d0
        theta0 = (y0d * mu + y1d * eta) / h0
        if abs(theta0 - c) < 1e-6:
            c = (1 - 1e-6) * theta0
        rho = 3 * (d0 - c) / (theta0 - c)
        mu_t, eta_t = rho * mu, rho * eta
        xi1, xi2 = x0 + mu_t, x1 - eta_t
        a1 = (y0d - c) / max(mu_t ** 2, sm)
        a2 = (y1d - c) / max(eta_t ** 2, sm)
        const12 = y0 - a1 / 3 * (x0 - xi1) ** 3 - c * x0
        const3 = y1 - a2 / 3 * (x1 - xi2) ** 3 - c * x1
        if x < xi1:
            return a1 / 3 * (x - xi1) ** 3 + c * x + const12, c
        if x < xi2:
            return c * x + const12, c
        return a2 / 3 * (x - xi2) ** 3 + c * x + const3, c
    y = y0 + (x - x0) * (y0d + (x - x0) / h0 * ((-2 * y0d - y1d + 3 * d0) + (x - x0) * (y0d + y1d - 2 * d0) / h0))
    a = (x0 + x1) / 2
    c = 3 * (y0d + y1d - 2 * d0) * (a - x0) ** 2 / h0 ** 2 + 2 * (-2 * y0d - y1d + 3 * d0) * (a - x0) / h0 + y0d
    return y, c


# ---- WallFriction.Detailed (Modelica.Fluid.Pipes.BaseClasses.WallFriction.Detailed, MSL 4.0.0) ---------------------
def m_flow_of_dp_fric(dp, rho_a, mu_a, L, D, A, Re1, Re2, Delta, rho_b=None, mu_b=None):
    """Detailed.Internal.m_flow_of_dp_fric: (m_flow, dm_flow/ddp). Hagen-Poiseuille below Re1, Colebrook-White
    above, a cubic Hermite spline in log-log space (lambda2 = lambda Re^2, Re) between Re1 and Re2; the upstream
    density and viscosity (port_a's for dp >= 0, port_b's else)."""
    rho, mu = (rho_a, mu_a) if dp >= 0 or rho_b is None else (rho_b, mu_b)
    lam2 = abs(dp) * 2 * D ** 3 * rho / (L * mu * mu)
    aux1 = (2 * D ** 3 * rho) / (L * mu ** 2)
    Re = lam2 / 64
    dRe = aux1 / 64
    if Re > Re1:
        Re = -2 * math.sqrt(lam2) * math.log10(2.51 / math.sqrt(lam2) + 0.27 * Delta)
        a2 = math.sqrt(aux1 * abs(dp))
        dRe = 1 / math.log(10) * (-2 * math.log(2.51 / a2 + 0.27 * Delta) * aux1 / (2 * a2) +
                                  2 * 2.51 / (2 * abs(dp) * (2.51 / a2 + 0.27 * Delta)))
        if Re < Re2:                                    # interpolateInRegion2_withDerivative
            x1, y1, y1d = math.log10(64 * Re1), math.log10(Re1), 1.0
            aux3 = math.log10(Delta / 3.7 + 5.74 / Re2 ** 0.9)
            L2 = 0.25 * (Re2 / aux3) ** 2
            aux4 = 2.51 / math.sqrt(L2) + 0.27 * Delta
            aux5 = -2 * math.sqrt(L2) * math.log10(aux4)
            x2, y2 = math.log10(L2), math.log10(aux5)
            y2d = 0.5 + (2.51 / math.log(10)) / (aux5 * aux4)
            y, dy = cubic_hermite_d(math.log10(lam2), x1, x2, y1, y2, y1d, y2d)
            Re = 10 ** y
            dRe = Re / abs(dp) * dy
    return A / D * mu * (Re if dp >= 0 else -Re), A / D * mu * dRe


def pipe_detailed(dp, rho, mu, L, D, rough, dp_small, g_h, rho_b=None, mu_b=None):
    """Detailed.massFlowRate_dp_staticHead (Re_turbulent 4000, crossArea pi D^2/4): the static head and the
    friction with port_a's density and viscosity for flow a -> b and port_b's for b -> a (rho_b, mu_b: the same as
    port_a's when not given), regFun3 between dp_b = min(heads) - dp_small and dp_a = max(heads) + dp_small through
    zero flow at their mean."""
    rho_b = rho if rho_b is None else rho_b
    mu_b = mu if mu_b is None else mu_b
    Delta = rough / D
    Re1 = min((745 * math.exp(1 if Delta <= 0.0065 else 0.0065 / Delta)) ** 0.97, RE_TURBULENT)
    Re2 = RE_TURBULENT
    dga, dgb = g_h * rho, g_h * rho_b
    dp_a, dp_b = max(dga, dgb) + dp_small, min(dga, dgb) - dp_small
    args = (rho, mu, L, D, math.pi * D * D / 4, Re1, Re2, Delta, rho_b, mu_b)
    if dp >= dp_a:
        return m_flow_of_dp_fric(dp - dga, *args)[0]
    if dp <= dp_b:
        return m_flow_of_dp_fric(dp - dgb, *args)[0]
    ma, da = m_flow_of_dp_fric(dp_a - dga, *args)
    mb, db = m_flow_of_dp_fric(dp_b - dgb, *args)
    dz0 = (dga + dgb) / 2
    _, dz = reg_fun3(dz0, dp_b, dp_a, mb, ma, db, da)
    if dp > dz0:
        return reg_fun3(dp, dz0, dp_a, 0.0, ma, dz, da)[0]
    return reg_fun3(dp, dp_b, dz0, mb, 0.0, db, dz)[0]


# ---- pumps and valves -----------------------------------------------------------------------------------------------
def pump_curve(V, Vn, Hn):
    """PumpCharacteristics.linearFlow / quadraticFlow / polynomialFlow (linear outside the points, n > 2)."""
    n = len(Vn)
    c = np.linalg.solve(np.vander(np.asarray(Vn, float), n, increasing=True), np.asarray(Hn, float))
    if n == 2:
        return c[0] + V * c[1]
    vmin, vmax = min(Vn), max(Vn)

    def slope(v):
        return sum((i) * v ** (i - 1) * c[i] for i in range(1, n))
    if V < vmin:
        return max(Hn) + (V - vmin) * slope(vmin)
    if V > vmax:
        return min(Hn) + (V - vmax) * slope(vmax)
    return float(sum(V ** i * c[i] for i in range(n)))


def valve_char(kind, pos, rangeability=20.0, delta=0.01):
    if kind == "linear":
        return pos
    if kind == "quadratic":
        return pos * pos
    return rangeability ** (pos - 1) if pos > delta else pos / delta * rangeability ** (delta - 1)


# ---- coverage ---------------------------------------------------------------------------------------------------------
HYDRAULIC_INPUTS = {"p_in", "m_flow_in", "opening", "w_in"}     # inputs that change the flows (T_in, heat do not)


def covered(net) -> tuple[bool, str]:
    """(True, '') when every element is a Modelica.Fluid kind the reference has, on constant-density liquids."""
    if net is None or not net.elems:
        return False, "no network"
    sysp = next((d["params"] for d in net.elems.values() if d["kind"] == "fl_system"), {})
    for e, d in sorted(net.elems.items()):
        k, p, c = d["kind"], d["params"], d["comp"]
        if k in THERMAL:
            continue
        if C.KINDS[k].get("domain") != "mfluid":
            return False, (f"{c} ({k}) is not Modelica.Fluid or a thermal part the reference has ("
                           f"{', '.join(sorted(THERMAL))})")
        if k not in COVERED:
            return False, f"{c} ({k}) is not in the Fluid reference (gas valves, shaft pumps)"
        if k == "fl_system":
            continue
        mv = p.get("medium") or "water"
        if C.fmedium(mv)["class"] != "liquid_const" and not (isinstance(mv, str) and mv in
                                                             (*TABLES, "air", "simple_air")):
            return False, f"{c}: medium {C.fmedium(mv)['name']} (not in the reference)"
        inputs = sorted(HYDRAULIC_INPUTS & set(d.get("enabled") or ()))
        if inputs:
            return False, f"{c}: input {inputs[0]} connected (constant values only)"
        if k in ("fl_pipe", "fl_dynamic_pipe"):
            if p.get("friction") not in ("detailed", "nominal_laminar"):
                return False, f"{c}: friction {p.get('friction')} (detailed and nominal_laminar only)"
        if k == "fl_dynamic_pipe":
            st = p.get("_structure") or "av_vb"
            if st not in ("av_vb", "av_b"):
                return False, f"{c}: modelStructure {st} (av_vb and av_b only)"
            if st == "av_vb" and int(p["nNodes"]) < 2:
                return False, f"{c}: nNodes 1 with modelStructure av_vb (MSL asserts nNodes >= 2)"
        if k == "fl_resistance" and not float(p.get("a") or 0) > 0:
            return False, f"{c}: a = 0"
        if k == "fl_tank":
            if sysp.get("dynamics", "fixed_initial") != "fixed_initial":
                return False, f"{c}: system dynamics {sysp.get('dynamics')} (tank levels from fixed_initial only)"
    if sysp and not sysp.get("allowFlowReversal", True):
        return False, "allowFlowReversal false"
    return True, ""


# ---- media ----------------------------------------------------------------------------------------------------------
P_REF_TABLE = 1.013e5        # TableBased reference_p (u = h - reference_p / d: singleState)
T_DEFAULT, T_REFERENCE = 293.15, 298.15    # PartialMedium T_default (rho_nominal, h_default), reference_T


class ConstLiquid:
    """Modelica.Media.Water.ConstantPropertyLiquidWater (or omct's custom liquid built on it): every property
    constant, h = cp (T - T0), u = cv (T - T0)."""
    var = False

    def __init__(self, rho, cp, cv, eta, lam):
        self.rho, self.cp_, self.cv_, self.eta, self.lam_ = rho, cp, cv, eta, lam
        self.d_nom = self.d_ref = rho
        self.h_default = self.h(T_DEFAULT)

    gas = False

    def d(self, T, p=None):
        return self.rho

    def dd(self, T, p=None):
        return 0.0

    def cp(self, T):
        return self.cp_

    def h(self, T):
        return self.cp_ * (T - T0_MEDIUM)

    def T_h(self, h):
        return T0_MEDIUM + h / self.cp_

    def u(self, T):
        return self.cv_ * (T - T0_MEDIUM)

    def du(self, T):
        return self.cv_

    def mu(self, T):
        return self.eta

    def lam(self, T):
        return self.lam_


# Modelica.Media.Incompressible.Examples (MSL 4.0.0): tables in degC (TinK false), npol 2 for every property
TABLES = {
    "glycol47": {"T_min": 243.15, "T_max": 373.15,
                 "rho": [[-30, 1066], [-20, 1062], [-10, 1058], [0, 1054], [20, 1044], [40, 1030], [60, 1015],
                         [80, 999], [100, 984]],
                 "cp": [[-30, 3450], [-20, 3490], [-10, 3520], [0, 3560], [20, 3620], [40, 3690], [60, 3760],
                        [80, 3820], [100, 3890]],
                 "lam": [[-30, 0.397], [-20, 0.396], [-10, 0.395], [0, 0.395], [20, 0.394], [40, 0.393], [60, 0.392],
                         [80, 0.391], [100, 0.390]],
                 "eta": [[-30, 0.160], [-20, 0.0743], [-10, 0.0317], [0, 0.0190], [20, 0.00626], [40, 0.00299],
                         [60, 0.00162], [80, 0.00110], [100, 0.00081]]},
    "essotherm650": {"T_min": 273.15, "T_max": 593.15,
                     "rho": [[0, 909], [20, 897], [40, 884], [60, 871], [80, 859], [100, 846], [150, 813], [200, 781],
                             [250, 748], [300, 715], [320, 702]],
                     "cp": [[0, 1770], [20, 1850], [40, 1920], [60, 1990], [80, 2060], [100, 2130], [150, 2310],
                            [200, 2490], [250, 2670], [300, 2850], [320, 2920]],
                     "lam": [[0, 0.1302], [20, 0.1288], [40, 0.1274], [60, 0.1260], [80, 0.1246], [100, 0.1232],
                             [150, 0.1197], [200, 0.1163], [250, 0.1128], [300, 0.1093], [320, 0.1079]],
                     "eta": [[0, 14370], [20, 1917], [40, 424], [60, 134], [80, 54.5], [100, 26.64], [150, 7.47],
                             [200, 3.22], [250, 1.76], [300, 1.10], [320, 0.94]]},
}


def _horner(c, x):
    y = 0.0
    for a in c:
        y = y * x + a
    return y


class TableLiquid:
    """Modelica.Media.Incompressible.TableBased (MSL 4.0.0, enthalpyOfT true, singleState true): least-squares
    polynomials of degree 2 (Polynomials.fitting) of rho, cp, lambda over T in degC and of log(eta) over 1/T [K];
    h = h0 + integral of cp from T0 (0 degC), u = h - reference_p / d, T from h by inverting h(T)."""
    var = True

    def __init__(self, name):
        t = TABLES[name]
        self.name, self.T_min, self.T_max = name, t["T_min"], t["T_max"]

        def fit(rows, x=lambda v: v, y=lambda v: v):
            a = np.array(rows, float)
            return np.polyfit(x(a[:, 0]), y(a[:, 1]), 2)
        self.p_rho, self.p_cp, self.p_lam = fit(t["rho"]), fit(t["cp"]), fit(t["lam"])
        self.p_eta = fit(t["eta"], x=lambda c: 1.0 / (c + 273.15), y=np.log)
        self.p_drho, self.p_h = np.polyder(self.p_rho), np.polyint(self.p_cp)
        self.p_rho, self.p_cp, self.p_lam, self.p_eta, self.p_drho, self.p_h = (
            [float(v) for v in c] for c in (self.p_rho, self.p_cp, self.p_lam, self.p_eta, self.p_drho, self.p_h))
        self.d_nom, self.d_ref = self.d(T_DEFAULT), self.d(T_REFERENCE)
        self.h_default = self.h(T_DEFAULT)

    gas = False

    def d(self, T, p=None):
        return _horner(self.p_rho, T - 273.15)

    def dd(self, T, p=None):
        return _horner(self.p_drho, T - 273.15)

    def cp(self, T):
        return _horner(self.p_cp, T - 273.15)

    def h(self, T):
        return _horner(self.p_h, T - 273.15)

    def T_h(self, h):
        T = 293.15 + (h - self.h(293.15)) / self.cp(293.15)
        for _ in range(60):
            dT = (self.h(T) - h) / self.cp(T)
            T -= dT
            if abs(dT) < 1e-13 * max(1.0, T):
                break
        return T

    def u(self, T):
        return self.h(T) - P_REF_TABLE / self.d(T)

    def du(self, T):
        d = self.d(T)
        return self.cp(T) + P_REF_TABLE * self.dd(T) / (d * d)

    def mu(self, T):
        return math.exp(_horner(self.p_eta, 1.0 / T))

    def lam(self, T):
        return _horner(self.p_lam, T - 273.15)


R_UNIVERSAL = 8.31446261815324          # Modelica.Constants.R
P_DEFAULT, P_REFERENCE = 101325.0, 101325.0


class IdealGas:
    """Ideal gases (FL15): d = p / (R T), u = h - R T (both media of MSL 4.0.0 omct offers):
    simple_air: Air.SimpleAir (PartialSimpleIdealGasMedium: cp 1005.45, MM 0.0289651159, eta 1.82e-5, lambda 0.026,
                h = cp (T - T0) with T0 = reference_T 298.15);
    air: Air.DryAirNasa (SingleGasNasa with SingleGasesData.Air: NASA-7 polynomials, excludeEnthalpyOfFormation,
         ZeroAt0K: h = h_T - Hf + H0; viscosity and conductivity polynomials in degC, evaluateWithRange -150..1000
         degC, linear outside)."""
    var, gas = True, True
    NASA_AIR = {"MM": 0.0289651159, "Hf": -4333.833858403446, "H0": 298609.6803431054, "Tlimit": 1000.0,
                "alow": [10099.5016, -196.827561, 5.00915511, -0.00576101373, 1.06685993e-005, -7.94029797e-009,
                         2.18523191e-012], "blow": [-176.796731, -3.921504225],
                "ahigh": [241521.443, -1257.8746, 5.14455867, -0.000213854179, 7.06522784e-008, -1.07148349e-011,
                          6.57780015e-016], "bhigh": [6462.26319, -8.147411905], "R_s": 287.0512249529787}
    ETA = [9.7391102886305869E-15, -3.1353724870333906E-11, 4.3004876595642225E-08, -3.8228016291758240E-05,
           5.0427874367180762E-02, 1.7239260139242528E+01]
    LAM = [6.5691470817717812E-15, -3.4025961923050509E-11, 5.3279284846303157E-08, -4.5340839289219472E-05,
           7.6129675309037664E-02, 2.4169481088097051E+01]

    def __init__(self, name):
        self.name = name
        if name == "simple_air":
            self.R = R_UNIVERSAL / 0.0289651159
            self.cp_c, self.T0 = 1005.45, 298.15
        else:
            self.R = self.NASA_AIR["R_s"]
        self.d_nom = self.d(T_DEFAULT, P_DEFAULT)
        self.d_ref = self.d(T_REFERENCE, P_REFERENCE)
        self.h_default = self.h(T_DEFAULT)

    def d(self, T, p=None):
        return p / (self.R * T)

    def dd(self, T, p=None):
        return -p / (self.R * T * T)

    def cp(self, T):
        if self.name == "simple_air":
            return self.cp_c
        D = self.NASA_AIR
        a = D["alow"] if T < D["Tlimit"] else D["ahigh"]
        return D["R_s"] * (1 / (T * T) * (a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * (a[4] + T * (a[5] +
                                                                                                    a[6] * T)))))))

    def h(self, T):
        if self.name == "simple_air":
            return self.cp_c * (T - self.T0)
        D = self.NASA_AIR
        a, b = (D["alow"], D["blow"]) if T < D["Tlimit"] else (D["ahigh"], D["bhigh"])
        return D["R_s"] * ((-a[0] + T * (b[0] + a[1] * math.log(T) + T * (a[2] + T * (0.5 * a[3] + T * (
            1 / 3 * a[4] + T * (0.25 * a[5] + 0.2 * a[6] * T)))))) / T) - D["Hf"] + D["H0"]

    def T_h(self, h):
        if self.name == "simple_air":
            return self.T0 + h / self.cp_c
        T = 300.0 + (h - self.h(300.0)) / self.cp(300.0)
        for _ in range(60):
            dT = (self.h(T) - h) / self.cp(T)
            T -= dT
            if abs(dT) < 1e-13 * max(1.0, T):
                break
        return T

    def u(self, T):
        return self.h(T) - self.R * T

    def du(self, T):
        return self.cp(T) - self.R

    @staticmethod
    def _range(c, x):                   # Polynomials.evaluateWithRange over -150..1000 degC
        lo, hi = 123.15 - 273.15, 1273.15 - 273.15

        def ev(u):
            return _horner(c, u)

        def der(u):
            n = len(c) - 1
            return sum(c[k] * (n - k) * u ** (n - k - 1) for k in range(n))
        if x < lo:
            return ev(lo) - der(lo) * (lo - x)
        if x > hi:
            return ev(hi) + der(hi) * (x - hi)
        return ev(x)

    def mu(self, T):
        return 1.82e-5 if self.name == "simple_air" else 1e-6 * self._range(self.ETA, T - 273.15)

    def lam(self, T):
        return 0.026 if self.name == "simple_air" else 1e-3 * self._range(self.LAM, T - 273.15)


_MEDIA = {}


def medium_of(p):
    """The medium object of an element's params (water, a custom constant liquid {rho, cp, eta, lambda}, glycol47,
    essotherm650); FluidRefError for the others (gases)."""
    m = p.get("medium") or "water"
    key = repr(m)
    if key not in _MEDIA:
        if isinstance(m, dict):
            cp = float(m.get("cp", 4184.0))
            _MEDIA[key] = ConstLiquid(float(m.get("rho", 995.586)), cp, cp, float(m.get("eta", 1.0e-3)),
                                      float(m.get("lambda", 0.598)))
        elif m == "water":
            _MEDIA[key] = ConstLiquid(995.586, 4184.0, 4184.0, 1.0e-3, 0.598)
        elif m in TABLES:
            _MEDIA[key] = TableLiquid(m)
        elif m in ("air", "simple_air"):
            _MEDIA[key] = IdealGas(m)
        else:
            raise FluidRefError(f"medium {m}: not in the Fluid reference")
    return _MEDIA[key]


def T_of_U(med, U, V=None, m=None, p=None):
    """Temperature of a storage from its internal energy: a fixed volume V (m = V d(T, p)) or a given mass m."""
    if not med.var:
        mm = m if m is not None else V * med.rho
        return T0_MEDIUM + U / (mm * med.cv_)
    T = 300.0
    for _ in range(100):
        if V is not None:
            f = V * med.d(T, p) * med.u(T) - U
            df = V * (med.dd(T, p) * med.u(T) + med.d(T, p) * med.du(T))
        else:
            f = m * med.u(T) - U
            df = m * med.du(T)
        dT = f / df
        T -= dT
        if abs(dT) < 1e-12 * max(1.0, T):
            break
    return T


def splice(pos, neg, x, deltax):
    """Modelica.Media.Air.MoistAir.Utilities.spliceFunction (LocalPipeFlowHeatTransfer's laminar-turbulent blend)."""
    s1 = x / deltax
    if s1 <= -0.999999999:
        y = 0.0
    elif s1 >= 0.999999999:
        y = 1.0
    else:
        y = (math.tanh(math.tan(s1 * math.asin(1.0))) + 1) / 2
    return pos * y + (1 - y) * neg


def local_alpha(Re, Pr, D, Li, pos, lam):
    """LocalPipeFlowHeatTransfer's alpha of one segment: Nus_turb (Gnielinski with the entry term), Nus_lam
    (Hausen-type with Nu_1 = 3.66), spliced at Re - 6150 over 3850; alpha = Nu lambda / D. pos: i - 0.5 for
    vs >= 0, n - i + 0.5 else (1-based i)."""
    Xi = (1.8 * math.log10(max(1e-10, Re)) - 1.5) ** -2
    turb = (Xi / 8) * abs(Re) * Pr / (1 + 12.7 * (Xi / 8) ** 0.5 * (Pr ** (2 / 3) - 1)) * \
        (1 + 1 / 3 * (D / Li / pos) ** (2 / 3))
    nu2 = 1.077 * (abs(Re) * Pr * D / Li / pos) ** (1 / 3)
    lamn = (3.66 ** 3 + 0.7 ** 3 + (nu2 - 0.7) ** 3) ** (1 / 3)
    return splice(turb, lamn, Re - 6150, 3850) * lam / D




