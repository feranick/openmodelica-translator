"""catalog_fluid.py — Modelica.Fluid (V5) media, modifiers, and component catalog definitions.

Extracted from catalog.py; register(kind, P) registers all fl_* kinds and catalog.py re-exports every symbol.
"""
from __future__ import annotations

# Probed on carbonio (OpenModelica 1.27.2, 2026-11-19; planning.md V5): every value below that is not structural
# changes at run time; values used inside a function or model modifier (pump curves, flow-model and heat-transfer
# data, a valve's constant opening) are "lifted" into top-level parameters omct_<element>_<name>, which the probes
# showed are changeable too. Media are packages: one per connected set (redeclare package Medium).
MF = "Modelica.Fluid."
FMEDIA = {          # name: (MSL package, class): liquid_const = constant density (the closed-loop rule applies)
    "water": ("Modelica.Media.Water.ConstantPropertyLiquidWater", "liquid_const"),
    "glycol47": ("Modelica.Media.Incompressible.Examples.Glycol47", "liquid"),
    "essotherm650": ("Modelica.Media.Incompressible.Examples.Essotherm650", "liquid"),
    "air": ("Modelica.Media.Air.DryAirNasa", "gas"),
    "simple_air": ("Modelica.Media.Air.SimpleAir", "gas"),
}
FMEDIUM_KEYS = {"rho": "d_const", "cp": "cp_const", "eta": "eta_const", "lambda": "lambda_const"}
FMEDIUM_EXTRA = {"p_vapour"}            # omct's own (NPSH, FL16): not a Modelica constant


def fmedium(v) -> dict:
    """{name, msl (the package text), class} of a Modelica.Fluid medium value (an FMEDIA name or a custom liquid
    {rho, cp[, eta, lambda]}: ConstantPropertyLiquidWater with those constants, probe P3)."""
    if isinstance(v, str):
        pkg, cls = FMEDIA[v]
        return {"name": v, "msl": pkg, "class": cls}
    d = dict(v)
    args = ", ".join(f"{FMEDIUM_KEYS[k]}={float(d[k])!r}" for k in sorted(d) if k in FMEDIUM_KEYS)
    if "cp" in d:     # cv_const would stay water's 4184 (carbonio 2026-11-19, fl_heated_tank): incompressible, cv = cp
        args += f", cv_const={float(d['cp'])!r}"
    return {"name": "custom", "msl": f"Modelica.Media.Water.ConstantPropertyLiquidWater({args})",
            "class": "liquid_const"}


def is_liquid(v) -> bool:
    return fmedium(v)["class"].startswith("liquid")


FAB_M = {"port_a": "mfluid", "port_b": "mfluid"}
TWO_VARS = {"m_flow": "kg/s", "dp": "Pa", "p_a": "Pa", "p_b": "Pa"}
TWO_PATHS = {"m_flow": "port_a.m_flow", "dp": [(1.0, "port_a.p"), (-1.0, "port_b.p")], "p_a": "port_a.p",
             "p_b": "port_b.p"}
DYN = {"fixed_initial": "FixedInitial", "steady_state_initial": "SteadyStateInitial",
       "free_initial": "DynamicFreeInitial"}
W_RPM = 60.0 / (2 * 3.141592653589793)          # rad/s -> rev/min (MSL pumps)
PUMP_VARS = {"m_flow": "kg/s", "V_flow": "m3/s", "head": "m", "dp": "Pa", "W": "W", "eta": "1", "w": "rad/s"}
PUMP_PATHS = {"dp": "dp_pump", "W": "W_total", "w": [(1.0 / W_RPM, "N")]}
FL_OUT_UNITS = {("fl_pressure", "p"): "Pa", ("fl_temperature", "T"): "K", ("fl_mass_flow_sensor", "m_flow"): "kg/s",
                ("fl_volume_flow_sensor", "V_flow"): "m3/s", ("fl_relative_pressure", "p_rel"): "Pa"}


def _flow_model(p, e):
    f = p["friction"]
    if f == "detailed":
        return {}, {}
    if f == "turbulent":
        return {"FlowModel": "Modelica.Fluid.Pipes.BaseClasses.FlowModels.TurbulentPipeFlow"}, {}
    cls = {"nominal_laminar": "NominalLaminarFlow", "nominal_turbulent": "NominalTurbulentPipeFlow"}[f]
    return ({"FlowModel": f"Modelica.Fluid.Pipes.BaseClasses.FlowModels.{cls}(dp_nominal=omct_{e}_dp_nominal, "
                          f"m_flow_nominal=omct_{e}_m_flow_nominal)"},
            {"dp_nominal": p["dp_nominal"], "m_flow_nominal": p["m_flow_nominal"]})


def _dyn_pipe(p, e):
    mods, lifted = _flow_model(p, e)
    if p.get("_heat"):
        ht = p["heat_transfer"]
        if ht == "constant":
            mods["HeatTransfer"] = ("Modelica.Fluid.Pipes.BaseClasses.HeatTransfer.ConstantFlowHeatTransfer("
                                    f"alpha0=omct_{e}_alpha)")
            lifted["alpha"] = p["alpha"]
        elif ht == "local":
            mods["HeatTransfer"] = "Modelica.Fluid.Pipes.BaseClasses.HeatTransfer.LocalPipeFlowHeatTransfer"
    if p.get("_structure"):
        mods["modelStructure"] = "Modelica.Fluid.Types.ModelStructure." + p["_structure"]
    return mods, lifted


def _valve(p, e):
    mods, lifted = {}, {}
    given = [k for k in ("Kv", "Cv", "Av") if p.get(k) is not None]
    mods["CvData"] = "Modelica.Fluid.Types.CvTypes." + (given[0] if given else "OpPoint")
    ch = p["characteristic"]
    if ch != "linear":
        fn = {"quadratic": "quadratic", "equal_percentage": "equalPercentage(rangeability=omct_%s_rangeability)" % e}[ch]
        mods["valveCharacteristic"] = "Modelica.Fluid.Valves.BaseClasses.ValveCharacteristics." + fn
        if ch == "equal_percentage":
            lifted["rangeability"] = p["rangeability"]
    if not p.get("_opening_connected"):
        mods["opening"] = f"omct_{e}_opening"
        lifted["opening"] = p["opening"]
    return mods, lifted


def _pump_start(p, v):
    """m_flow_start text for a pump: the medium's (or rho_power's) density x a flow x nParallel."""
    med = p.get("medium")
    rho = p.get("rho_power") or (med["rho"] if isinstance(med, dict) else 1000.0)
    return repr(float(rho * v * (p.get("nParallel") or 1)))


def _pump(p, e):
    pts = p["curve"]
    n = len(pts)
    fn = {2: "linearFlow", 3: "quadraticFlow"}.get(n, "polynomialFlow")
    mods = {"flowCharacteristic": f"Modelica.Fluid.Machines.BaseClasses.PumpCharacteristics.{fn}("
                                  f"V_flow_nominal=omct_{e}_V_curve, head_nominal=omct_{e}_head_curve)",
            "efficiencyCharacteristic": "Modelica.Fluid.Machines.BaseClasses.PumpCharacteristics.constantEfficiency("
                                        f"eta_nominal=omct_{e}_eta)"}
    lifted = {"V_curve": [r[0] for r in pts], "head_curve": [r[1] for r in pts], "eta": p["eta"]}
    if p.get("power") is not None:        # a power curve (FL5): MSL's quadraticPower, eta = dp V / W
        from .chains import quad_points
        pw, _ = quad_points(p["power"])
        mods["use_powerCharacteristic"] = "true"
        mods["powerCharacteristic"] = ("Modelica.Fluid.Machines.BaseClasses.PumpCharacteristics.quadraticPower("
                                       f"V_flow_nominal=omct_{e}_V_power, W_nominal=omct_{e}_W_power)")
        lifted.update({"V_power": [r[0] for r in pw], "W_power": [r[1] for r in pw]})
        del lifted["eta"], mods["efficiencyCharacteristic"]
        if p.get("m_flow_start") is None:
            # MSL's homotopy for the power divides by V_flow_single_init = m_flow_start / rho_nominal / nParallel:
            # 0 by default (system.m_flow_start), so initialisation fails with a division by zero (carbonio
            # 2026-11-19, run_fl5_power_probe1). A start at the power curve's middle flow.
            mods["m_flow_start"] = _pump_start(p, pw[1][0] if pw[1][0] > 0 else max(r[0] for r in pw))
    if float(p.get("V") or 0) > 0:
        # a pump volume stores energy (the system's energyDynamics; MSL's pump default is SteadyState): with
        # SteadyState and no flow (a closed check valve) its enthalpy has no equation and OpenModelica divides by
        # the zero flow (carbonio 2026-11-19, run_fl7_probe2-5); with V > 0 MSL's initial homotopy failed from
        # m_flow_start 0 (run_fl7_probe3), so a start at the curve's middle flow unless given
        mods["energyDynamics"] = "system.energyDynamics"
        if p.get("m_flow_start") is None and "m_flow_start" not in mods:
            v = pts[len(pts) // 2][0]
            mods["m_flow_start"] = _pump_start(p, v if v > 0 else max(r[0] for r in pts))
    if p.get("rho_power") is not None:
        mods["rho_nominal"] = repr(float(p["rho_power"]))
    if p.get("_w_in"):
        mods["use_N_in"] = "true"
    return mods, lifted


def _tank(p, e):
    mods = {}
    n = p.get("_n_ports") or 0
    if p.get("port_diameter") is not None and n:
        mods["portsData"] = "{" + ", ".join(
            f"Modelica.Fluid.Vessels.BaseClasses.VesselPortsData(diameter={p['port_diameter']!r})" for _ in range(n)) + "}"
        mods["use_portsData"] = "true"
    else:
        mods["use_portsData"] = "false"
    return mods, {}


def register(kind, P):
    """Register all Modelica.Fluid (fl_*) kinds using catalog.kind and catalog.P; return shared param blocks."""
    FMED = {"medium": P("1", None, structural=True, type="fmedium", msl=False,
                        doc="one of " + ", ".join(FMEDIA) + ", or a liquid {rho, cp, eta, lambda, p_vapour} (SI; p_vapour "
                            "only for NPSH, default water's); given on one component of a connected set, the others take "
                            "it (default water)")}
    kind("fl_system", MF + "System", {},
         {"p_ambient": P("Pa", 101325.0, gt=0), "T_ambient": P("K", 293.15, gt=0, abs_T=True),
          "g": P("m/s2", 9.80665, min=0), "m_flow_small": P("kg/s", 0.01, gt=0, doc="regularisation of small flows"),
          "dp_small": P("Pa", 1.0, gt=0), "dynamics": P("1", "fixed_initial", type="enum", choices=list(DYN), msl=False,
          structural=True, doc="energy and mass balances: fixed_initial (each storage starts at its T_start, p_start, "
                               "level_start), steady_state_initial, free_initial"),
          "allowFlowReversal": P("1", True, type="bool", structural=True)},
         domain="mfluid",
         mods={"energyDynamics": lambda p: "Modelica.Fluid.Types.Dynamics." + DYN[p["dynamics"]],
               "massDynamics": lambda p: "Modelica.Fluid.Types.Dynamics." + DYN[p["dynamics"]]},
         doc="Modelica.Fluid's system settings; the component must be named 'system' (one per study; omct adds one "
             "with these defaults when absent)")
    kind("fl_boundary", MF + "Sources.Boundary_pT", {"port": "mfluid", "p_in": "in", "T_in": "in"},
         {**FMED, "p": P("Pa", 101325.0, gt=0), "T": P("K", 293.15, gt=0, abs_T=True)},
         multi={"port": ("ports", "nPorts")}, cond_ports={"p_in": "use_p_in", "T_in": "use_T_in"}, domain="mfluid",
         fluid={"pressure_ref": True},
         doc="a reservoir at p and T (inputs p_in [Pa], T_in [K] when connected); its port takes any number of "
             "connections")
    kind("fl_mass_flow", MF + "Sources.MassFlowSource_T", {"port": "mfluid", "m_flow_in": "in", "T_in": "in"},
         {**FMED, "m_flow": P("kg/s", 0.0, doc="into the network"), "T": P("K", 293.15, gt=0, abs_T=True)},
         multi={"port": ("ports", "nPorts")}, cond_ports={"m_flow_in": "use_m_flow_in", "T_in": "use_T_in"},
         domain="mfluid", doc="a prescribed mass flow into the network at T (inputs m_flow_in, T_in when connected)")

    PIPE = {"length": P("m", gt=0), "diameter": P("m", gt=0), "roughness": P("m", 2.5e-5, min=0),
            "height_ab": P("m", 0.0, doc="height of port_b over port_a"),
            "nParallel": P("1", 1.0, gt=0, doc="identical pipes in parallel"),
            "friction": P("1", "detailed", type="enum", structural=True, msl=False,
                          choices=["detailed", "turbulent", "nominal_laminar", "nominal_turbulent"],
                          doc="wall friction: detailed (laminar and turbulent, roughness; MSL's default), turbulent, or "
                              "nominal_* through {dp_nominal, m_flow_nominal}"),
            "dp_nominal": P("Pa", None, gt=0, msl=False), "m_flow_nominal": P("kg/s", None, gt=0, msl=False)}
    kind("fl_pipe", MF + "Pipes.StaticPipe", FAB_M, {**FMED, **PIPE}, TWO_VARS, var_paths=TWO_PATHS, domain="mfluid",
         fluid={"build": _flow_model},
         doc="a pipe without storage: wall friction and static head (height_ab)")

    # a DynamicPipe's length and height_ab are fixed when OpenModelica builds it (carbonio 2026-11-19, run_fl2_generated1:
    # "pipe.length, pipe.height_ab: OpenModelica fixed it when building"): structural here (a StaticPipe's change at run time)
    DPIPE = {**PIPE, "length": P("m", gt=0, structural=True), "height_ab": P("m", 0.0, structural=True,
                                                                             doc="height of port_b over port_a")}
    kind("fl_dynamic_pipe", MF + "Pipes.DynamicPipe", {**FAB_M, "heat": "heat"},
         {**FMED, **DPIPE, "nNodes": P("1", 2, type="int", structural=True, min=1, doc="volumes along the pipe"),
          "heat_transfer": P("1", "ideal", type="enum", structural=True, msl=False, choices=["ideal", "constant", "local"],
                             doc="with heat connected: ideal (wall = fluid temperature), constant {alpha}, local "
                                 "(Dittus-Boelter / laminar from the flow)"),
          "alpha": P("W/(m2.K)", 1000.0, gt=0, msl=False, doc="heat transfer coefficient (heat_transfer constant)"),
          "T_start": P("K", None, gt=0, abs_T=True), "p_a_start": P("Pa", None, gt=0), "p_b_start": P("Pa", None, gt=0)},
         TWO_VARS, var_paths=TWO_PATHS, cond_ports={"heat": "use_HeatTransfer"}, domain="mfluid",
         fluid={"build": _dyn_pipe, "volume": True, "collector": ("heat", "heatPorts", "nNodes")},
         doc="a pipe with nNodes volumes (mass and energy storage); heat: one port joined to every volume's wall "
             "(a ThermalCollector)")
    kind("fl_resistance", MF + "Fittings.GenericResistances.VolumeFlowRate", FAB_M,
         {**FMED, "a": P("Pa.s2/m6", gt=0, doc="dp = a V_flow^2 + b V_flow; a > 0 (MSL 4.0.0 gives m_flow = rho b dp "
                                              "for a = 0, not rho dp / b: for a linear law use fl_valve_linear)"),
          "b": P("Pa.s/m3", 0.0, min=0)},
         {**TWO_VARS, "V_flow": "m3/s"}, var_paths=TWO_PATHS, domain="mfluid", fluid={"cfdt": "resistance"},
         doc="a generic resistance dp = a V_flow|V_flow| + b V_flow (a fitting, a filter, a heat exchanger's side); "
             "\"cfdt\": [cfd-translator results] fits a, b to their total pressure drops")
    kind("fl_orifice", MF + "Fittings.SimpleGenericOrifice", FAB_M,
         {**FMED, "diameter": P("m", gt=0), "zeta": P("1", gt=0, doc="loss factor: dp = zeta rho v^2 / 2")},
         {**TWO_VARS, "V_flow": "m3/s"}, var_paths=TWO_PATHS, domain="mfluid", doc="a loss coefficient on a diameter")

    VALVE = {"Kv": P("1", None, gt=0, doc="metric Kv [m3/h] (a number, as on data sheets)"),
             "Cv": P("1", None, gt=0, doc="US Cv [USG/min]"), "Av": P("m2", None, gt=0),
             "dp_nominal": P("Pa", gt=0, doc="the nominal operating point (sizing without Kv/Cv/Av, regularisation)"),
             "m_flow_nominal": P("kg/s", gt=0),
             "characteristic": P("1", "linear", type="enum", structural=True, msl=False,
                                 choices=["linear", "quadratic", "equal_percentage"]),
             "rangeability": P("1", 20.0, gt=1, msl=False),
             "opening": P("1", 1.0, min=0, max=1, msl=False, doc="constant opening when the opening input is not connected"),
             "checkValve": P("1", False, type="bool", structural=True)}
    kind("fl_valve", MF + "Valves.ValveIncompressible", {**FAB_M, "opening": "in"}, {**FMED, **VALVE},
         {**TWO_VARS, "V_flow": "m3/s"}, var_paths=TWO_PATHS, cond_ports={"opening": None}, domain="mfluid",
         fluid={"build": _valve, "liquid_only": True},
         doc="a valve for liquids (IEC 534): sized by one of Kv, Cv, Av, else by its op point; opening 0-1 (input or "
             "constant)")
    kind("fl_valve_gas", MF + "Valves.ValveCompressible", {**FAB_M, "opening": "in"},
         {**FMED, **VALVE, "p_nominal": P("Pa", gt=0, doc="nominal inlet pressure"),
          "Fxt_full": P("1", 0.5, gt=0, doc="pressure-drop ratio factor at full opening")},
         {**TWO_VARS, "V_flow": "m3/s"}, var_paths=TWO_PATHS, cond_ports={"opening": None}, domain="mfluid",
         fluid={"build": _valve, "gas_only": True}, doc="a valve for gases (IEC 534, choked flow)")
    kind("fl_valve_linear", MF + "Valves.ValveLinear", {**FAB_M, "opening": "in"},
         {**FMED, "dp_nominal": P("Pa", gt=0), "m_flow_nominal": P("kg/s", gt=0),
          "opening": P("1", 1.0, min=0, max=1, msl=False)},
         {**TWO_VARS, "V_flow": "m3/s"}, var_paths=TWO_PATHS, cond_ports={"opening": None}, domain="mfluid",
         fluid={"build": lambda p, e: (({} if p.get("_opening_connected") else {"opening": f"omct_{e}_opening"}),
                                       ({} if p.get("_opening_connected") else {"opening": p["opening"]}))},
         doc="m_flow = m_flow_nominal opening dp / dp_nominal")

    PUMP = {"curve": P("1", type="table", structural=False, msl=False,
                       doc="head curve [[V_flow (m3/s), head (m)], ...] at N_nominal: 2 points linear, 3 quadratic, "
                           "more polynomial; head falling with flow"),
            "N_nominal": P("rad/s", gt=0, doc="speed of the curve (units: '1450 rpm')"),
            "eta": P("1", 0.8, gt=0, max=1, msl=False, doc="constant efficiency (power = rho g V head / eta)"),
            "nParallel": P("1", 1, type="int", structural=True, min=1),
            "V": P("m3", 0.0, min=0, structural=True, doc="volume inside (0: none)"),
            "checkValve": P("1", False, type="bool", structural=True,
                            doc="no reverse flow (needs V > 0: a closed pump keeps its enthalpy only in a volume)"),
            "m_flow_start": P("kg/s", None, doc="start guess of the flow"), "T_start": P("K", None, gt=0, abs_T=True),
            "power": P("1", None, type="table", structural=False, msl=False,
                       doc="shaft power [[V_flow (m3/s), W (W)], ...] at N_nominal: a quadratic by least squares (MSL "
                           "quadraticPower, scaled (N/N_nominal)^3 rho/rho_power); eta = dp V / W; instead of eta"),
            "rho_power": P("kg/m3", None, gt=0, structural=True, msl=False,
                           doc="the density the power curve is for (MSL rho_nominal; default the medium's)")}
    NPSH = {"npsh_required": P("m", None, type="npsh", msl=False,
                               doc="NPSH3 (3 % head drop, m): a number (every flow), or [[V_flow (m3/s), NPSH3 (m)], ...] "
                                   "at N_nominal; with it each run reports the pump's NPSH ratio and status (FL16, FL17)"),
            "npsh3_below": P("m", None, type="npsh", msl=False,
                             doc="NPSH3 known only as an upper bound ('below 2 m at 20 m3/h'): a number or [[V_flow, m], "
                                 "...] at N_nominal; with npsh_required at other flows; a ratio against it is a lower bound"),
            "npsh_flow_exponent": P("1", 2.0, gt=0, msl=False,
                                    doc="NPSH3 above the highest flow given: x (V/V_max)^npsh_flow_exponent (linear between "
                                        "the flows given, held below the lowest; speeds: x (N/N_nominal)^2)"),
            "npsh_margin": P("1", 1.5, gt=1, msl=False,
                             doc="'approaching' below npsh_margin x NPSH3 ('below' under 1 x): inception comes well before "
                                 "the 3 % drop (ANSI/HI 9.6.1 margins 1.1-2.0)"),
            "inlet_diameter": P("m", None, gt=0, msl=False,
                                doc="suction port diameter: adds the velocity head v^2/2g to NPSH available"),
            "eye_dip": P("Pa", None, min=0, msl=False,
                         doc="the MEAN dip: the inlet's mean static pressure less the eye's mean (cfd-translator "
                             "free_flow); the eye's lowest pressure p_in - dip - pulse_amplitude is compared with the "
                             "vapour pressure (cavitation onset) and the air-saturation pressure (air release). A dip "
                             "already measured to the eye's minimum (an 'eye dip below inlet' that runs to the minimum): "
                             "give it with pulse_amplitude 0"),
            "pulse_amplitude": P("Pa", None, min=0, msl=False,
                                 doc="how far the eye's pressure falls below its mean (mean - min per revolution, jitter "
                                     "filtered; the pulse need not be symmetric, so not half peak-to-peak) at onset_N; 0 "
                                     "when eye_dip already runs to the minimum"),
            "onset_jitter": P("Pa", None, min=0, msl=False,
                              doc="onset trips within this of their threshold are flagged 'possibly jitter' (default "
                                  "3000 Pa when pulse_amplitude came from raw, unfiltered cfd-translator extremes, else "
                                  "none)"),
            "onset_N": P("rad/s", None, gt=0, msl=False,
                         doc="the speed eye_dip and pulse_amplitude were found at (default N_nominal); both ~ N^2"),
            "onset_V_flow": P("m3/s", None, gt=0, msl=False,
                              doc="the flow they were found at: a warning when the run leaves it by more than 10 %"),
            "air_saturation_pressure": P("Pa", None, gt=0, msl=False,
                                         doc="the pressure the liquid's dissolved air is saturated at (absolute; default "
                                             "the system's p_ambient: a liquid in contact with air at the free surface)")}
    kind("fl_pump", MF + "Machines.PrescribedPump", {**FAB_M, "w_in": "in"},
         {**FMED, **PUMP, **NPSH, "N": P("rad/s", None, gt=0, msl=False, doc="constant speed (default N_nominal)")},
         PUMP_VARS, var_paths=PUMP_PATHS, cond_ports={"w_in": None}, domain="mfluid",
         mods={"N_nominal": lambda p: p["N_nominal"] * W_RPM,
               "N_const": lambda p: (p["N"] if p.get("N") is not None else p["N_nominal"]) * W_RPM},
         fluid={"build": _pump, "pump": True, "speed_in": ("w_in", "N_in", W_RPM), "cfdt": "pump"},
         doc="a centrifugal pump at a prescribed speed (constant N, or the input w_in [rad/s]); affinity laws off the "
             "nominal speed; \"cfdt\": [cfd-translator pump results] gives curve, N_nominal, power, rho_power; "
             "\"npsh_cfdt\": [cfd-translator cavitation sweep results] gives npsh_required (NPSH3 per flow) and npsh3_below "
             "(sweeps without a 3 % drop: below their lowest NPSH); \"onset_cfdt\": {result: <cfd-translator free_flow "
             "result>, eye_probe, inlet, revolutions (optional)} gives eye_dip (the inlet's static mean less the eye's "
             "mean), pulse_amplitude (the eye's mean less its filtered min_f; raw min without it: an upper bound, "
             "warned), onset_N and onset_V_flow, over the revolutions after the run's averaging start")
    kind("fl_pump_shaft", MF + "Machines.Pump", {**FAB_M, "shaft": "flange_r"}, {**FMED, **PUMP},
         PUMP_VARS, var_paths=PUMP_PATHS, domain="mfluid", mods={"N_nominal": lambda p: p["N_nominal"] * W_RPM},
         fluid={"build": _pump, "pump": True, "cfdt": "pump"},
         doc="a centrifugal pump driven by its shaft (a motor or a speed source): torque = W / w; \"cfdt\" as fl_pump")

    kind("fl_tank", MF + "Vessels.OpenTank", {"port": "mfluid", "heatPort": "heat"},
         {**FMED, "height": P("m", gt=0), "crossArea": P("m2", gt=0), "level_start": P("m", min=0),
          "T_start": P("K", None, gt=0, abs_T=True),
          "port_diameter": P("m", None, gt=0, msl=False, doc="diameter of every port (losses at the ports; none: no "
                                                              "port losses)")},
         {"level": "m", "m": "kg", "V": "m3", "T": "K"}, var_paths={"T": "medium.T"},
         multi={"port": ("ports", "nPorts")}, cond_ports={"heatPort": "use_HeatTransfer"}, domain="mfluid",
         fluid={"build": _tank, "pressure_ref": True, "vessel": True},
         doc="an open tank at the system's p_ambient: level from the mass balance; ports at the bottom")
    kind("fl_volume", MF + "Vessels.ClosedVolume", {"port": "mfluid", "heatPort": "heat"},
         {**FMED, "V": P("m3", gt=0), "p_start": P("Pa", None, gt=0), "T_start": P("K", None, gt=0, abs_T=True)},
         {"p": "Pa", "T": "K", "m": "kg"}, var_paths={"p": "medium.p", "T": "medium.T"},
         multi={"port": ("ports", "nPorts")}, cond_ports={"heatPort": "use_HeatTransfer"}, domain="mfluid",
         text={"use_portsData": "false"}, fluid={"volume": True, "vessel": True},
         doc="a closed volume (ideally mixed); compressible media store mass, liquids only energy")
    kind("fl_pressure", MF + "Sensors.Pressure", {"port": "mfluid", "p": "out"}, FMED, domain="mfluid",
         doc="p = the port's pressure [Pa]")
    kind("fl_temperature", MF + "Sensors.TemperatureTwoPort", {**FAB_M, "T": "out"}, FMED, domain="mfluid",
         doc="T = the temperature of the flow through it [K]")
    kind("fl_mass_flow_sensor", MF + "Sensors.MassFlowRate", {**FAB_M, "m_flow": "out"}, FMED, domain="mfluid",
         doc="m_flow from port_a to port_b [kg/s]")
    kind("fl_volume_flow_sensor", MF + "Sensors.VolumeFlowRate", {**FAB_M, "V_flow": "out"}, FMED, domain="mfluid",
         doc="V_flow from port_a to port_b [m3/s]")
    kind("fl_relative_pressure", MF + "Sensors.RelativePressure", {**FAB_M, "p_rel": "out"}, FMED, domain="mfluid",
         doc="p_rel = port_a.p - port_b.p [Pa]")
    return FMED, PIPE, DPIPE, VALVE, PUMP, NPSH
