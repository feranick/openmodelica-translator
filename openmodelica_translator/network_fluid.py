"""network_fluid.py — Modelica.Fluid circuit resolution, cfd-translator chaining, NPSH curves, and loop topology.

Extracted from ``network.py`` (re-exported there for backward compatibility): handles ``cfdt``, ``npsh_cfdt``,
and ``onset_cfdt`` parameter resolution, resistance medium rescaling, connected ``mfluid`` circuit validation
(``_fluid_sets``), and Tarjan bridge detection for constant-density liquid closed loops (``_closed_loops``,
``_cycle_edges``).
"""
from __future__ import annotations

import math

from . import catalog as C
from .units import UnitError, to_si

FL_VOLUMES = ("fl_dynamic_pipe", "fl_volume")


def _npsh_curve(params, where, net):
    """params['_npsh_curve'] = [[V, NPSH3, upper bound?], ...] from npsh_required and npsh3_below (FL17)."""
    from .npsh import NpshError, merge_curve
    known, below = params.get("npsh_required"), params.get("npsh3_below")
    if not known and not below:
        return
    plain = [x for x in (known, below) if x and len(x) == 1 and x[0][0] == 0.0]
    if plain and known and below:
        net.errors.append(f"{where}: npsh_required and npsh3_below together need flows ([[V_flow, m], ...]): a plain "
                          f"number applies at every flow")
        return
    try:
        params["_npsh_curve"] = merge_curve(known, below)
    except NpshError as exc:
        net.errors.append(f"{where}: {exc}")


def _onset_from_cfdt(spec, where, net, name):
    """The "onset_cfdt" key of fl_pump (FL17, FL18): eye_dip (the mean dip), pulse_amplitude (from min_f/max_f, or
    the raw min/max: an upper bound, flagged), onset_N, onset_V_flow from a cfd-translator free-flow run; given values
    win. Returns (spec, (where from, amplitude raw?) or None)."""
    from .npsh import NpshError, onset_from_cfdt
    spec = dict(spec)
    raw = spec.pop("onset_cfdt")
    try:
        r = onset_from_cfdt(raw, f"{where}.onset_cfdt")
    except NpshError as exc:
        net.errors.append(str(exc))
        return spec, None
    vals = {"eye_dip": r["eye_dip"], "pulse_amplitude": r["pulse_amplitude"], "onset_N": r["rpm"] * 2 * math.pi / 60}
    if r["V_flow"]:
        vals["onset_V_flow"] = r["V_flow"]
    taken = [k for k in vals if k not in spec]
    net.inputs[f"{name}.onset_cfdt"] = dict(r["record"], parameters=taken)
    for k in taken:
        spec[k] = vals[k]
    if not taken:
        return spec, None
    return spec, (f"cfd-translator free_flow ({r['record']['result']})", r["raw"] and "pulse_amplitude" in taken)


def _npsh_from_cfdt(spec, where, net, name):
    """The "npsh_cfdt" key of fl_pump (FL16, FL17): npsh_required (NPSH3 per flow) and npsh3_below (sweeps without a
    3 % drop: their lowest NPSH, an upper bound) from cfd-translator cavitation sweeps, moved to N_nominal; a given
    npsh_required or npsh3_below wins over its part. Returns (spec, where the values came from)."""
    from .npsh import NpshError, from_cfdt
    spec = dict(spec)
    raw = spec.pop("npsh_cfdt")
    N0 = None
    if spec.get("N_nominal") is not None:
        try:
            N0 = spec["N_nominal"] if isinstance(spec["N_nominal"], (int, float)) else \
                to_si(spec["N_nominal"], "rad/s", where=f"{where}.N_nominal")[0]
        except UnitError as exc:
            net.errors.append(str(exc))
            return spec, None
    try:
        r = from_cfdt(raw, f"{where}.npsh_cfdt", N0)
    except NpshError as exc:
        net.errors.append(str(exc))
        return spec, None
    taken = [k for k, v in (("npsh_required", r["known"]), ("npsh3_below", r["below"])) if v and k not in spec]
    net.inputs[f"{name}.npsh_cfdt"] = dict(r["record"], parameters=taken)
    for k in taken:
        spec[k] = r["known"] if k == "npsh_required" else r["below"]
    n = len(r["record"]["sweeps"])
    return spec, f"cfd-translator NPSH3 ({n} sweep(s), {len(r['below'])} an upper bound)" if taken else None


def _from_cfdt(how, spec, where, net, name):
    """The "cfdt" key of fl_pump / fl_pump_shaft / fl_resistance (V5 FL5): values from cfd-translator results for
    the parameters the study does not give (given ones win), each recorded in net.inputs. Returns (spec with them,
    what the circuit's medium will rescale: {rho, mu, a, b} for a resistance)."""
    from .chains import ChainError, cfdt_pump, cfdt_resistance
    w = f"{where}.cfdt"
    spec = dict(spec)
    raw = spec.pop("cfdt")
    try:
        if how == "pump":
            N0 = None
            if "N_nominal" in spec:
                try:
                    N0 = to_si(spec["N_nominal"], "rad/s", where=f"{where}.N_nominal")[0]
                except UnitError as exc:
                    net.errors.append(str(exc))
                    return spec, None
            r = cfdt_pump(raw, w, N0)
            take = {"curve": r["curve"], "N_nominal": r["N_nominal"], "rho_power": r["rho_power"]}
            if "eta" not in spec:                  # a given constant efficiency wins over the power curve
                take["power"] = r["power"]
        else:
            r = cfdt_resistance(raw, w)
            take = {"a": r["a"], "b": r["b"]}
    except ChainError as exc:
        net.errors.append(str(exc))
        return spec, None
    taken = sorted(p for p in take if p not in spec)
    for p in taken:
        spec[p] = take[p]
    rec = dict(r["record"], parameters=taken)
    net.inputs[f"{name}.cfdt"] = rec
    if how == "resistance":
        return spec, {"rho": r["rho"], "mu": r["mu"], "a": "a" in taken, "b": "b" in taken and r["b"] > 0,
                      "record": rec}
    return spec, None


def _cfdt_rescale(net, e, d, medium):
    """A resistance from cfd-translator, to the circuit's medium: a (dp ~ rho V^2) x rho/rho_cfdt, b (laminar,
    dp ~ mu V) x mu/mu_cfdt when cfdt.mu was given; a medium omct does not know the constants of: a warning."""
    sc = d["cfdt"]
    rec = sc["record"]
    m = C.fmedium(medium)
    if m["class"] != "liquid_const":
        if sc["a"] or sc["b"]:
            net.warnings.append(f"components.{d['comp']}: a, b from cfd-translator at {sc['rho']:g} kg/m3 are used "
                                f"as they are with {m['name']} (omct knows no constant density for it)")
        rec["scaled"] = "no (medium without constant properties)"
        return
    rho, mu = (995.586, 1.0e-3) if not isinstance(medium, dict) else (medium["rho"], medium.get("eta", 1.0e-3))
    p = d["params"]
    done = {}
    if sc["a"] and abs(rho / sc["rho"] - 1) > 1e-12:
        p["a"] = p["a"] * rho / sc["rho"]
        done["a"] = rho / sc["rho"]
    if sc["b"]:
        if sc["mu"] is not None:
            if abs(mu / sc["mu"] - 1) > 1e-12:
                p["b"] = p["b"] * mu / sc["mu"]
                done["b"] = mu / sc["mu"]
        elif p["b"] > 0:
            rec["b_not_scaled"] = "cfd-translator's results do not give its viscosity: cfdt.mu (Pa.s) scales b"
    rec["scaled"] = done or "no (same density)"
    if done:
        rec["a_used"], rec["b_used"] = p["a"], p["b"]


def _fluid_sets(net, members):
    """Modelica.Fluid's connected sets: one medium each (given on any component, default water), a pressure
    reference, valves for the medium's phase, the closed-loop rule for constant-density liquids (probed on carbonio
    2026-11-19, planning.md V5: a volume on a hydraulic cycle does not build in OpenModelica 1.27.2, except a dynamic
    pipe right after one pump), the system component, and the flags the generator needs (_n_ports, ...)."""
    fl = [e for e, d in net.elems.items() if C.KINDS[d["kind"]].get("domain") == "mfluid"]
    if not fl:
        return
    systems = [e for e in fl if net.elems[e]["kind"] == "fl_system"]
    if len(systems) > 1:
        net.errors.append(f"fl_system: one per study ({', '.join(sorted(systems))})")
    for e in systems:
        if e != "system":
            net.errors.append(f"components.{e}: an fl_system must be named 'system' (Modelica.Fluid's inner system)")
    if "system" in net.elems and net.elems["system"]["kind"] != "fl_system":
        net.errors.append("components.system: with Modelica.Fluid parts the name 'system' is taken by fl_system "
                          "(Modelica.Fluid's inner system): rename it")
    for e in fl:
        d = net.elems[e]
        k = C.KINDS[d["kind"]]
        d["params"]["_n_ports"] = sum(d.get("multi_n", {}).values())
        d["params"]["_opening_connected"] = "opening" in d.get("enabled", ())
        d["params"]["_w_in"] = "w_in" in d.get("enabled", ())
        d["params"]["_heat"] = "heat" in d.get("enabled", ())
        fk = k.get("fluid") or {}
        if fk.get("collector") and fk["collector"][0] in d.get("enabled", ()):     # see modelica.helpers
            d.setdefault("redirect", {})[fk["collector"][0]] = f"omct_{e}_coll.port_b"
        if fk.get("speed_in") and fk["speed_in"][0] in d.get("enabled", ()):
            d.setdefault("redirect", {})[fk["speed_in"][0]] = f"omct_{e}_rpm.u"
        if d["kind"] == "fl_dynamic_pipe" and d["params"].get("heat_transfer") not in (None, "ideal") \
                and not d["params"]["_heat"]:
            net.warnings.append(f"components.{e}: heat_transfer is set but heat is not connected (adiabatic)")
        if (k.get("fluid") or {}).get("speed_in") and "N" in d["params"] and d["params"].get("N") is not None \
                and d["params"]["_w_in"]:
            net.errors.append(f"components.{e}: give the speed as N or through w_in, not both")
        if d["kind"] in ("fl_valve", "fl_valve_gas", "fl_valve_linear") and d["params"]["_opening_connected"] \
                and "opening" in (net.comps.get(e, {}).get("given") or set()):
            net.errors.append(f"components.{e}: opening is given and its input connected: one of the two")
        if d["kind"] in ("fl_valve", "fl_valve_gas"):
            given = [x for x in ("Kv", "Cv", "Av") if d["params"].get(x) is not None]
            if len(given) > 1:
                net.errors.append(f"components.{e}: size it by one of Kv, Cv, Av ({', '.join(given)} given)")
        if d["kind"] in ("fl_pump", "fl_pump_shaft") and d["params"].get("checkValve") \
                and not float(d["params"].get("V") or 0) > 0:
            net.errors.append(f"components.{e}: a pump with checkValve needs a volume V > 0 (e.g. 0.001 m3): with "
                              f"V = 0 and the valve closed its enthalpy has no equation (OpenModelica stops with a "
                              f"division by the zero flow)")
        given_c = net.comps.get(d["comp"], {}).get("given") or set()
        if d["kind"] in ("fl_pump", "fl_pump_shaft") and "eta" in given_c and "power" in given_c:
            net.errors.append(f"components.{e}: give eta (constant) or power (a curve), not both")
        if d["kind"] in ("fl_pump", "fl_pump_shaft") and d["params"].get("power") is not None \
                and len(d["params"]["power"]) < 2:
            net.errors.append(f"components.{e}.power: at least 2 points [[V_flow, W], ...]")
        if d["kind"] in ("fl_pump", "fl_pump_shaft") and d["params"].get("curve") is not None:
            pts = d["params"]["curve"]
            if len(pts) < 2:
                net.errors.append(f"components.{e}.curve: at least 2 points [[V_flow, head], ...]")
            elif any(b[1] >= a[1] for a, b in zip(pts, pts[1:])):
                net.errors.append(f"components.{e}.curve: head must fall as the flow rises")
    # the connected sets (islands of mfluid ports)
    seen = set()
    for ports in members.values():
        if C.domain_of(net.port_type(next(iter(ports)))) != "mfluid":
            continue
        elems = sorted({x.split(".")[0] for x in ports})
        seen |= set(elems)
        label = ", ".join(sorted({net.elems[x]["comp"] for x in elems})[:6])
        given = {}
        for x in elems:
            mv = net.elems[x]["params"].get("medium")
            if mv is not None:
                given.setdefault(repr(mv), (mv, []))[1].append(net.elems[x]["comp"])
        if len(given) > 1:
            desc = "; ".join(f"{m} ({', '.join(sorted(c)[:4])})" for m, (_, c) in given.items())
            net.errors.append(f"the fluid circuit of {label} mixes media ({desc}): one medium per connected circuit")
            continue
        medium = next(iter(given.values()))[0] if given else "water"
        for x in elems:
            net.elems[x]["params"]["medium"] = medium
            if net.elems[x].get("cfdt"):
                _cfdt_rescale(net, x, net.elems[x], medium)
        liquid = C.is_liquid(medium)
        kinds = {net.elems[x]["kind"] for x in elems}
        if not any((C.KINDS[kk].get("fluid") or {}).get("pressure_ref") for kk in kinds) and \
                not (not liquid and "fl_volume" in kinds):
            net.errors.append(f"the fluid circuit of {label} has nothing that sets its pressure: add an fl_boundary "
                              f"or an fl_tank (a gas: also an fl_volume)")
        for x in elems:
            fk = C.KINDS[net.elems[x]["kind"]].get("fluid") or {}
            if fk.get("liquid_only") and not liquid:
                net.errors.append(f"components.{net.elems[x]['comp']}: fl_valve is for liquids; with {medium} use "
                                  f"fl_valve_gas")
            if fk.get("gas_only") and liquid:
                net.errors.append(f"components.{net.elems[x]['comp']}: fl_valve_gas is for gases; with a liquid use "
                                  f"fl_valve")
        if C.fmedium(medium)["class"] == "liquid_const":
            _closed_loops(net, elems, label)
    for e in fl:                                       # parts on no circuit (fl_system) keep the default
        if e not in seen and "medium" in C.KINDS[net.elems[e]["kind"]]["params"]:
            net.elems[e]["params"]["medium"] = net.elems[e]["params"].get("medium") or "water"
    for e in fl:
        d = net.elems[e]
        if d["kind"] == "fl_dynamic_pipe" and int(d["params"].get("nNodes") or 2) < 2 \
                and (d["params"].get("_structure") or "av_vb") == "av_vb":
            # MSL's default modelStructure av_vb has nNodes - 1 flow segments (carbonio 2026-11-19,
            # run_fl11_probe1: 'Type mismatch in equation pipe.pathLengths[1:pipe.n - 1] = ...')
            net.errors.append(f"components.{d['comp']}.nNodes: at least 2 (with one volume MSL's DynamicPipe has no "
                              f"flow segment: OpenModelica does not build it)")


def _closed_loops(net, elems, label):
    """Constant density: a dynamic pipe on a hydraulic cycle whose inlet meets only one pump's outlet gets
    modelStructure av_b, the others MSL's av_vb (volumes on loops were refused before 2026.11.19.20).
    Cycles: an undirected graph of the connection nodes, two-port components as edges, a vessel (tank, volume) as a
    hub joined to each of its ports; boundaries and mass-flow sources cut it (their pressure or flow is set)."""
    adj, edges = {}, []

    def add(u, v, e):
        edges.append((u, v, e))
        adj.setdefault(u, []).append((v, len(edges) - 1))
        adj.setdefault(v, []).append((u, len(edges) - 1))

    for x in elems:
        d = net.elems[x]
        kd = C.KINDS[d["kind"]]
        if (kd.get("fluid") or {}).get("vessel"):
            hub = f"hub:{x}"
            for base in kd.get("multi", {}):
                for j in range(1, d.get("multi_n", {}).get(base, 0) + 1):
                    add(hub, net.node_of[f"{x}.{base}[{j}]"], x)
        elif "port_a" in kd["ports"] and "port_b" in kd["ports"] and kd["ports"]["port_a"] == "mfluid":
            add(net.node_of[f"{x}.port_a"], net.node_of[f"{x}.port_b"], x)
    on_cycle = _cycle_edges(adj, edges)
    by_node = {}
    for ep, nid in net.node_of.items():
        if net.port_type(ep) == "mfluid":
            by_node.setdefault(nid, []).append(ep)
    for x in elems:
        d = net.elems[x]
        if d["kind"] != "fl_dynamic_pipe":
            continue
        # closed loops of a constant-density liquid build since the volumes do not prefer p as a state
        # (modelica.fluid_parts, run_pv_matrix5: fl_volume and a dynamic pipe after a valve on a loop); a dynamic
        # pipe right after one pump keeps av_b (FL2, probed then), the others MSL's av_vb
        cyc = any(edges[i][2] == x for i in on_cycle)
        mates = [ep for ep in by_node.get(net.node_of[f"{x}.port_a"], []) if ep != f"{x}.port_a"]
        after_pump = len(mates) == 1 and mates[0].endswith(".port_b") and \
            net.elems[mates[0].split(".")[0]]["kind"] in ("fl_pump", "fl_pump_shaft")
        d["params"]["_structure"] = "av_b" if (cyc and after_pump) else "av_vb"


def _cycle_edges(adj, edges) -> set:
    """Indices of the edges on a cycle (not bridges; parallel edges are on a cycle), Tarjan's bridges."""
    disc, low, bridges, t = {}, {}, set(), [0]
    for root in adj:
        if root in disc:
            continue
        stack = [(root, None, iter(adj[root]))]
        disc[root] = low[root] = t[0]
        t[0] += 1
        while stack:
            u, pe, it = stack[-1]
            for v, ei in it:
                if ei == pe:
                    continue
                if v not in disc:
                    disc[v] = low[v] = t[0]
                    t[0] += 1
                    stack.append((v, ei, iter(adj[v])))
                    break
                low[u] = min(low[u], disc[v])
            else:
                stack.pop()
                if stack:
                    w = stack[-1][0]
                    low[w] = min(low[w], low[u])
                    if low[u] > disc[w]:
                        bridges.add(pe)
    return {i for i in range(len(edges)) if i not in bridges}
