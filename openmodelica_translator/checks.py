"""checks.py — post-run verification checks for openmodelica-translator.

Reference trajectory & eigenvalue checks, Modelica.Fluid mass/energy balances, pump NPSH evaluation,
cross-solver verification, user invariants, and tolerance convergence checks.
Re-exported by runner.py for backward compatibility.
"""
from __future__ import annotations

import numpy as np

from .post import CONSTANT_REL

def _same_dim(u1, u2) -> bool:
    from .units import UnitError, parse_unit
    try:
        return parse_unit(u1 or "1")[1] == parse_unit(u2 or "1")[1]
    except UnitError:
        return u1 == u2


def allowed(y, lim, tol) -> float:
    """The allowed error relative to an output's range: lim, or what the solver's relative tolerance allows on
    the output's size (10 tol max|y|): an absolute temperature of 300 K rising by 1 K is only accurate to ~3e-4 K
    at tolerance 1e-6, 3e-4 of its range."""
    y = np.asarray(y, float)
    if y.size == 0:
        return lim
    rng = float(np.max(y) - np.min(y))
    mag = float(np.max(np.abs(y)))
    # constant up to rounding (a range below CONSTANT_REL of its size): judged on its size (post.compare does the
    # same); before, 10 tol mag / rng gave it a limit of 7.7e9 (carbonio 2026-11-19, a pump's constant flow)
    return float(max(lim, 10 * tol * mag / rng)) if rng > CONSTANT_REL * mag else lim


def _reference(out, study, tr, t, vals, tol):
    """The reference implementation on the same (non-event) time points."""
    from .post import compare, not_events
    from .ref import RefError

    r = tr.ref
    if r is None or not r.exact:
        out["checks"]["reference"] = {"ok": True, "covered": False,
                                      "why": "nonlinear: " + "; ".join(r.not_exact) if r is not None else "escape hatch"}
        return
    m = not_events(t)
    tarr = np.asarray(t, float)
    for b in r.breaks(float(tarr[0]), float(tarr[-1]), ends=True):     # where sources step: either side is right
        m &= np.abs(tarr - b) > 1e-9 * max(1.0, abs(b))
    idx = np.nonzero(m)[0]
    if idx.size > 1000:                      # at most 1000 points: the reference's cost grows with them
        keep = np.unique(np.linspace(0, idx.size - 1, 1000).round().astype(int))
        m = np.zeros_like(m)
        m[idx[keep]] = True
    tt = tarr[m]
    try:
        rv = r.simulate(tt, t0=float(tarr[0]))
    except (RefError, ValueError, np.linalg.LinAlgError) as exc:
        out["checks"]["reference"] = {"ok": True, "covered": False, "why": f"reference failed: {exc}"}
        return
    lim = max(1e-4, 100 * tol)
    errs, lims, ok = {}, {}, True
    ys, skipped = {}, []
    for oname, (terms, _) in tr.outputs.items():
        if any(path not in rv for _, path in terms):   # the Fluid reference has no temperatures (FL4)
            skipped.append(oname)
            continue
        y = None
        for c, path in terms:
            y = c * rv[path] if y is None else y + c * rv[path]
        ys[oname] = np.asarray(y, float)
    if not ys and tr.outputs:
        out["checks"]["reference"] = {"ok": True, "covered": False,
                                      "why": "the reference computes none of the outputs (" + ", ".join(skipped) + ")"}
        return
    # an output that is zero up to rounding (Q of a resistive load) is judged on 1e-9 of the largest output of
    # the same unit (or of all outputs)
    units = {o: u for o, (_, u) in tr.outputs.items() if o in ys}
    big = {}
    for o, y in ys.items():
        big[units[o]] = max(big.get(units[o], 0.0), float(np.max(np.abs(y))) if y.size else 0.0)
    allbig = max(big.values()) if big else 0.0
    for oname, y in ys.items():
        fl = 1e-9 * max(v for u, v in big.items() if _same_dim(u, units[oname])) if any(
            _same_dim(u, units[oname]) for u in big) else 1e-9 * allbig
        errs[oname] = compare(vals[oname][m], y, floor=fl)
        lims[oname] = allowed(y, lim, tol)
        ok = ok and errs[oname] <= lims[oname]
    worst = max(errs.values()) if errs else 0.0
    out["checks"]["reference"] = {"ok": ok, "covered": True, "max_error_rel": worst, "tol": lim,
                                  "per_output": errs, "tol_per_output": lims}
    if getattr(r, "fluid", False):
        out["checks"]["reference"]["solver"] = "fluidref (Modelica.Fluid liquids)"
    if skipped:
        out["checks"]["reference"]["not_compared"] = skipped


def _ref_eigen(out, tr):
    r = tr.ref
    if getattr(r, "fluid", False):
        out["checks"]["reference"] = {"ok": True, "covered": False,
                                      "why": "Modelica.Fluid: the reference does not linearise"}
        return
    if r is None or not r.exact or getattr(r, "events", None):
        out["checks"]["reference"] = {"ok": True, "covered": False,
                                      "why": "piecewise-linear elements (the linearisation depends on their mode)"
                                      if r is not None and getattr(r, "events", None) else "nonlinear or escape hatch"}
        return
    om = [complex(*e) for e in out["linearization"]["eigenvalues"]]
    rf = list(r.eigenvalues())
    if len(om) != len(rf):
        out["checks"]["reference"] = {"ok": False, "covered": True,
                                      "why": f"{len(om)} eigenvalues from OpenModelica, {len(rf)} from the reference"}
        return
    scale = max([abs(x) for x in rf] + [1.0])
    worst, left = 0.0, list(rf)
    for lam in om:
        j = int(np.argmin([abs(lam - x) for x in left]))
        worst = max(worst, abs(lam - left.pop(j)) / scale)
    out["checks"]["reference"] = {"ok": worst <= 1e-5, "covered": True, "max_eigenvalue_error_rel": worst, "tol": 1e-5}



# OpenModelica's notes on MSL's own code (every Modelica.Fluid pump, alias sets, tearing hints): model_info.notes
OM_NOTES = ("delta_head_init", "V_flow_single_init * 1.1", "alias variables with redundant start",
            "__OpenModelica_tearingSelect", "attribute stateSelect=StateSelect.prefer")
FL_STORAGE = {"fl_tank": "m", "fl_volume": "m"}


def fluid_mass_paths(tr) -> list:
    t = fluid_mass_terms(tr)
    return [] if t is None else [p for _, p in t[0]] + t[1]


def fluid_mass_terms(tr):
    from . import catalog as C
    net = tr.net
    if net is None:
        return None
    flows, store = [], []
    for e, d in sorted(net.elems.items()):
        k = d["kind"]
        if C.KINDS[k].get("domain") != "mfluid":
            continue
        if k in ("fl_boundary", "fl_mass_flow"):
            for j in range(1, d.get("multi_n", {}).get("port", 0) + 1):
                flows.append((-1.0, f"{e}.ports[{j}].m_flow"))       # into the network
        elif k in FL_STORAGE:
            store.append(f"{e}.{FL_STORAGE[k]}")
        elif k == "fl_dynamic_pipe":
            store += [f"{e}.ms[{i}]" for i in range(1, int(d["params"]["nNodes"]) + 1)]
        elif k in ("fl_pump", "fl_pump_shaft") and float(d["params"].get("V") or 0) > 0:
            store.append(f"{e}.m")                  # PartialLumpedVolume's m (FL7)
    return (flows, store) if flows or store else None


MASS_FLOOR = 1e-6
ENERGY_FLOOR = 1e-5
FL_LUMPED = ("fl_tank", "fl_volume", "fl_pump", "fl_pump_shaft")        # PartialLumpedVolume: U, Qb_flow, Wb_flow


def fluid_energy_terms(tr):
    """The Modelica.Fluid energy balance (FL8): d/dt sum(U) = sum(H into the network at boundaries and sources)
    + sum(Qb + Wb of every storage) (MSL: der(U) = Hb_flow + Qb_flow + Wb_flow; static parts are isenthalpic).
    Returns ({boundary port: (its m_flow, h_outflow, [(m_flow, h_outflow) of the other ports at its node])},
    [paths of Qb, Wb], [paths of U]) or None."""
    from . import catalog as C
    net = tr.net
    if net is None:
        return None
    at_node = {}
    for ep, nid in net.node_of.items():
        if net.port_type(ep) == "mfluid":
            at_node.setdefault(nid, []).append(ep)
    bnd, src, store = {}, [], []
    for e, d in sorted(net.elems.items()):
        k = d["kind"]
        if C.KINDS[k].get("domain") != "mfluid":
            continue
        if k in ("fl_boundary", "fl_mass_flow"):
            for j in range(1, d.get("multi_n", {}).get("port", 0) + 1):
                ep = f"{e}.port[{j}]"
                mp = net.mpath(ep)
                others = [(net.mpath(x) + ".m_flow", net.mpath(x) + ".h_outflow")
                          for x in sorted(at_node.get(net.node_of[ep], [])) if x != ep]
                bnd[mp] = (mp + ".m_flow", mp + ".h_outflow", others)
        elif k in FL_LUMPED:
            src += [f"{e}.Qb_flow", f"{e}.Wb_flow"]
            store.append(f"{e}.U")
            if k in ("fl_tank", "fl_volume"):
                # PartialLumpedVessel: Hb_flow = sum(ports_H_flow) + sum(ports_E_flow), the kinetic (and port height)
                # energy at its ports, which the static parts do not carry (carbonio bench_20261119_203924:
                # 1.4e-3 off in fl_loop_reference without it, ~ m v^2/2 at the 50 mm ports)
                src += [f"{e}.ports_E_flow[{j}]" for j in range(1, d.get("multi_n", {}).get("port", 0) + 1)]
        elif k == "fl_dynamic_pipe":
            n = int(d["params"]["nNodes"])
            src += [f"{e}.Qb_flows[{i}]" for i in range(1, n + 1)] + [f"{e}.Wb_flows[{i}]" for i in range(1, n + 1)]
            store += [f"{e}.Us[{i}]" for i in range(1, n + 1)]
        elif k == "fl_pipe" and float(d["params"].get("height_ab") or 0.0) != 0.0:
            # StaticPipe: h_outflow(b) = inStream(a) - g height_ab: the rise takes Wb_flow = -m_flow g height_ab
            # (carbonio run_fl14_probe2 e1_static: 1.6e-5 off without it, a 1 m rise)
            sysp = next((x["params"] for x in net.elems.values() if x["kind"] == "fl_system"), {})
            src.append((-float(sysp.get("g", 9.80665)) * float(d["params"]["height_ab"]), f"{e}.port_a.m_flow"))
    return (bnd, src, store) if bnd or store else None


def fluid_energy_paths(tr) -> list:
    t = fluid_energy_terms(tr)
    if t is None:
        return []
    bnd, src, store = t
    out = []
    for m, h, others in bnd.values():
        out += [m, h] + [p for mh in others for p in mh]
    return sorted(set(out + [p[1] if isinstance(p, tuple) else p for p in src] + store))


def boundary_enthalpy_in(m_b, h_b, others):
    """Enthalpy flow into the network through a boundary port (m_b into the boundary): -m_b h_b when it delivers,
    -m_b inStream(h_b) when it receives: the other ports' outflowing enthalpy mixed by their outflows (Modelica's
    stream connectors; with one other port, exactly its h_outflow)."""
    m_b, h_b = np.asarray(m_b, float), np.asarray(h_b, float)
    if len(others) == 1:
        h_in = np.asarray(others[0][1], float)
    else:
        w = sum(np.maximum(-np.asarray(m, float), 0.0) for m, _ in others)
        num = sum(np.maximum(-np.asarray(m, float), 0.0) * np.asarray(h, float) for m, h in others)
        mean = sum(np.asarray(h, float) for _, h in others) / max(len(others), 1)
        h_in = np.where(w > 0, num / np.where(w > 0, w, 1.0), mean)
    return -m_b * np.where(m_b < 0, h_b, h_in)


def _fluid_energy(out, tr, r, tol=1e-6):
    """Modelica.Fluid energy balance (FL8, probed on carbonio run_fl8_probe3): the change of the stored internal
    energy (tanks, volumes, pump volumes, dynamic pipes) against the enthalpy the boundaries and sources put in
    plus the heat and work every storage takes (Qb_flow, Wb_flow: heat ports, pump power), trapezoid with its
    Richardson error, relative to the energy throughput; allowed as the mass balance."""
    t = fluid_energy_terms(tr)
    if t is None:
        out["checks"]["fluid_energy"] = {"ok": True, "covered": False, "why": "no Modelica.Fluid boundaries or storages"}
        return
    bnd, src, store = t
    try:
        tt = np.asarray(r.time, float)
        parts = []
        for m, h, others in bnd.values():
            if not others:
                continue
            H = boundary_enthalpy_in(r.series(m), r.series(h), [(r.series(a), r.series(b)) for a, b in others])
            parts.append(H)
        for p in src:                       # a path, or (coefficient, path)
            c, p = p if isinstance(p, tuple) else (1.0, p)
            parts.append(c * np.asarray(r.series(p), float))
        U = sum(np.asarray(r.series(p), float) for p in store) if store else np.zeros_like(tt)
        dU = sum(abs(float(np.asarray(r.series(p), float)[-1] - np.asarray(r.series(p), float)[0])) for p in store)
    except KeyError as exc:
        out["checks"]["fluid_energy"] = {"ok": True, "covered": False, "why": f"{exc} not recorded"}
        return
    q = sum(parts) if parts else np.zeros_like(tt)
    inflow, est = _trapezoid_richardson(tt, q)
    through = _trapezoid_richardson(tt, sum(np.abs(x) for x in parts))[0] if parts else 0.0
    change = float(U[-1] - U[0])
    scale = max(through, dU, abs(change), float(np.max(np.abs(U))) * 1e-9 if np.size(U) else 0.0, 1e-300)
    err = abs(change - inflow) / scale
    # U is a state of its own (mass follows the levels algebraically): the integrator's global error, ~100 x its
    # tolerance (fl_drain_torricelli: 1.35e-6 at tolerance 1e-8)
    lim = max(ENERGY_FLOOR, 100 * tol, 10 * est / scale)
    out["checks"]["fluid_energy"] = {"ok": err <= lim, "covered": True, "error_rel": err, "tol": lim,
                                     "stored_change_J": change, "inflow_J": inflow, "throughput_J": through}


def _npsh_paths(tr) -> list:
    if tr.net is None:
        return []
    from .npsh import paths
    return paths(tr.net)


def _npsh(out, tr, t, series):
    """The pumps' NPSH (FL16, FL17): out['npsh'][pump] with its status against NPSH3 ('below', 'approaching' under
    npsh_margin x, 'unresolved' against an upper bound, 'ok') and the eye's onset, warnings for each; not a check (the
    run's reliability does not change: cavitation and air release are findings, not numerical errors)."""
    if tr.net is None:
        return
    from .npsh import evaluate, pumps
    if not pumps(tr.net):
        return
    blocks, warns = evaluate(tr.net, np.asarray(t, float), series)
    if blocks:
        out["npsh"] = blocks
    out.setdefault("warnings", []).extend(warns)


def _trapezoid_richardson(t, y):
    """(trapezoid integral of y over t, its error estimate |I_h - I_2h| / 3 from every other point; the coarse grid
    keeps the last point)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if t.size < 2:
        return 0.0, 0.0
    full = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))
    idx = list(range(0, t.size, 2))
    if idx[-1] != t.size - 1:
        idx.append(t.size - 1)
    tc, yc = t[idx], y[idx]
    coarse = float(np.sum(0.5 * (yc[1:] + yc[:-1]) * np.diff(tc)))
    return full, abs(full - coarse) / 3.0


def _fluid_mass(out, tr, r, tol=1e-6):
    """Modelica.Fluid mass balance: what the boundaries put in (trapezoid) = the change of the stored mass (tanks,
    volumes, dynamic pipes), relative to the throughput; allowed: 10 x the trapezoid's own error (Richardson), at
    least 10 x the solver tolerance (FL3, 2026-11-19)."""
    t = fluid_mass_terms(tr)
    if t is None:
        out["checks"]["mass"] = {"ok": True, "covered": False, "why": "no Modelica.Fluid boundaries or storages"}
        return
    flows, store = t
    try:
        tt = np.asarray(r.time, float)
        q = sum(c * np.asarray(r.series(p), float) for c, p in flows) if flows else np.zeros_like(tt)
        m = sum(np.asarray(r.series(p), float) for p in store) if store else np.zeros_like(tt)
    except KeyError as exc:
        out["checks"]["mass"] = {"ok": True, "covered": False, "why": f"{exc} not recorded"}
        return
    inflow, est = _trapezoid_richardson(tt, q)
    flows_abs = sum(np.abs(np.asarray(r.series(p), float)) for _, p in flows) if flows else np.zeros_like(tt)
    through = _trapezoid_richardson(tt, flows_abs)[0]
    dm = float(m[-1] - m[0])
    mmax = float(np.max(np.abs(m))) if np.size(m) else 0.0
    scale = max(through, abs(dm), mmax * 1e-9, 1e-300)
    err = abs(dm - inflow) / scale
    # the stored mass is the integrator's (volumes whose density follows T, FL14): its error, 10 tol of it, counts
    # too (a closed loop has no throughput: carbonio run_fl14_probe1 g4_loop, 3.5e-4 kg of 1050 kg at 1e-6)
    lim = max(MASS_FLOOR, 10 * tol, 10 * est / scale, 10 * tol * mmax / scale)
    out["checks"]["mass"] = {"ok": err <= lim, "covered": True, "error_rel": err, "tol": lim, "stored_change_kg": dm,
                             "inflow_kg": inflow, "throughput_kg": through}


def _cross_solver(out, b, folder, overrides, tr, r, vals, t0, t1, n, tol, method, filt, timeout, cancel):
    """Custom models have no reference implementation: the same model run again with the other integrator (IDA
    for DASSL and back) at tolerance/10, compared like the reference. It catches numerical trouble (a wrong
    step, a missed event, a drifting constraint), not modelling errors (invariants do that)."""
    from . import simrun
    from .matfile import Result
    from .post import combine, compare, not_events

    other = "ida" if method == "dassl" else "dassl"
    sim = simrun.simulate(b["dir"], folder, overrides, start=t0, stop=t1, intervals=n, tolerance=tol / 10,
                          method=other, variable_filter=filt, timeout=timeout, cancel=cancel, tag="_cross")
    if not sim["ok"]:
        out["checks"]["cross_solver"] = {"ok": True, "covered": False, "solver": other,
                                         "why": f"the run with {other} failed: " + "; ".join(sim["errors"])[:500]}
        return
    r2 = Result(sim["result"])
    m1, m2 = not_events(r.time), not_events(r2.time)
    lim = max(1e-4, 100 * tol)
    errs, lims, ok = {}, {}, True
    big = max((float(np.max(np.abs(v))) for v in vals.values() if np.size(v)), default=0.0)
    for oname, (terms, _) in tr.outputs.items():
        y2 = combine(r2, terms)
        yi = np.interp(r.time[m1], r2.time[m2], y2[m2])
        y1 = vals[oname][m1]
        errs[oname] = compare(y1, yi, floor=1e-9 * big)
        lims[oname] = allowed(yi, lim, tol)
        ok = ok and errs[oname] <= lims[oname]
    out["checks"]["cross_solver"] = {"ok": ok, "covered": True, "solver": other, "tolerance": tol / 10,
                                     "max_error_rel": max(errs.values(), default=0.0), "tol": lim,
                                     "per_output": errs, "tol_per_output": lims,
                                     "note": "the same equations with another integrator: numerical errors only"}


def _invariants(out, study, t, vals, units):
    """invariants: [{signal, kind: zero | constant, abs (with the output's unit) | rel}]: what the model writer
    knows must hold (a balance error stays 0, a total stays constant)."""
    from .units import to_si
    per, ok = {}, True
    for i, inv in enumerate(study["invariants"]):
        y = np.asarray(vals[inv["signal"]], float)
        u = units.get(inv["signal"]) or "1"
        name = inv.get("name") or f"{inv['signal']}_{inv['kind']}"
        if inv["kind"] == "zero":
            got, lim = float(np.max(np.abs(y))), float(to_si(inv["abs"], u)[0])
            rec = {"max_abs": got, "abs": lim}
        else:
            got = float(np.max(y) - np.min(y))
            if "abs" in inv:
                lim = float(to_si(inv["abs"], u)[0])
                rec = {"change": got, "abs": lim}
            else:
                lim = float(inv["rel"]) * max(float(np.max(np.abs(y))), 1e-300)
                rec = {"change": got, "change_rel": got / max(float(np.max(np.abs(y))), 1e-300), "rel": inv["rel"]}
        rec["ok"] = got <= lim
        if not rec["ok"]:
            k = int(np.argmax(np.abs(y) if inv["kind"] == "zero" else np.abs(y - y[0])))
            rec["worst_at_s"] = float(t[k])
        per[name] = rec
        ok = ok and rec["ok"]
    out["checks"]["invariants"] = {"ok": ok, "per_invariant": per}


def converge_abs_tol(study, units) -> dict:
    """converge.abs_tol {output: value (with units)} in SI; {} for converge: true."""
    from .units import to_si
    c = study.get("converge")
    if not isinstance(c, dict):
        return {}
    return {o: float(to_si(v, units.get(o, "1") or "1", where=f"converge.abs_tol.{o}")[0])
            for o, v in (c.get("abs_tol") or {}).items()}


def converge_limit(tol: float) -> float:
    """The converge check's limit relative to an output's range: max(1e-4, 100 x tolerance), the reference check's
    (2026.11.19.2; it was max(1e-6, 100 x tolerance), so physical outputs that changed by 3.5e-5 of their range between
    tolerances 1e-7 and 1e-8 made a study unreliable, while the reference check accepts 1e-4)."""
    return max(1e-4, 100 * tol)


NOISE_SHRINK = 0.3      # an output whose range at tolerance/10 is at most this fraction of its range at tolerance ...
NOISE_CHANGE = 2.0      # ... and whose change is at most this many times that range is solver noise around a constant


def judge_converge(y1, y2, lim, tol, abs_tol=None) -> dict:
    """One output of the converge check: y1 at the tolerance, y2 at tolerance/10 on the same points.
    abs_tol: judged by the largest absolute change. Otherwise by the change relative to the range, except an output
    that is constant by design (a balance total, an energy error): its range is solver noise, shrinking with the
    tolerance, and dividing by it made any change look huge (2026-10-23): reported as noise, not judged."""
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    if y1.size == 0:
        return {"ok": True, "change_rel": 0.0, "tol": lim}
    d = float(np.max(np.abs(y1 - y2)))
    if abs_tol is not None:
        return {"ok": d <= abs_tol, "change_abs": d, "abs_tol": abs_tol}
    r1, r2 = float(np.max(y1) - np.min(y1)), float(np.max(y2) - np.min(y2))
    mag = max(float(np.max(np.abs(y1))), float(np.max(np.abs(y2))))
    if mag == 0.0:
        return {"ok": True, "change_rel": 0.0, "tol": lim}
    if r1 > 0 and r2 <= NOISE_SHRINK * r1 and d <= NOISE_CHANGE * r1:
        return {"ok": True, "judged": False, "change_abs": d, "range": r1, "range_tol10": r2,
                "why": "constant up to solver noise (its variation shrinks with the tolerance): not judged; "
                       "converge.abs_tol judges it by an absolute change"}
    rng = r1 or mag
    rel = d / rng
    lt = allowed(y1, lim, tol)
    return {"ok": rel <= lt, "change_rel": rel, "tol": lt}


def _converge(out, b, folder, overrides, tr, r, vals, t0, t1, n, tol, method, filt, timeout, cancel, abs_tol):
    """A second run at tolerance / 10; outputs compared on the first run's non-event points."""
    from . import simrun
    from .matfile import Result
    from .post import combine, not_events

    sim = simrun.simulate(b["dir"], folder, overrides, start=t0, stop=t1, intervals=n, tolerance=tol / 10,
                          method=method, variable_filter=filt, timeout=timeout, cancel=cancel, tag="_converge")
    if not sim["ok"]:
        out["checks"]["converge"] = {"ok": False, "why": "the run at tolerance/10 failed: " + "; ".join(sim["errors"])}
        return
    r2 = Result(sim["result"])
    m1, m2 = not_events(r.time), not_events(r2.time)
    lim = converge_limit(tol)
    per = {}
    for oname, (terms, _) in tr.outputs.items():
        y2 = combine(r2, terms)
        yi = np.interp(r.time[m1], r2.time[m2], y2[m2])
        per[oname] = judge_converge(vals[oname][m1], yi, lim, tol, abs_tol.get(oname))
    ok = all(p["ok"] for p in per.values())
    rels = [p["change_rel"] for p in per.values() if "change_rel" in p]
    out["checks"]["converge"] = {"ok": ok, "tolerance": tol / 10, "max_change_rel": max(rels, default=0.0),
                                 "tol": lim, "per_output": {o: p.get("change_rel", p.get("change_abs"))
                                                            for o, p in per.items()},
                                 "tol_per_output": {o: p.get("tol", p.get("abs_tol")) for o, p in per.items()
                                                    if p.get("judged", True)},
                                 "detail": {o: p for o, p in per.items() if "change_rel" not in p or not p["ok"]}}
    noise = sorted(o for o, p in per.items() if p.get("judged") is False)
    if noise:
        out["checks"]["converge"]["not_judged"] = noise


