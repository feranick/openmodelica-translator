"""runner.py — one study end to end: validate, translate, build (or reuse), run, read, check, write the result.

run_study(name, study, folder, solver, timeout, cancel) -> the result dict, also written atomically to
<folder>/<name>.json. solver: "omc" (OpenModelica) or "ref" (the reference implementation only: linear
networks, no OpenModelica; for tests and machines without it).
Every run: outputs (from the result file), derived quantities, steady values (steady analysis), and the checks:
balance, initialisation, solver, events, every applied value read back, finite outputs, the energy balance,
the reference implementation on the same time points (linear networks; eigenvalues for linearize), and with
converge: true a second run at tolerance / 10. reliable is false when any check fails; expect only sets passed.
A study with a sweep runs every point (sweep.py) and reports a table.
"""
from __future__ import annotations

import copy
import os
import time
import traceback
from pathlib import Path

import numpy as np

from . import __version__
from .checks import (
    ENERGY_FLOOR,
    FL_LUMPED,
    FL_STORAGE,
    MASS_FLOOR,
    NOISE_CHANGE,
    NOISE_SHRINK,
    OM_NOTES,
    _converge,
    _cross_solver,
    _fluid_energy,
    _fluid_mass,
    _invariants,
    _npsh,
    _npsh_paths,
    _ref_eigen,
    _reference,
    _same_dim,
    _trapezoid_richardson,
    allowed,
    boundary_enthalpy_in,
    converge_abs_tol,
    converge_limit,
    fluid_energy_paths,
    fluid_energy_terms,
    fluid_mass_paths,
    fluid_mass_terms,
    judge_converge,
)
from .io_util import json_default as _json
from .io_util import write_json

_REEXPORTS = (
    ENERGY_FLOOR, FL_LUMPED, FL_STORAGE, MASS_FLOOR, NOISE_CHANGE, NOISE_SHRINK,
    _same_dim, _trapezoid_richardson, allowed, boundary_enthalpy_in,
    converge_limit, fluid_energy_terms, fluid_mass_terms, judge_converge,
)


def _atomic(path: Path, data: dict):
    write_json(path, data, indent=1, default=_json, atomic=True)


def execution(procs_requested=None, procs_used=1, limits=None) -> dict:
    kind = os.environ.get("OMCT_EXECUTION") or ("slurm" if os.environ.get("SLURM_JOB_ID") else "local")
    if procs_requested is None:
        procs_requested = int(os.environ.get("OMCT_PROCS_REQUESTED") or os.environ.get("SLURM_CPUS_PER_TASK") or 1)
    return {"executor": kind, "slurm_job": os.environ.get("SLURM_JOB_ID"), "procs_requested": procs_requested,
            "procs_used": procs_used, "mpi": None, "limits": limits or {}}


def _times(an: dict):
    kind = an["kind"]
    t0 = float(an.get("start_time", 0.0))
    if kind == "linearize":
        return t0, float(an.get("at", 0.0)), 1, float(an.get("tolerance", 1e-6)), "dassl"
    t1 = float(an["stop_time"] if kind == "transient" else an["max_time"])
    return t0, t1, int(an.get("intervals", 500)), float(an.get("tolerance", 1e-6)), an.get("method", "dassl")


RETRY_FACTOR = 100.0


INDEPENDENT = ("reference", "cross_solver")


def _only_independent_failed(res: dict) -> str | None:
    """The independent check (reference, or cross_solver for custom models) when it is the only check that
    failed; else None."""
    c = res.get("checks") or {}
    if not res.get("ok") or res.get("sweep") or res.get("solver") == "ref":
        return None
    bad = [k for k, v in c.items() if not v.get("ok", True)]
    if len(bad) == 1 and bad[0] in INDEPENDENT and c[bad[0]].get("covered") and "per_output" in c[bad[0]]:
        return bad[0]
    return None


def _retry_tighter(name, study, folder, solver, timeout, cancel, res) -> dict:
    """A reference check that fails while every other check passes: run once more at tolerance/100. OpenModelica's
    global error at the default tolerance can reach ~1e-4 of an output's range on long runs (the motor heating
    sweeps, 2026-10-26: rotor copper loss 8.5e-5 at 1e-6, 4.5e-6 at 1e-8), right at the check's limit. If the gap
    closes, it was integration error: the tighter run is the result (with a warning). If it does not, the model
    and the reference differ: the first result stays unreliable, with the retry's numbers."""
    key = _only_independent_failed(res)
    if key is None or cancel.exists() or study.get("fit"):     # a fit's final run has had its own retry
        return res
    an = study.get("analysis") or {}
    tol = _times(an)[3]
    tight = tol / RETRY_FACTOR
    if tight < 1e-12:
        return res
    st2 = copy.deepcopy(study)
    st2["analysis"] = dict(an, tolerance=tight)
    sub = folder / "tighter"
    sub.mkdir(parents=True, exist_ok=True)
    try:
        res2 = _run(name, st2, sub, solver, timeout, cancel)
    except Exception as exc:  # noqa: BLE001
        res["checks"][key]["retry"] = {"tolerance": tight, "ok": False, "why": f"the rerun failed: {exc}"}
        return res
    ref1 = res["checks"][key]
    ref2 = (res2.get("checks") or {}).get(key) or {}
    if res2.get("ok") and res2.get("reliable") and ref2.get("ok"):
        ref2["retry"] = {"first_tolerance": tol, "first_max_error_rel": ref1.get("max_error_rel"), "tolerance": tight}
        res2.setdefault("warnings", []).append(
            f"at tolerance {tol:g} OpenModelica differed from the {'reference' if key == 'reference' else 'run with another integrator'} by {ref1.get('max_error_rel'):.2g} of an "
            f"output's range (integration error); these results are from a rerun at tolerance {tight:g}, which agrees "
            f"({ref2.get('max_error_rel'):.2g})")
        return res2
    ref1["retry"] = {"tolerance": tight, "ok": False, "max_error_rel": ref2.get("max_error_rel"),
                     "why": (("the difference does not shrink with the tolerance: the model and the reference differ "
                              "(not integration error)") if key == "reference" else
                             "the two integrators still disagree at tolerance/100: a numerical problem in the model "
                             "(not ordinary integration error)") if ref2.get("covered") else
                            (res2.get("why") or "rerun failed")}
    return res


def run_study(name: str, study: dict, folder, solver: str = "omc", timeout: float = 600, cancel=None) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cancel = Path(cancel) if cancel else folder / "cancel"
    t_start = time.perf_counter()
    try:
        if cancel.exists():
            res = {"ok": False, "state": "cancelled", "why": "cancelled before it started"}
        else:
            res = _run(name, study, folder, solver, timeout, cancel)
            res = _retry_tighter(name, study, folder, solver, timeout, cancel, res)
    except Exception as exc:  # noqa: BLE001
        res = {"ok": False, "why": f"internal error: {type(exc).__name__}: {exc}",
               "trace": traceback.format_exc()[-3000:]}
    res.setdefault("name", name)
    res["translator"] = __version__
    res.setdefault("seconds", {})
    res["seconds"]["total"] = round(time.perf_counter() - t_start, 3)
    used = (res.get("sweep") or {}).get("procs", 1)
    res.setdefault("execution", execution(procs_used=used, limits={
        "timeout_s": timeout, "mem": (study.get("run") or {}).get("mem") or os.environ.get("OMCT_SLURM_MEM"),
        "from_study": sorted((study.get("run") or {}).keys())}))
    if res.get("ok") is False:
        res.setdefault("reliable", False)
        res.setdefault("unreliable_because", [res.get("why", "failed")])
    elif study.get("images"):
        try:
            if res.get("sweep"):
                from .sweep import plot
                res["images"] = plot(folder, res)
            elif res.get("fit"):
                from .fit import plot
                from .render import render
                res["images"] = {**render(folder, res, True), **plot(folder, res)}
            else:
                from .render import render
                res["images"] = render(folder, res, True)
        except Exception as exc:  # noqa: BLE001
            res.setdefault("warnings", []).append(f"pictures failed: {type(exc).__name__}: {exc}")
    _atomic(folder / f"{name}.json", res)
    # a study's time on its build (what a sweep point costs): not a fit's (its final run recorded its own)
    if res.get("ok") and not res.get("sweep") and not study.get("fit") and (res.get("model_info") or {}).get("hash"):
        from .executor import record_study
        record_study(res["model_info"]["hash"], res["seconds"]["total"])
    return res


def _level_si(units):
    from .units import to_si

    def f(d):
        u = units.get(d["signal"], "1") or "1"
        return to_si(d["level"], u, absolute_temperature=(u == "K"))[0]
    return f


def _post(out, study, tr, t, get, units, solver, folder=None):
    """Outputs, derived, steady, energy; get(path) -> series of a Modelica variable. The full output series go to
    <folder>/series.npz (for pictures made later)."""
    from . import energy as E
    from .post import derived, outputs, steady

    an = study["analysis"]
    vals = {}
    for oname, (terms, _) in tr.outputs.items():
        y = None
        for c, path in terms:
            y = c * get(path) if y is None else y + c * get(path)
        vals[oname] = np.asarray(y, float)
    out["outputs"] = outputs(t, vals, units)
    if folder is not None:
        from .render import save_state
        save_state(Path(folder), t, vals, units)
        out["files"]["series"] = str(Path(folder) / "series.npz")
    fin = all(o["finite"] for o in out["outputs"].values())
    out["checks"]["finite"] = {"ok": fin}
    if not fin:
        out["ok"] = False
        out["why"] = "an output is not finite"
        return vals
    if study.get("derived"):
        out["derived"] = derived(t, vals, study["derived"], float(an.get("start_time", 0.0)), _level_si(units))
    if an["kind"] == "steady":
        band = float(an.get("band", 1e-4))
        out["steady"] = {k: steady(t, y, band) for k, y in vals.items()}
        late = [k for k, v in out["steady"].items() if not v["reached"]]
        if late:
            out["warnings"].append(f"not steady by max_time (band {band:g}): {', '.join(late)}; raise analysis.max_time")
    try:
        out["checks"]["energy"] = E.balance(E.plan(tr.net), t, get)
    except KeyError as exc:
        out["checks"]["energy"] = {"ok": True, "covered": False, "why": f"not recorded: {exc}"}
    return vals


def _verdict(out, study):
    from .post import check_expect
    if study.get("expect"):
        out["expect"] = check_expect(out, study["expect"])
        out["passed"] = all(e["passed"] for e in out["expect"])
    out["reliable"] = bool(out["ok"]) and all(c.get("ok", True) for c in out.get("checks", {}).values())
    if not out["reliable"]:
        out["unreliable_because"] = [k for k, c in out.get("checks", {}).items() if not c.get("ok", True)] or \
                                    [out.get("why", "failed")]
    return out


def _run(name, study, folder, solver, timeout, cancel) -> dict:
    from . import energy as E
    from . import modelica as M
    from .format import validate_study

    v = validate_study(study)
    if not v["ok"]:
        return {"ok": False, "why": "invalid study", "errors": v["errors"], "warnings": v["warnings"]}
    warnings = list(v["warnings"])
    if study.get("sweep"):
        from .sweep import run_sweep
        res = run_sweep(name, study, folder, solver, timeout, cancel, run_study)
        res["warnings"] = list(dict.fromkeys(warnings + res.get("warnings", [])))
        if study.get("expect"):
            from .post import check_expect
            res["expect"] = check_expect(res, study["expect"])
            res["passed"] = all(e["passed"] for e in res["expect"])
        return res
    if study.get("fit"):
        from .fit import run_fit
        res = run_fit(name, study, folder, solver, timeout, cancel, run_study)
        res["warnings"] = list(dict.fromkeys(warnings + res.get("warnings", [])))
        return res
    an = study["analysis"]
    seconds = {}
    t = time.perf_counter()
    tr = M.escape_translation(study) if "modelica" in study else M.translate(study, name)
    seconds["translate"] = round(time.perf_counter() - t, 3)
    (folder / "model.mo").write_text(tr.text)
    files = {"model": str(folder / "model.mo")}
    out = {"ok": True, "warnings": warnings, "files": files, "seconds": seconds, "solver": solver,
           "inputs": tr.net.inputs if tr.net is not None else {}, "fixed_initial_values": tr.fixed, "checks": {}}
    units = {k: u for k, (_, u) in tr.outputs.items()}
    if solver == "ref":
        out["_folder"] = str(folder)
        res = _run_ref(study, tr, out, units)
        res.pop("_folder", None)
        return _verdict(res, study)
    from . import omc, simrun
    from .matfile import Result

    b = omc.build(tr, timeout=timeout, cancel=cancel)
    seconds["build"] = b.get("seconds")
    out["model_info"] = {"hash": b.get("hash"), "cache_hit": b.get("cache_hit"), "omc": b.get("omc"),
                         "msl": b.get("msl"), **(b.get("check") or {})}
    notes = [w for w in b.get("warnings", []) if any(x in w for x in OM_NOTES)]
    warnings += [w for w in b.get("warnings", []) if w not in notes]
    if notes:                  # OpenModelica's notes about MSL's own code, not about the study (FL3, 2026-11-19)
        out["model_info"]["notes"] = notes
    if not b.get("ok"):
        out.update({"ok": False, "why": "the model did not build", "errors": b.get("errors", [])})
        out["files"].update(b.get("files", {}))
        return out
    # values the compiled model cannot take at run time (isValueChangeable false in _init.xml): fine when the
    # build has the same value compiled in; otherwise a variant build with these values in its key
    run_overrides = dict(tr.overrides)
    ch = b.get("changeable") or {}
    fixed = sorted(k for k in tr.overrides if ch.get(k) is False)
    if fixed and getattr(tr, "escape", False):
        # a custom model: omct cannot write these values into the text, so they cannot be set at all
        out.update({"ok": False, "why": "values the model cannot take at run time", "errors": [
            f"{k}: OpenModelica fixed it when building (its default is an expression, or it was evaluated): a value "
            f"set at run time is not used. Give it a plain number as default in the model, or set the parameters "
            f"it is computed from" for k in fixed]})
        return out
    if fixed:
        comp = b.get("compiled_values") or {}
        if any(comp.get(k) != tr.overrides[k] for k in fixed):
            b = omc.build(tr, timeout=timeout, cancel=cancel, variant={k: tr.overrides[k] for k in fixed})
            seconds["build_variant"] = b.get("seconds")
            out["model_info"].update({"hash": b.get("hash"), "cache_hit": b.get("cache_hit"), "variant": fixed})
            if not b.get("ok"):
                out.update({"ok": False, "why": "the model did not build", "errors": b.get("errors", [])})
                return out
            comp = b.get("compiled_values") or {}
        still = [k for k in fixed if comp.get(k) != tr.overrides[k]]
        if still:
            out.update({"ok": False, "why": "values the compiled model cannot change",
                        "errors": [f"{k} is fixed in the compiled model at {comp.get(k)!r}, not {tr.overrides[k]!r}"
                                   for k in still]})
            return out
        for k in fixed:
            run_overrides.pop(k)
        warnings.append(f"compiled into the model (OpenModelica cannot change them at run time; another value "
                        f"rebuilds it): {', '.join(fixed)}")
    t0, t1, n, tol, method = _times(an)
    lin = an["kind"] == "linearize"
    pl = E.plan(tr.net)
    filt = None if lin else M.variable_filter(tr, extra=tuple((pl or {}).get("paths", ())) + tuple(fluid_mass_paths(tr)) + tuple(fluid_energy_paths(tr)) + tuple(_npsh_paths(tr)))
    sim = simrun.simulate(b["dir"], folder, run_overrides, start=t0, stop=t1 if not lin else max(t1, t0),
                          intervals=n, tolerance=tol, method=method, variable_filter=filt,
                          timeout=timeout, linearize_at=t1 if lin else None, cancel=cancel)
    seconds["simulate"] = sim["seconds"]
    if sim["ok"] and not lin:
        from .executor import record_run
        record_run(b["dir"], sim["seconds"], n)
    out["files"].update(sim["files"])
    warnings += sim["warnings"]
    out["checks"].update({"balance": {"ok": True, **(b.get("check") or {})},
                          "initialization": {"ok": sim["ok"] or sim["init_homotopy_steps"] is not None,
                                             "homotopy_steps": sim["init_homotopy_steps"]},
                          "solver": {"ok": sim["ok"], **sim["stats"]}})
    if sim["chattering"]:
        out["checks"]["events"] = {"ok": False, "chattering": sim["chattering"]}
    elif sim["stats"]:
        ev = sim["stats"].get("state_events", 0)
        out["checks"]["events"] = {"ok": ev <= 1000, "state_events": ev, "time_events": sim["stats"].get("time_events")}
    if not sim["ok"]:
        out.update({"ok": False, "why": "the simulation failed", "errors": sim["errors"]})
        return out
    if "result" in sim:
        r = Result(sim["result"])
        rb = simrun.read_back(r, tr.overrides)
        out["checks"]["overrides"] = rb
        if not rb["ok"]:
            out["ok"] = False
            out["why"] = "values were not applied as asked"
            out["errors"] = [f"{m['name']}: set {m['set']!r}, the run used {m['got']!r}" for m in rb["mismatch"]] + \
                            [f"{n_} is not in the result file" for n_ in rb["not_recorded"]]
            return out
        if not lin:
            try:
                vals = _post(out, study, tr, r.time, r.series, units, solver, folder)
            except KeyError as exc:
                out.update({"ok": False, "why": f"{exc} is not in the result file"})
                return out
            if not out["ok"]:
                return out
            from .format import cross_checked, has_fluid
            if "modelica" not in study:
                _reference(out, study, tr, r.time, vals, tol)
            if cross_checked(study):        # custom models, Modelica.Fluid the reference does not cover
                _cross_solver(out, b, folder, run_overrides, tr, r, vals, t0, t1, n, tol, method, filt, timeout, cancel)
            if has_fluid(study):
                _fluid_mass(out, tr, r, tol)
                _fluid_energy(out, tr, r, tol)
                _npsh(out, tr, r.time, r.series)
            if study.get("invariants"):
                _invariants(out, study, r.time, vals, units)
            if study.get("converge"):
                _converge(out, b, folder, run_overrides, tr, r, vals, t0, t1, n, tol, method, filt, timeout, cancel,
                          converge_abs_tol(study, units))
    if lin:
        from .linear import analyse, bode_freqs, read
        L = read(sim["linear"])
        out["linearization"] = analyse(L, bode_freqs(an.get("bode")))
        if "modelica" not in study:
            _ref_eigen(out, tr)
    return _verdict(out, study)


def _run_ref(study, tr, out, units) -> dict:
    """The reference implementation alone (no OpenModelica)."""
    r = tr.ref
    if r is None:
        out.update({"ok": False, "why": "the escape hatch needs OpenModelica (no reference)"})
        return out
    if not r.exact:
        out.update({"ok": False, "why": "the reference implementation covers linear networks only: " + "; ".join(r.not_exact)})
        return out
    an = study["analysis"]
    t0, t1, n, tol, method = _times(an)
    out["checks"]["reference_only"] = {"ok": True, "note": "solver ref: no OpenModelica run"}
    if an["kind"] == "linearize" and getattr(r, "fluid", False):
        out.update({"ok": False, "why": "the Modelica.Fluid reference does not linearise: use OpenModelica"})
        return out
    if an["kind"] == "linearize" and r.events:
        out.update({"ok": False, "why": "the reference does not linearise piecewise-linear elements: use OpenModelica"})
        return out
    if an["kind"] == "linearize":
        from .linear import bode_freqs, modes
        ev = r.eigenvalues()
        _, md = modes(np.diag(ev) if len(ev) else np.zeros((0, 0)), [f"mode{i}" for i in range(len(ev))])
        osc = sorted((m_ for m_ in md if m_["kind"] == "oscillatory"), key=lambda m_: m_["f_n_Hz"])
        lin = {"eigenvalues": [[float(x.real), float(x.imag)] for x in ev], "outputs": list(tr.outputs),
               "inputs": sorted(tr.net.free_inputs), "modes": [{k: v for k, v in m_.items() if k != "dominant_states"}
                                                                for m_ in md],
               "natural_frequencies_Hz": [m_["f_n_Hz"] for m_ in osc], "damping_ratios": [m_["zeta"] for m_ in osc],
               "time_constants_s": sorted(m_["tau_s"] for m_ in md if m_["kind"] == "real")}
        dc = {}
        for o, (terms, _) in tr.outputs.items():
            dc[o] = {}
            for i in lin["inputs"]:
                try:
                    g0 = r.freq_response(i, {p: c for c, p in terms}, [0.0])[0]
                    dc[o][i] = float(g0.real) if np.isfinite(g0) and abs(g0) < 1e300 else None
                except (np.linalg.LinAlgError, KeyError):
                    dc[o][i] = None
        lin["dc_gain"] = dc
        fr = bode_freqs(an.get("bode"))
        if fr:
            bode = {}
            for i in lin["inputs"]:
                for o, (terms, _) in tr.outputs.items():
                    g = r.freq_response(i, {p: c for c, p in terms}, fr)
                    bode[f"{i}->{o}"] = {"f_Hz": fr, "gain_dB": [float(20 * np.log10(abs(x))) if abs(x) > 0 else None for x in g],
                                         "phase_deg": [float(x) for x in np.degrees(np.unwrap(np.angle(g)))]}
            lin["bode"] = bode
        out["linearization"] = lin
    else:
        tt = np.linspace(t0, t1, n + 1)
        vals = r.simulate(tt)
        missing = sorted({o for o, (terms, _) in tr.outputs.items() for _, p in terms if p not in vals})
        if missing:
            out.update({"ok": False, "why": "the Modelica.Fluid reference does not compute " + ", ".join(missing) +
                        " (temperatures): use OpenModelica"})
            return out
        _post(out, study, tr, tt, vals.__getitem__, units, "ref", out.get("_folder"))
        if getattr(r, "fluid", False):          # the mass balance of the reference's own tank levels
            _fluid_mass(out, tr, _Series(tt, vals), tol)
            if getattr(r, "thermal", False):    # and its energy balance (FL12: the reference's own ports' h)
                _fluid_energy(out, tr, _Series(tt, vals), tol)
            _npsh(out, tr, tt, vals.__getitem__)
    return out


class _Series:
    """A reference run as a result file (time, series(path)) for the checks written for those."""

    def __init__(self, t, vals):
        self.time, self._v = t, vals

    def series(self, path):
        return self._v[path]
