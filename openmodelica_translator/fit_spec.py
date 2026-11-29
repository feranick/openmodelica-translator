"""fit_spec.py — parameter-estimation specification, unit conversion, data loading, and validation.

Extracted from fit.py; re-exported by fit.py for backward compatibility.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KEYS = {"params", "data", "steady", "starts", "max_evaluations"}
PARAM_KEYS = {"initial", "min", "max", "scale"}
DATA_KEYS = {"t", "y", "sigma", "unit", "t_unit", "weight", "csv"}
STEADY_KEYS = {"set", "values", "sigma"}
MAX_INLINE = 5000              # points per output inline (an MCP payload); larger data: a CSV on the machine


class FitError(ValueError):
    pass


@dataclass
class Param:
    key: str                   # 'comp.param' / 'comp.v0' (or a Modelica path for custom models)
    initial: float
    lo: float
    hi: float
    log: bool
    given: object = None       # as the study gave the initial value

    def to_x(self, v: float) -> float:
        return math.log(v) if self.log else v

    def from_x(self, x: float) -> float:
        return math.exp(x) if self.log else x


@dataclass
class Series:
    output: str
    t: np.ndarray
    y: np.ndarray              # SI
    scale: float               # sigma (SI) or the data's range
    weight: float = 1.0
    has_sigma: bool = False


@dataclass
class SteadyPoint:
    set: dict                  # {path: value as given}
    values: dict               # {output: SI}
    scales: dict = field(default_factory=dict)
    has_sigma: bool = False


# ---- units ---------------------------------------------------------------------------------------------------
def _linear_map(unit: str | None, si_unit: str):
    """(offset, factor): SI = offset + factor x value, for values in `unit` (None: already SI)."""
    from .units import to_si
    if not unit:
        return 0.0, 1.0
    abs_t = si_unit == "K"
    a = to_si(f"0 {unit}", si_unit or "1", absolute_temperature=abs_t, where="fit")[0]
    b = to_si(f"1 {unit}", si_unit or "1", absolute_temperature=abs_t, where="fit")[0]
    return a, b - a


def _time_factor(unit: str | None) -> float:
    from .units import parse_unit
    if not unit:
        return 1.0
    f, _ = parse_unit(unit)
    return float(f)


# ---- what the study asks -----------------------------------------------------------------------------------------
def _value_spec(st: dict, key: str):
    """(SI unit, absolute temperature?, lower, upper, kind) of a value the fit may change, by the sweep's rules: a
    catalog parameter that is not structural, or an initial value; for a custom model, a Modelica path (SI)."""
    from . import catalog as C
    if "modelica" in st:
        return "1", False, None, None, "path"
    comp, _, p = key.partition(".")
    comps = st.get("components") or {}
    if comp not in comps or not isinstance(comps[comp], dict):
        raise FitError(f"fit.params['{key}']: no component '{comp}'")
    kname = comps[comp].get("kind")
    k = C.KINDS.get(kname)
    if k is None:
        raise FitError(f"fit.params['{key}']: component '{comp}' has no known kind")
    if p in k["params"]:
        spec = k["params"][p]
        if spec["structural"]:
            raise FitError(f"fit.params['{key}']: {p} is structural (it changes the model): it cannot be fitted")
        if spec["type"] != "real":
            raise FitError(f"fit.params['{key}']: only real values can be fitted")
        if spec["gt"] is not None:
            return spec["unit"], spec["abs_T"], ("gt", spec["gt"]), spec["max"], "param"
        return spec["unit"], spec["abs_T"], None if spec["min"] is None else ("min", spec["min"]), spec["max"], "param"
    if p in k["inits"]:
        i = k["inits"][p]
        return i["unit"], i["abs_T"], None, None, "init"
    raise FitError(f"fit.params['{key}']: {kname} has parameters {sorted(k['params'])} and initial values "
                   f"{sorted(k['inits'])}")


def _si(v, unit: str, abs_t: bool, where: str) -> float:
    from .units import UnitError, to_si
    try:
        return float(to_si(v, unit or "1", absolute_temperature=abs_t, where=where)[0])
    except UnitError as exc:
        raise FitError(str(exc)) from None


def _params(st: dict) -> list[Param]:
    ps = (st.get("fit") or {}).get("params")
    if not isinstance(ps, dict) or not ps:
        raise FitError("fit.params: {'comp.param': {initial, min, max, scale}} with at least one value to fit")
    out = []
    for key, d in ps.items():
        w = f"fit.params['{key}']"
        if not isinstance(d, dict) or not {"initial", "min", "max"} <= set(d):
            raise FitError(f"{w}: {{initial, min, max, scale: lin | log}} (values with units allowed)")
        bad = set(d) - PARAM_KEYS
        if bad:
            raise FitError(f"{w}: unknown keys {sorted(bad)} ({sorted(PARAM_KEYS)})")
        unit, abs_t, lo_c, hi_c, _ = _value_spec(st, key)
        ini, lo, hi = (_si(d[k], unit, abs_t, f"{w}.{k}") for k in ("initial", "min", "max"))
        if not lo < hi:
            raise FitError(f"{w}: min must be below max")
        if not lo <= ini <= hi:
            raise FitError(f"{w}: initial must be within [min, max]")
        if lo_c is not None and (lo <= lo_c[1] if lo_c[0] == "gt" else lo < lo_c[1]):
            raise FitError(f"{w}: min outside the parameter's own range ({'>' if lo_c[0] == 'gt' else '>='} "
                           f"{lo_c[1]:g})")
        if hi_c is not None and hi > hi_c:
            raise FitError(f"{w}: max above the parameter's own range (<= {hi_c:g})")
        scale = d.get("scale", "log" if lo > 0 else "lin")
        if scale not in ("lin", "log"):
            raise FitError(f"{w}.scale: lin | log")
        if scale == "log" and lo <= 0:
            raise FitError(f"{w}.scale: log needs min > 0")
        out.append(Param(key, ini, lo, hi, scale == "log", d["initial"]))
    return out


def _read_csv(path: str, tcol: str, ycol: str, where: str):
    p = Path(path).expanduser()
    if not p.is_file():
        raise FitError(f"{where}.csv: no file {p} on this machine (a study with a CSV needs run.host: the machine "
                       "that has the file)")
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise FitError(f"{where}.csv: {p} is empty")
    head = [h.strip() for h in rows[0]]
    for c in (tcol, ycol):
        if c not in head:
            raise FitError(f"{where}: no column '{c}' in {p} (columns {head})")
    it, iy = head.index(tcol), head.index(ycol)
    t, y = [], []
    for row in rows[1:]:
        try:
            tv, yv = float(row[it]), float(row[iy])
        except (ValueError, IndexError):
            continue                       # a unit row, a blank line or a missing value
        t.append(tv)
        y.append(yv)
    if len(t) < 2:
        raise FitError(f"{where}: fewer than 2 numeric rows in {p}")
    return np.asarray(t, float), np.asarray(y, float)


def _series(st: dict, units: dict) -> list[Series]:
    data = (st.get("fit") or {}).get("data") or {}
    if not isinstance(data, dict):
        raise FitError("fit.data: {output: {t, y, sigma, unit, t_unit} | {csv, t, y, ...}}")
    an = st.get("analysis") or {}
    t0 = float(an.get("start_time", 0.0))
    t1 = float(an.get("stop_time", an.get("max_time", 0.0)) or 0.0)
    out = []
    for o, d in data.items():
        w = f"fit.data['{o}']"
        if o not in units:
            raise FitError(f"{w}: not an output of the study ({sorted(units)})")
        if not isinstance(d, dict):
            raise FitError(f"{w}: {{t, y, sigma, unit, t_unit}} or {{csv, t, y, ...}}")
        bad = set(d) - DATA_KEYS
        if bad:
            raise FitError(f"{w}: unknown keys {sorted(bad)} ({sorted(DATA_KEYS)})")
        if "csv" in d:
            if not isinstance(d.get("t"), str) or not isinstance(d.get("y"), str):
                raise FitError(f"{w}: with csv, t and y are column names")
            t, y = _read_csv(str(d["csv"]), d["t"], d["y"], w)
        else:
            t, y = d.get("t"), d.get("y")
            if not isinstance(t, list) or not isinstance(y, list) or len(t) != len(y) or len(t) < 2:
                raise FitError(f"{w}: t and y, lists of numbers of the same length (at least 2)")
            if len(t) > MAX_INLINE:
                raise FitError(f"{w}: {len(t)} points inline (at most {MAX_INLINE}): give a CSV on the machine")
            try:
                t, y = np.asarray(t, float), np.asarray(y, float)
            except (TypeError, ValueError):
                raise FitError(f"{w}: t and y must be numbers (units in 'unit' and 't_unit')") from None
        try:
            t = t * _time_factor(d.get("t_unit"))
            off, fac = _linear_map(d.get("unit"), units[o] or "1")
        except Exception as exc:  # noqa: BLE001 (a unit the table does not know)
            raise FitError(f"{w}: {exc}") from None
        y = off + fac * y
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
            raise FitError(f"{w}: t and y must be finite")
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
        if t[0] < t0 - 1e-12 * max(1.0, abs(t0)) or (t1 and t[-1] > t1 * (1 + 1e-12) + 1e-12):
            raise FitError(f"{w}: data times [{t[0]:g}, {t[-1]:g}] s must lie within the analysis' "
                           f"[{t0:g}, {t1:g}] s")
        has_sigma = "sigma" in d
        if has_sigma:
            try:
                sigma = abs(float(d["sigma"])) * abs(fac)
            except (TypeError, ValueError):
                raise FitError(f"{w}.sigma: a number in the data's unit") from None
            if not sigma > 0:
                raise FitError(f"{w}.sigma: must be > 0")
            scale = sigma
        else:
            rng = float(np.ptp(y))
            scale = rng if rng > 0 else max(float(np.max(np.abs(y))), 1e-300)
        weight = float(d.get("weight", 1.0))
        if not weight > 0:
            raise FitError(f"{w}.weight: must be > 0")
        out.append(Series(o, t, y, scale, weight, has_sigma))
    return out


def _steady(st: dict, units: dict) -> list[SteadyPoint]:
    pts = (st.get("fit") or {}).get("steady") or []
    if not isinstance(pts, list):
        raise FitError("fit.steady: [{set: {path: value}, values: {output: value}, sigma}]")
    out = []
    for i, d in enumerate(pts):
        w = f"fit.steady[{i}]"
        if not isinstance(d, dict) or not isinstance(d.get("values"), dict) or not d["values"]:
            raise FitError(f"{w}: {{set: {{path: value}}, values: {{output: measured value}}, sigma}}")
        bad = set(d) - STEADY_KEYS
        if bad:
            raise FitError(f"{w}: unknown keys {sorted(bad)} ({sorted(STEADY_KEYS)})")
        sets = d.get("set") or {}
        if not isinstance(sets, dict):
            raise FitError(f"{w}.set: {{path: value}} (as a sweep point)")
        for key in sets:
            _value_spec(st, key)
        vals = {}
        for o, v in d["values"].items():
            if o not in units:
                raise FitError(f"{w}.values['{o}']: not an output of the study ({sorted(units)})")
            vals[o] = _si(v, units[o] or "1", units[o] == "K", f"{w}.values['{o}']")
        out.append(SteadyPoint(dict(sets), vals, has_sigma="sigma" in d))
        if "sigma" in d:
            for o in vals:                          # sigma: a difference in the outputs' units
                out[-1].scales[o] = abs(float(d["sigma"]))
    # without sigma: an output's scale is the spread of its measured values over the points (or its size)
    allv: dict = {}
    for p in out:
        for o, v in p.values.items():
            allv.setdefault(o, []).append(v)
    for p in out:
        for o in p.values:
            if o not in p.scales:
                arr = np.asarray(allv[o])
                rng = float(np.ptp(arr))
                p.scales[o] = rng if rng > 0 else max(float(np.max(np.abs(arr))), 1e-300)
    return out


def load(st: dict, units: dict):
    f = st.get("fit")
    if not isinstance(f, dict):
        raise FitError("fit: {params, data, steady, starts, max_evaluations}")
    bad = set(f) - KEYS
    if bad:
        raise FitError(f"fit: unknown keys {sorted(bad)} ({sorted(KEYS)})")
    params = _params(st)
    series = _series(st, units)
    steady = _steady(st, units)
    if not series and not steady:
        raise FitError("fit: give data (time series) or steady (operating points), or both")
    starts = f.get("starts", 1)
    if not isinstance(starts, int) or isinstance(starts, bool) or not 1 <= starts <= 64:
        raise FitError("fit.starts: an integer 1-64")
    mx = f.get("max_evaluations", 400)
    if not isinstance(mx, int) or isinstance(mx, bool) or mx < 10:
        raise FitError("fit.max_evaluations: an integer >= 10")
    n_res = sum(len(s.t) for s in series) + sum(len(p.values) for p in steady)
    if n_res < len(params):
        raise FitError(f"fit: {n_res} measured values for {len(params)} parameters: at least as many values as "
                       "parameters are needed")
    return params, series, steady


def fit_errors(st: dict, units: dict) -> list[str]:
    """Validation of the `fit` key (format.validate_study): [] when it is fine."""
    if "fit" not in st:
        return []
    errs = []
    for other in ("sweep", "converge"):
        if st.get(other):
            errs.append(f"fit: not together with {other} in one study (a fit runs the model many times itself)")
    if (st.get("analysis") or {}).get("kind") == "linearize":
        errs.append("fit: transient or steady analyses only")
    try:
        load(st, units)
    except FitError as exc:
        errs.append(str(exc))
    return errs


def with_values(study: dict, values: dict) -> dict:
    """The study with `values` ({path: SI or as given}) set, without fit / images / expect (a run of the model)."""
    from .sweep import point_study
    st = point_study(study, values)
    st.pop("fit", None)
    return st


def _units(study: dict) -> dict:
    """{output: SI unit} of the study's outputs (catalog studies: from the network; custom models: SI, '1')."""
    if "modelica" in study:
        return {o: "1" for o in (study.get("outputs") or {})}
    from .network import build
    net = build(with_values(study, {}))
    out = {}
    for o, ref in (study.get("outputs") or {}).items():
        try:
            out[o] = net.var_expr(ref)[1]
        except KeyError:
            out[o] = "1"
    return out
