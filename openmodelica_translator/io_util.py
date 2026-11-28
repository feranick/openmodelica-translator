"""io_util.py — pure-stdlib leaf helpers: atomic JSON I/O and shared numeric primitives.

Zero internal imports so every module in openmodelica_translator can depend on it without cycles.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

_UNSET = object()


def json_default(x):
    """JSON serializer fallback handling numpy scalars/arrays (without importing numpy) and complex numbers."""
    if hasattr(x, "item") and callable(x.item):
        try:
            return x.item()
        except (ValueError, TypeError):
            pass
    if hasattr(x, "tolist") and callable(x.tolist):
        return x.tolist()
    if isinstance(x, complex):
        return [x.real, x.imag]
    return str(x)


def read_json(path: str | Path, default=_UNSET):
    """Read and parse JSON from `path`. If `default` is given, return it on OSError or ValueError."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        if default is _UNSET:
            raise
        return default


def write_json(path: str | Path, data, *, indent: int | None = None, default=None, atomic: bool = True) -> Path:
    """Serialize `data` as JSON to `path`, using a temp file + os.replace when `atomic` is True."""
    p = Path(path)
    text = json.dumps(data, indent=indent, default=default)
    if atomic:
        tmp = p.parent / f".{p.name}.{os.getpid()}.tmp"
        tmp.write_text(text)
        os.replace(tmp, p)
    else:
        p.write_text(text)
    return p


def is_num(v) -> bool:
    """True for int or float, False for bool and other types."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def finite_float(v) -> float | None:
    """Return float(v) when finite, else None (JSON has no inf/nan)."""
    x = float(v)
    return x if math.isfinite(x) else None
