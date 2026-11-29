"""ref_signals.py — time functions, Cascade sources, numerical linear-algebra helpers, and RefError.

Extracted from ref.py as a low-level leaf module (zero internal imports) to avoid circular dependencies;
ref.py re-exports all symbols for backward compatibility.
"""
from __future__ import annotations

import math

import numpy as np

EPS = 2.220446049250313e-16
SQ2 = math.sqrt(2.0)


class RefError(ValueError):
    pass


def _mm(a, b):
    """Matrix/vector product via np.einsum (avoids macOS Apple Accelerate BLAS matmul RuntimeWarnings)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim == 2 and b.ndim == 2:
        return np.einsum("ij,jk->ik", a, b)
    if a.ndim == 2 and b.ndim == 1:
        return np.einsum("ij,j->i", a, b)
    if a.ndim == 1 and b.ndim == 2:
        return np.einsum("i,ij->j", a, b)
    if a.ndim == 1 and b.ndim == 1:
        return np.einsum("i,i->", a, b).item()
    return np.matmul(a, b)


# ------------------------------------------------------------------------------------------- time functions
class Fn:
    """A time function with derivatives (piecewise smooth; right-continuous at breakpoints)."""
    name = "fn"

    def breaks(self, t0, t1):
        return []

    def val(self, t, k=0, side=1):
        raise NotImplementedError

    @staticmethod
    def after(t, a, side):
        return t >= a if side > 0 else t > a


class Const(Fn):
    def __init__(self, c):
        self.c = float(c)

    def val(self, t, k=0, side=1):
        return self.c if k == 0 else 0.0


class Step(Fn):
    def __init__(self, height, offset=0.0, start=0.0):
        self.h, self.o, self.s = float(height), float(offset), float(start)

    def breaks(self, t0, t1):
        return [self.s] if t0 < self.s < t1 else []

    def val(self, t, k=0, side=1):
        if k:
            return 0.0
        return self.o + (self.h if self.after(t, self.s, side) else 0.0)


class Ramp(Fn):
    def __init__(self, height, duration, offset=0.0, start=0.0):
        self.h, self.d, self.o, self.s = float(height), float(duration), float(offset), float(start)

    def breaks(self, t0, t1):
        return [b for b in (self.s, self.s + self.d) if t0 < b < t1]

    def val(self, t, k=0, side=1):
        if self.d <= 0:
            return Step(self.h, self.o, self.s).val(t, k, side)
        on = self.after(t, self.s, side) and not self.after(t, self.s + self.d, side)
        if k == 0:
            if not self.after(t, self.s, side):
                return self.o
            if self.after(t, self.s + self.d, side):
                return self.o + self.h
            return self.o + (t - self.s) * self.h / self.d
        return self.h / self.d if (k == 1 and on) else 0.0


class Sine(Fn):
    def __init__(self, amplitude, f, phase=0.0, offset=0.0, start=0.0):
        self.a, self.f, self.p, self.o, self.s = float(amplitude), float(f), float(phase), float(offset), float(start)

    def breaks(self, t0, t1):
        return [self.s] if t0 < self.s < t1 else []

    def val(self, t, k=0, side=1):
        if not self.after(t, self.s, side):
            return self.o if k == 0 else 0.0
        w = 2 * math.pi * self.f
        return (self.o if k == 0 else 0.0) + self.a * w ** k * math.sin(w * (t - self.s) + self.p + k * math.pi / 2)


class Pulse(Fn):
    """Blocks.Sources.Pulse: on (amplitude) from s + k*T for width % of T, k = 0, 1, ... (nperiod < 0: forever).
    The edges are computed one way (_edges) for both breaks() and val(), so they agree to the last bit."""

    def __init__(self, amplitude, width, period, nperiod=-1, offset=0.0, start=0.0):
        self.a, self.w, self.T = float(amplitude), float(width), float(period)
        self.n, self.o, self.s = int(nperiod), float(offset), float(start)

    def _edges(self, k):
        b0 = self.s + k * self.T
        return b0, b0 + self.T * self.w / 100

    def breaks(self, t0, t1):
        if self.n == 0:
            return []
        out, k = [], max(0, int((t0 - self.s) // self.T) - 1)
        while True:
            b0, b1 = self._edges(k)
            if b0 >= t1 or (0 < self.n <= k):
                break
            for b in (b0, b1):
                if t0 < b < t1:
                    out.append(b)
            k += 1
        return out

    def val(self, t, k=0, side=1):
        if k:
            return 0.0
        if not self.after(t, self.s, side) or self.n == 0:
            return self.o
        c = int(math.floor((t - self.s) / self.T))
        for _ in range(3):                                  # settle the period index against the edges
            if c > 0 and not self.after(t, self._edges(c)[0], side):
                c -= 1
            elif self.after(t, self._edges(c + 1)[0], side):
                c += 1
            else:
                break
        if self.n > 0 and c >= self.n:
            return self.o
        on = not self.after(t, self._edges(c)[1], side)
        return self.o + (self.a if on else 0.0)


class Table(Fn):
    """CombiTimeTable with LinearSegments and HoldLastPoint (first and last values held), offset 0,
    shiftTime = startTime; output 0 before startTime."""

    def __init__(self, table, start=0.0):
        self.t = [float(r[0]) for r in table]
        self.y = [float(r[1]) for r in table]
        self.s = float(start)

    def breaks(self, t0, t1):
        return [b for b in [self.s] + [self.s + x for x in self.t] if t0 < b < t1]

    def val(self, t, k=0, side=1):
        if not self.after(t, self.s, side):
            return 0.0
        x, ts, ys = t - self.s, self.t, self.y
        if len(ts) == 1 or x < ts[0] or (x == ts[0] and side < 0):
            return ys[0] if k == 0 else 0.0
        if x > ts[-1] or (x == ts[-1] and side > 0):
            return ys[-1] if k == 0 else 0.0
        i = max(j for j in range(len(ts) - 1) if (ts[j] <= x if side > 0 else ts[j] < x))
        slope = (ys[i + 1] - ys[i]) / (ts[i + 1] - ts[i])
        if k == 0:
            return ys[i] + slope * (x - ts[i])
        return slope if k == 1 else 0.0


class Input(Fn):
    """A free input (linearisation): 0 in simulations."""

    def __init__(self, name):
        self.name = name

    def val(self, t, k=0, side=1):
        return 0.0


# ------------------------------------------------------------------------------------------- the system
class _ODEDense:
    """z(t) and z'(t) of a segment integrated as an ODE (for Cascade sources)."""

    def __init__(self, sol, zfull, b):
        self.sol, self.zfull, self.b = sol, zfull, b

    def __call__(self, t):
        return self.zfull(t, self.sol.sol(t), -1 if t >= self.b else 1)[0]

    def deriv(self, t):
        h = 1e-7 * max(1.0, abs(t))
        return (self(t + h) - self(t - h)) / (2 * h)


class Cascade(Fn):
    """Heat from a loss into a thermal network: q(t) = sum coef * (L1 z)(L2 z) on the solution of the electrical or
    mechanical part (one way: that part does not depend on temperatures). The base Ref runs once with q = 0 (the
    sources of the losses do not see q), then again with q from that run's dense solution; the copies in the
    systems of other modes share its state through 'ref' (the base) and 'key'."""
    name = "cascade"

    def __init__(self, terms, key):
        self.terms = terms                 # [(coef, {var: c}, {var: c})]
        self.key = key
        self.ref = None

    def val(self, t, k=0, side=1):
        r = self.ref
        if r is None:
            return 0.0
        if r._casc_frozen is not None:
            return r._casc_frozen.get(self.key, 0.0) if k == 0 else 0.0
        if not r._casc_on or r._in_stage1 or r._stage1 is None or k >= 2:
            return 0.0
        z, zd = r._stage1_state(t, side)
        out = 0.0
        for cf, f1, f2 in self.terms:
            L1, L2 = r._functional(f1), r._functional(f2)
            a, b = _mm(L1, z), _mm(L2, z)
            out += cf * a * b if k == 0 else cf * (_mm(L1, zd) * b + a * _mm(L2, zd))
        return float(out)



# ------------------------------------------------------------------------------------------- numerics
def _particular_on(H, Hg, prefer):
    """A particular solution P of H P = -Hg supported on as few non-preferred columns as possible (column-pivoted
    QR with the preferred columns weighted up), or None. With the algebraic variables preferred, the states stay in
    V w only (the min-norm solution spreads a constraint over the states it mentions)."""
    from scipy.linalg import qr
    if not H.shape[0]:
        return None
    r_, c_ = _equil(H)
    Hs = H * r_[:, None] * c_[None, :]
    wgt = np.where(prefer, 1e3, 1.0)
    _, Rq, piv = qr(Hs * wgt[None, :], pivoting=True, mode="economic")
    dg = np.abs(np.diag(Rq))
    if not dg.size or dg[0] == 0:
        return None
    rk = int(np.sum(dg > 1e-9 * dg[0]))
    cols = np.sort(piv[:rk])
    rhs = -(Hg * r_[:, None])
    sol = np.linalg.lstsq(Hs[:, cols], rhs, rcond=None)[0]
    sol = sol + np.linalg.lstsq(Hs[:, cols], rhs - _mm(Hs[:, cols], sol), rcond=None)[0]     # one refinement step
    P = np.zeros((H.shape[1], Hg.shape[1]))
    P[cols] = c_[cols, None] * sol
    scale = max(1.0, np.max(np.abs(Hg), initial=0), np.max(_mm(np.abs(H), np.abs(P)), initial=0))
    if np.max(np.abs(_mm(H, P) + Hg), initial=0) > 1e-8 * scale:
        return None
    return P


def _equil(M):
    """Row and column scalings (powers of 2) that bring every nonzero row and column max to ~1."""
    M = np.abs(np.asarray(M, float))
    r = np.ones(M.shape[0])
    c = np.ones(M.shape[1])
    for _ in range(6):
        S = M * r[:, None] * c[None, :]
        rm = S.max(axis=1) if S.shape[1] else np.zeros(S.shape[0])
        r = np.where(rm > 0, r / np.where(rm > 0, 2.0 ** np.round(np.log2(np.where(rm > 0, rm, 1))), 1), r)
        S = M * r[:, None] * c[None, :]
        cm = S.max(axis=0) if S.shape[0] else np.zeros(S.shape[1])
        c = np.where(cm > 0, c / np.where(cm > 0, 2.0 ** np.round(np.log2(np.where(cm > 0, cm, 1))), 1), c)
    return r, c


def _rank_split(M, tol=1e-9):
    """Left null space N and row-space rows R of M (both in M's original row coordinates)."""
    if M.size == 0:
        return np.zeros((M.shape[0], M.shape[0])), np.zeros((0, M.shape[0]))
    r, c = _equil(M)
    Ms = M * r[:, None] * c[None, :]
    U, s, _ = np.linalg.svd(Ms)
    rank = int(np.sum(s > tol * (s[0] if s.size and s[0] > 0 else 1.0)))
    N = U[:, rank:].T * r[None, :]
    R = U[:, :rank].T * r[None, :]
    return N, R


def _null_right(H, n, tol=1e-9):
    """Basis of the right null space of H (n columns), and H's rank."""
    if H.shape[0] == 0:
        return np.eye(n), 0
    r, c = _equil(H)
    Hs = H * r[:, None] * c[None, :]
    _, s, Vt = np.linalg.svd(Hs)
    rank = int(np.sum(s > tol * (s[0] if s.size and s[0] > 0 else 1.0)))
    V = (Vt[rank:].T) * c[:, None]
    return V, rank


# ------------------------------------------------------------------------------------------- shared stamper helpers
def _heat_out(c, terms, port="heatPort"):
    """flow(heatPort) = -loss: the loss leaves as heat into the thermal network (a Cascade source)."""
    f = Cascade([(-cf, f1, f2) for cf, f1, f2 in terms], f"{c.e}.{port}")
    c.s.cascades.append(f)
    c.eq({c.flow(port): 1}, None, [(-1.0, f)])


def _init(c, name, functional):
    spec = c.k["inits"][name]
    value, given = c.d["inits"][name]
    c.init(name, functional, value, spec["priority"], given)


def _constant_driver(c, port):
    """The value of a constant block driving this signal input, or None."""
    net = c.net
    target = net.signal_of[f"{c.e}.{port}"]
    for e, d in net.elems.items():
        if d["kind"] == "constant" and net.signal_of.get(f"{e}.y") == target:
            return d["params"]["k"]
    return None



