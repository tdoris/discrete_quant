"""Backend selection for the studies.

Each function returns exactly what the Python core returns, using a native
kernel when one is built and applies, and the core otherwise:

  * integers that fit in int64  -> 128-bit overflow-checked kernels
                                   (on overflow, the GMP kernel or the core)
  * wider integers              -> GMP kernels
  * PSD test                    -> multi-modular for entries up to
                                   MODULAR_MAX_BITS, GMP above that

``BACKEND`` describes what is available, for study headers. Set the
environment variable DISCRETE_NATIVE=0 to force the Python core.
"""

import os

from .. import dependence, risk
from ..clocks import ClockSpec, event_stream
from ..errors import StrictTypeError
from ..moments import Moments
from ..paths import PathStats

MODULAR_MAX_BITS = 256

try:
    if os.environ.get("DISCRETE_NATIVE", "1") == "0":
        raise ImportError("disabled")
    import numpy as np
    from . import AVAILABLE as _KERNELS
    from . import event_count as _event_count
    from . import gram as _gram
    from . import kendall_counts as _kendall
    from . import pair_moments as _pair_moments
    from . import path_summary as _path_summary
    from . import psd as _psd
    _GMP, _MODULAR = _psd.GMP, _psd.MODULAR
except ImportError:
    _KERNELS = _GMP = _MODULAR = False
try:
    import numpy as np
    _NUMPY = True
except ImportError:
    np, _NUMPY = None, False

THREADS = os.cpu_count() or 1
BACKEND = ("native: " + ", ".join(name for name, ok in (
    ("128-bit kernels", _KERNELS), ("GMP", _GMP), ("multi-modular", _MODULAR)) if ok)
    + f"; {THREADS} threads") if (_KERNELS or _GMP or _MODULAR) else "Python core only"


def _plain_ints(values):
    """Python ints from Python ints or numpy integers. Anything else (floats,
    bools, strings) is refused exactly as the core refuses it: nothing is
    truncated on the way to a kernel."""
    out = []
    for v in values:
        if type(v) is int:
            out.append(v)
        elif _NUMPY and isinstance(v, np.integer):
            out.append(int(v))
        else:
            raise StrictTypeError(f"expected an int, got {type(v).__name__}")
    return out


def _fits_int64(columns):
    lo, hi = -(1 << 63), (1 << 63) - 1
    return all(lo <= v <= hi for col in columns for v in col)


def pair_moments(columns, pairs, lo=0, hi=None):
    """``Moments`` for each (i, j) in ``pairs`` over columns[i][lo:hi]."""
    columns = [_plain_ints(c) for c in columns]
    pairs = [tuple(_plain_ints(p)) for p in pairs]
    if not pairs:
        return []
    if _KERNELS and _fits_int64(columns):
        try:
            return _pair_moments(np.array(columns, dtype=np.int64), pairs, lo, hi)
        except OverflowError:
            pass
    if _GMP:
        return _psd.pair_moments_big(columns, pairs, lo, hi, THREADS)
    return [Moments.from_pairs(columns[i][lo:hi], columns[j][lo:hi]) for i, j in pairs]


def gram(columns):
    """``GramAccumulator.from_columns``."""
    columns = [_plain_ints(c) for c in columns]
    if len({len(c) for c in columns}) != 1:
        raise ValueError("columns must be aligned (same length)")
    m = len(columns)
    if _KERNELS and _fits_int64(columns):
        try:
            return _gram(np.array(columns, dtype=np.int64), THREADS)
        except OverflowError:
            pass
    if _GMP:
        pairs = [(i, j) for i in range(m) for j in range(i, m)]
        acc = risk.GramAccumulator(m)
        acc.n = len(columns[0])
        for (i, j), mom in zip(pairs, _psd.pair_moments_big(columns, pairs, threads=THREADS)):
            acc.q[i][j] = acc.q[j][i] = mom.qxy
            if i == j:
                acc.s[i] = mom.sx
        return acc
    return risk.GramAccumulator.from_columns(columns)


def psd_check(matrix):
    """``risk.psd_check``."""
    if _MODULAR or _GMP:
        a = risk._integer_matrix(matrix)
        bits = max((abs(x).bit_length() for row in a for x in row), default=0)
        if _MODULAR and (bits <= MODULAR_MAX_BITS or not _GMP):
            try:
                return _psd.psd_check_modular(a, threads=THREADS)
            except _psd.CertificationError:
                if not _GMP:
                    return risk.psd_check(a)
        return _psd.psd_check_gmp(a, threads=THREADS)
    return risk.psd_check(matrix)


def kendall_counts(xs, ys):
    """``dependence.kendall_counts`` for integer data."""
    xs, ys = _plain_ints(xs), _plain_ints(ys)
    if _KERNELS:
        try:
            return _kendall(xs, ys)
        except OverflowError:
            pass
    return dependence.kendall_counts(xs, ys)


def path_summary(path):
    """v1, v2, move counts, reversals, max jump, drawdown and run-up of a path."""
    if not (_NUMPY and isinstance(path, np.ndarray) and path.dtype == np.int64):
        path = _plain_ints(path)
    if _KERNELS:
        try:
            return _path_summary(path)
        except OverflowError:
            pass
    s = PathStats.from_path([int(k) for k in path])
    return {name: getattr(s, name) for name in (
        "v1", "v2", "up_moves", "down_moves", "zero_moves", "reversals", "max_jump",
        "max_drawdown", "max_runup")}


def event_count(path, kind, threshold):
    """Number of events of one clock over a path with no session resets."""
    if not (_NUMPY and isinstance(path, np.ndarray) and path.dtype == np.int64):
        path = _plain_ints(path)
    spec = ClockSpec(kind, threshold)           # validates kind and threshold as the core does
    if _KERNELS and threshold < (1 << 63):      # a larger threshold does not fit the kernel's int64
        try:
            return _event_count(path, kind, threshold)
        except OverflowError:
            pass
    return sum(1 for _ in event_stream(enumerate(int(k) for k in path), spec))
