"""Native (C++) kernels for the fixed-scale integer path.

Same results as the Python core, as the same Python types, for inputs that fit
in int64: prices in quantum units, returns at a fixed integer scale, log
states. Accumulation is 128-bit with every addition overflow checked, so a
call returns exactly what the core would, or raises ``OverflowError``.

The arbitrary-precision rational path (thousands of bits per value) is not
covered: it needs a big-integer library, which this build does not assume.

Build with ``sh discrete_quant/discrete/native/build.sh``; ``AVAILABLE`` says whether the
extension is present. numpy is required.
"""

try:
    import numpy as np
except ImportError:          # the kernels need numpy; without it only the core is used
    np = None

from ..clocks import DIRECTIONAL, DISPLACEMENT, VIRTUAL
from ..dependence import KendallCounts
from ..errors import StrictTypeError
from ..moments import Moments
from ..risk import GramAccumulator

try:
    if np is None:
        raise ImportError("numpy is required")
    from . import _kernels
    AVAILABLE = True
except ImportError:          # not built
    _kernels = None
    AVAILABLE = False

_KINDS = {DISPLACEMENT: 0, VIRTUAL: 1, DIRECTIONAL: 2}


def _int64(values, ndim):
    """An int64 array from Python ints or an integer array. Floats and bools
    are refused rather than truncated; ints beyond int64 raise OverflowError."""
    a = values if isinstance(values, np.ndarray) else np.array(values, dtype=object)
    if a.dtype == object:
        flat = a.ravel()
        if any(type(v) is not int for v in flat):
            raise StrictTypeError("native kernels take Python ints or integer arrays")
        a = np.array(a.tolist(), dtype=np.int64)     # raises OverflowError beyond int64
    elif a.dtype.kind not in "iu" or (a.dtype.kind == "u" and a.dtype.itemsize >= 8):
        raise StrictTypeError(f"native kernels take signed integer arrays, got {a.dtype}")
    if a.ndim != ndim:
        raise ValueError(f"expected a {ndim}-dimensional array")
    return np.ascontiguousarray(a, dtype=np.int64)


def _need():
    if not AVAILABLE:
        raise RuntimeError("native kernels are not built: sh discrete_quant/discrete/native/build.sh")


def moments(xs, ys):
    """``Moments.from_pairs`` for int64 data."""
    _need()
    m = Moments()
    m.n, m.sx, m.sy, m.qx, m.qy, m.qxy = _kernels.moments(_int64(xs, 1), _int64(ys, 1))
    return m


def pair_moments(matrix, pairs, lo=0, hi=None):
    """``Moments`` for many (row i, row j) pairs of an instruments x
    observations matrix, over columns [lo, hi)."""
    _need()
    x = _int64(matrix, 2)
    hi = x.shape[1] if hi is None else hi
    out = []
    for sx, sy, qx, qy, qxy in _kernels.pair_moments(x, _int64(pairs, 2), lo, hi):
        m = Moments()
        m.n, m.sx, m.sy, m.qx, m.qy, m.qxy = hi - lo, sx, sy, qx, qy, qxy
        out.append(m)
    return out


def gram(columns, threads=1):
    """``GramAccumulator.from_columns`` for int64 data (one row per instrument)."""
    _need()
    x = _int64(columns, 2)
    acc = GramAccumulator(x.shape[0])
    acc.n, acc.s, acc.q = _kernels.gram(x, threads)
    return acc


def kendall_counts(xs, ys):
    """``dependence.kendall_counts`` for int64 data."""
    _need()
    return KendallCounts(*_kernels.kendall(_int64(xs, 1), _int64(ys, 1)))


def path_summary(path):
    """The order-independent-of-time fields of ``PathStats`` for an int64
    path, as a dict: v1, v2, up_moves, down_moves, zero_moves, reversals,
    max_jump, max_drawdown, max_runup."""
    _need()
    names = ("v1", "v2", "up_moves", "down_moves", "zero_moves", "reversals", "max_jump",
             "max_drawdown", "max_runup")
    return dict(zip(names, _kernels.path_stats(_int64(path, 1))))


def event_count(path, kind, threshold):
    """Number of events of one clock over an int64 path (no session resets)."""
    _need()
    if kind not in _KINDS:
        raise ValueError(f"unknown clock kind {kind!r}")
    if type(threshold) is not int:
        raise StrictTypeError("threshold must be an int")
    return _kernels.event_count(_int64(path, 1), _KINDS[kind], threshold)
