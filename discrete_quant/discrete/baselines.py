"""Float64 reference algorithms for the A1 arithmetic-parity experiment.

This module is deliberately OUTSIDE the strict core: everything here is IEEE
binary64. It exists so the exact core is compared against a fair opponent, not
only against the unstable textbook formula.

    naive      one-pass sums of squares, sxx = sum(x^2) - sum(x)^2/n. Unstable;
               included for contrast only.
    two_pass   mean first, then centred sums with the Chan-Golub-LeVeque
               correction term. The usual "stable" batch algorithm, and
               numerically what numpy.cov / pandas do.
    welford    stable streaming update of mean and centred sums.
    pairwise   Chan-Golub-LeVeque pairwise combination of block statistics.

Reference: Chan, Golub & LeVeque (1983), "Algorithms for Computing the Sample
Variance", The American Statistician 37(3).
"""

from math import nan, sqrt
from typing import NamedTuple


class FloatStats(NamedTuple):
    n: int
    mean_x: float
    mean_y: float
    var_x: float
    var_y: float
    cov: float
    corr: float


def _finish(n, mean_x, mean_y, sxx, syy, sxy):
    if n < 2:
        return FloatStats(n, mean_x, mean_y, nan, nan, nan, nan)
    corr = sxy / (sqrt(sxx) * sqrt(syy)) if sxx > 0.0 and syy > 0.0 else nan
    return FloatStats(n, mean_x, mean_y, sxx / (n - 1), syy / (n - 1), sxy / (n - 1), corr)


def _as_floats(xs, ys):
    xs = [float(x) for x in xs]
    ys = [float(y) for y in ys]
    if len(xs) != len(ys):
        raise ValueError("series must be aligned (same length)")
    if not xs:
        raise ValueError("empty series")
    return xs, ys


def naive(xs, ys):
    xs, ys = _as_floats(xs, ys)
    n = len(xs)
    sx = sy = qx = qy = qxy = 0.0
    for x, y in zip(xs, ys):
        sx += x
        sy += y
        qx += x * x
        qy += y * y
        qxy += x * y
    return _finish(n, sx / n, sy / n, qx - sx * sx / n, qy - sy * sy / n, qxy - sx * sy / n)


def two_pass(xs, ys):
    xs, ys = _as_floats(xs, ys)
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    ex = ey = sxx = syy = sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        ex += dx
        ey += dy
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    # correction for the rounding error in the computed means
    return _finish(n, mx, my, sxx - ex * ex / n, syy - ey * ey / n, sxy - ex * ey / n)


def welford(xs, ys):
    xs, ys = _as_floats(xs, ys)
    n = 0
    mx = my = sxx = syy = sxy = 0.0
    for x, y in zip(xs, ys):
        n += 1
        dx = x - mx
        dy = y - my
        mx += dx / n
        my += dy / n
        sxx += dx * (x - mx)
        syy += dy * (y - my)
        sxy += dx * (y - my)
    return _finish(n, mx, my, sxx, syy, sxy)


def _combine(left, right):
    """Chan-Golub-LeVeque combination of two disjoint blocks, each given as
    (count, sum_x, sum_y, sxx, syy, sxy)."""
    m, tx1, ty1, sxx1, syy1, sxy1 = left
    n, tx2, ty2, sxx2, syy2, sxy2 = right
    w = m / (n * (m + n))
    gx = (n / m) * tx1 - tx2
    gy = (n / m) * ty1 - ty2
    return (
        m + n, tx1 + tx2, ty1 + ty2,
        sxx1 + sxx2 + w * gx * gx,
        syy1 + syy2 + w * gy * gy,
        sxy1 + sxy2 + w * gx * gy,
    )


def _pairwise(xs, ys, lo, hi):
    if hi - lo == 1:
        return 1, xs[lo], ys[lo], 0.0, 0.0, 0.0
    mid = (lo + hi) // 2
    return _combine(_pairwise(xs, ys, lo, mid), _pairwise(xs, ys, mid, hi))


def pairwise(xs, ys):
    xs, ys = _as_floats(xs, ys)
    n, tx, ty, sxx, syy, sxy = _pairwise(xs, ys, 0, len(xs))
    return _finish(n, tx / n, ty / n, sxx, syy, sxy)


def _block(xs, ys):
    f = two_pass(xs, ys)
    n = f.n
    if n == 1:
        return 1, xs[0], ys[0], 0.0, 0.0, 0.0
    return n, sum(xs), sum(ys), f.var_x * (n - 1), f.var_y * (n - 1), f.cov * (n - 1)


def partitioned(xs, ys, cuts, order=None):
    """A float64 map-reduce: corrected two-pass statistics per block, blocks
    combined left to right in the given order (default: natural order). This
    is how a partitioned or parallel job computes the same quantity.

    ``cuts`` are the interior split points; ``order`` is a permutation of the
    block indices.
    """
    xs, ys = _as_floats(xs, ys)
    bounds = list(zip([0, *cuts], [*cuts, len(xs)]))
    blocks = [_block(xs[a:b], ys[a:b]) for a, b in bounds]
    if order is not None:
        blocks = [blocks[i] for i in order]
    acc = blocks[0]
    for b in blocks[1:]:
        acc = _combine(acc, b)
    n, tx, ty, sxx, syy, sxy = acc
    return _finish(n, tx / n, ty / n, sxx, syy, sxy)


ALGORITHMS = {
    "naive": naive,
    "two_pass": two_pass,
    "welford": welford,
    "pairwise": pairwise,
}
STABLE = ("two_pass", "welford", "pairwise")
