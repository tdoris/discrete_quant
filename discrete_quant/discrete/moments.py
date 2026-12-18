"""Mergeable integer sufficient statistics for two aligned series.

For integer observations (x_i, y_i) the accumulator keeps

    n, sx = sum x, sy = sum y, qx = sum x^2, qy = sum y^2, qxy = sum x*y

and derives

    A = n*qx - sx^2,   B = n*qy - sy^2,   C = n*qxy - sx*sy.

Then variance = A / (n(n-1)), covariance = C / (n(n-1)), the OLS slope of y on
x is C / A and Pearson correlation is C / sqrt(A*B). Updates, removals and
merges are integer additions, so results are independent of partitioning and
evaluation order.

Inputs are typically ``ScaledInt.value`` at a declared scale. Scale is applied
only at read-out: pass ``scale`` to the variance/covariance accessors.
Correlation and its predicates are scale-invariant.
"""

from collections import deque
from typing import NamedTuple

from ..dcm.stats.sufficient import Correlation
from .errors import StrictTypeError, UndefinedError
from .radical import RadicalRatio
from .rational import Rational
from .strict import require_int


class Moments:
    __slots__ = ("n", "sx", "sy", "qx", "qy", "qxy")

    def __init__(self):
        self.n = self.sx = self.sy = self.qx = self.qy = self.qxy = 0

    @classmethod
    def from_pairs(cls, xs, ys):
        xs, ys = list(xs), list(ys)
        if len(xs) != len(ys):
            raise ValueError("series must be aligned (same length)")
        m = cls()
        for x, y in zip(xs, ys):
            m.update(x, y)
        return m

    def copy(self):
        m = Moments()
        m.merge(self)
        return m

    # -- accumulation --------------------------------------------------------

    def update(self, x, y):
        require_int(x, "x")
        require_int(y, "y")
        self.n += 1
        self.sx += x
        self.sy += y
        self.qx += x * x
        self.qy += y * y
        self.qxy += x * y

    def remove(self, x, y):
        """Remove a previously added observation (rolling windows). The caller
        is responsible for (x, y) having actually been added."""
        require_int(x, "x")
        require_int(y, "y")
        if self.n == 0:
            raise ValueError("cannot remove from an empty accumulator")
        self.n -= 1
        self.sx -= x
        self.sy -= y
        self.qx -= x * x
        self.qy -= y * y
        self.qxy -= x * y

    def merge(self, other):
        """Add the statistics of a disjoint block in place."""
        if not isinstance(other, Moments):
            raise StrictTypeError("merge expects Moments")
        other._state()
        self.n += other.n
        self.sx += other.sx
        self.sy += other.sy
        self.qx += other.qx
        self.qy += other.qy
        self.qxy += other.qxy

    def __add__(self, other):
        if not isinstance(other, Moments):
            return NotImplemented
        m = self.copy()
        m.merge(other)
        return m

    def _key(self):
        return (self.n, self.sx, self.sy, self.qx, self.qy, self.qxy)

    def __eq__(self, other):
        if not isinstance(other, Moments):
            return NotImplemented
        return self._key() == other._key()

    __hash__ = None  # mutable

    def __repr__(self):
        return "Moments(n={}, sx={}, sy={}, qx={}, qy={}, qxy={})".format(*self._key())

    # -- integer numerators --------------------------------------------------

    def _state(self):
        """The sufficient statistics, checked: fields are plain attributes, so
        a float assigned from outside is caught here, before any arithmetic."""
        key = self._key()
        for value in key:
            require_int(value, "accumulator state")
        return key

    @property
    def A(self):
        n, sx, _, qx, _, _ = self._state()
        return n * qx - sx * sx

    @property
    def B(self):
        n, _, sy, _, qy, _ = self._state()
        return n * qy - sy * sy

    @property
    def C(self):
        n, sx, sy, _, _, qxy = self._state()
        return n * qxy - sx * sy

    # -- exact read-outs -----------------------------------------------------

    def _need(self, n_min, what):
        self._state()
        if self.n < n_min:
            raise UndefinedError(f"{what} requires n >= {n_min}, have n = {self.n}")

    @staticmethod
    def _scale(scale):
        require_int(scale, "scale")
        if scale <= 0:
            raise ValueError("scale must be positive")
        return scale

    def mean_x(self, scale=1):
        self._need(1, "mean")
        return Rational(self.sx, self.n * self._scale(scale))

    def mean_y(self, scale=1):
        self._need(1, "mean")
        return Rational(self.sy, self.n * self._scale(scale))

    def variance_x(self, scale=1):
        """Sample variance A / (n (n-1) scale^2)."""
        self._need(2, "sample variance")
        return Rational(self.A, self.n * (self.n - 1) * self._scale(scale) ** 2)

    def variance_y(self, scale=1):
        self._need(2, "sample variance")
        return Rational(self.B, self.n * (self.n - 1) * self._scale(scale) ** 2)

    def covariance(self, scale_x=1, scale_y=1):
        """Sample covariance C / (n (n-1) scale_x scale_y)."""
        self._need(2, "sample covariance")
        return Rational(
            self.C, self.n * (self.n - 1) * self._scale(scale_x) * self._scale(scale_y)
        )

    def volatility_x(self, scale=1):
        """Sample standard deviation, kept as an exact radical."""
        return RadicalRatio.sqrt_of(self.variance_x(scale))

    def volatility_y(self, scale=1):
        return RadicalRatio.sqrt_of(self.variance_y(scale))

    @property
    def correlation_defined(self):
        return self.n >= 2 and self.A > 0 and self.B > 0

    def _need_correlation(self):
        self._need(2, "correlation")
        if self.A == 0 or self.B == 0:
            raise UndefinedError("correlation is undefined for a zero-variance series")

    def correlation(self):
        """Pearson correlation C / sqrt(A*B) as an exact radical."""
        self._need_correlation()
        c = self.C
        return RadicalRatio((c > 0) - (c < 0), Rational(c * c, self.A * self.B))

    def slope(self):
        """OLS slope of y on x, C / A. For scaled inputs multiply by
        scale_x / scale_y to return to unscaled units."""
        self._need(2, "OLS slope")
        if self.A == 0:
            raise UndefinedError("OLS slope is undefined when x has zero variance")
        return Rational(self.C, self.A)


def _threshold(threshold):
    t = Rational._coerce(threshold)
    if t is None:
        raise StrictTypeError("threshold must be a Rational or int")
    return t


def _correlation(moments):
    """The foundation's exact correlation object C / sqrt(A B) for a set of
    moments, after this package's own check that it is defined."""
    moments.correlation()      # Moments and RationalMoments both raise UndefinedError here
    return Correlation(moments.C, moments.A, moments.B)


def correlation_above(moments, threshold):
    """Exact predicate ``rho > threshold`` (strict), with no square root.

    For threshold a/b >= 0:  rho > a/b  iff  C > 0 and b^2 C^2 > a^2 A B.
    For threshold a/b <  0:  rho > a/b  iff  C >= 0 or b^2 C^2 < a^2 A B.
    Raises ``UndefinedError`` when the correlation itself is undefined.
    """
    return _correlation(moments).exceeds(_threshold(threshold))


def compare_correlation(moments, threshold):
    """Three-way exact comparison of rho with a rational threshold."""
    return _correlation(moments).compare_to(_threshold(threshold))


def compare_correlations(m1, m2):
    """Three-way exact comparison of two correlations."""
    return _correlation(m1).compare(_correlation(m2))


class RollingMoments:
    """Fixed-length rolling window: add the new observation, subtract the
    expired one. Exactly equal to recomputing from the window contents."""

    def __init__(self, window):
        require_int(window, "window")
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.moments = Moments()
        self._buffer = deque()

    def update(self, x, y):
        self.moments.update(x, y)
        self._buffer.append((x, y))
        if len(self._buffer) > self.window:
            self.moments.remove(*self._buffer.popleft())

    @property
    def full(self):
        return len(self._buffer) == self.window


class BitBounds(NamedTuple):
    sums: int        # |sx|, |sy|            <= n M
    squares: int     # qx, qy, |qxy|         <= n M^2
    numerators: int  # A, B, |C|             <= n^2 M^2
    predicate: int   # C^2, A*B              <= n^4 M^4 (before threshold factors)


def moment_bit_bounds(n, max_abs):
    """Magnitude bits needed for n observations with |x|, |y| <= max_abs.

    Sizing aid for fixed-width ports; Python ints do not overflow.
    """
    require_int(n, "n")
    require_int(max_abs, "max_abs")
    if n <= 0 or max_abs <= 0:
        raise ValueError("n and max_abs must be positive")
    nm2 = n * max_abs * max_abs
    return BitBounds(
        sums=(n * max_abs).bit_length(),
        squares=nm2.bit_length(),
        numerators=(n * nm2).bit_length(),
        predicate=((n * nm2) ** 2).bit_length(),
    )


class RationalMoments:
    """Exact moments of two aligned series of ``Rational`` observations.

    The un-quantised reference: same algebra as ``Moments`` with rational
    sums. Denominators grow with the number of distinct observation
    denominators, so this is an oracle for measuring quantisation error, not a
    production accumulator.
    """

    __slots__ = ("n", "sx", "sy", "qx", "qy", "qxy")

    def __init__(self):
        self.n = 0
        self.sx = self.sy = self.qx = self.qy = self.qxy = Rational(0)

    @classmethod
    def from_pairs(cls, xs, ys):
        xs, ys = list(xs), list(ys)
        if len(xs) != len(ys):
            raise ValueError("series must be aligned (same length)")
        m = cls()
        for x, y in zip(xs, ys):
            m.update(x, y)
        return m

    def update(self, x, y):
        if not isinstance(x, Rational) or not isinstance(y, Rational):
            raise StrictTypeError("RationalMoments observations must be Rational")
        self.n += 1
        self.sx += x
        self.sy += y
        self.qx += x * x
        self.qy += y * y
        self.qxy += x * y

    @property
    def A(self):
        return self.qx * self.n - self.sx * self.sx

    @property
    def B(self):
        return self.qy * self.n - self.sy * self.sy

    @property
    def C(self):
        return self.qxy * self.n - self.sx * self.sy

    def _need(self, n_min, what):
        if self.n < n_min:
            raise UndefinedError(f"{what} requires n >= {n_min}, have n = {self.n}")

    def mean_x(self):
        self._need(1, "mean")
        return self.sx / self.n

    def mean_y(self):
        self._need(1, "mean")
        return self.sy / self.n

    def variance_x(self):
        self._need(2, "sample variance")
        return self.A / (self.n * (self.n - 1))

    def variance_y(self):
        self._need(2, "sample variance")
        return self.B / (self.n * (self.n - 1))

    def covariance(self):
        self._need(2, "sample covariance")
        return self.C / (self.n * (self.n - 1))

    def volatility_x(self):
        return RadicalRatio.sqrt_of(self.variance_x())

    def volatility_y(self):
        return RadicalRatio.sqrt_of(self.variance_y())

    def correlation(self):
        self._need(2, "correlation")
        a, b, c = self.A, self.B, self.C
        if a == 0 or b == 0:
            raise UndefinedError("correlation is undefined for a zero-variance series")
        return RadicalRatio(c.sign, c * c / (a * b))
