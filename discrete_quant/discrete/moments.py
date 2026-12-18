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
only at read-out. Correlation and its predicates are scale-invariant.

The integers do not say what scale they are at, so an accumulator can carry
a schema (``pair_schema``, or any two-field integer ``dcm.stats.schema.Schema``)
naming the two series with their units and scales, the encoding, the
missing-data policy and the population. With a schema:

  * ``merge`` and ``+`` refuse an accumulator whose schema differs, or that
    has none: basis-point returns do not merge with hundredths of a basis
    point. ``SchemaError`` says what differs.
  * ``update_scaled`` and ``from_scaled`` take ``ScaledInt`` observations and
    check each scale.
  * the read-outs use the declared scales; an explicit ``scale`` that
    disagrees raises ``ScaleMismatchError``.
  * ``rescaled`` converts exactly to a finer scale.

Without a schema an accumulator behaves as before: the caller passes
``scale`` at read-out and is responsible for what is merged.

``Moments`` is the two-column, integer-only case of the foundation's
``dcm.stats.sufficient.Gram``, kept as its own class because six integer
additions per observation are the hot path of the studies and the native
kernels fill these fields directly. The two hold the same numbers:
``to_gram`` and ``from_gram`` convert exactly, with the schema, and the
tests check that merging, removal and every read-out agree.
"""

from collections import deque
from typing import NamedTuple

from ..dcm.stats.schema import INTEGER, Field, Schema, SchemaError, require_same
from ..dcm.stats.sufficient import Correlation, Gram
from .errors import ScaleMismatchError, StrictTypeError, UndefinedError
from .radical import RadicalRatio
from .rational import Rational
from .strict import require_int


def integer_schema(schema, width=None):
    """Check a schema for an integer accumulator: ``width`` fields, the
    integer domain and whole-number scales. Returns it (None passes)."""
    if schema is None:
        return None
    if not isinstance(schema, Schema):
        raise StrictTypeError("schema must be a dcm.stats.schema.Schema")
    if width is not None and len(schema) != width:
        raise SchemaError(f"the schema has {len(schema)} fields, expected {width}")
    if schema.domain != INTEGER:
        raise SchemaError("an integer accumulator needs a schema with the integer domain")
    if any(s.denominator != 1 for s in schema.scales):
        raise SchemaError("an integer accumulator needs whole-number scales")
    return schema


def pair_schema(scale_x, scale_y=None, names=("x", "y"), unit="", encoding="",
                missing="complete", population=""):
    """The schema of two integer series held at the given scales
    (``scale_y`` defaults to ``scale_x``)."""
    require_int(scale_x, "scale_x")
    scale_y = scale_x if scale_y is None else require_int(scale_y, "scale_y")
    nx, ny = names
    return Schema((Field(nx, unit, scale_x), Field(ny, unit, scale_y)), INTEGER,
                  encoding, missing, population)


def _scaled_value(v, scale, what):
    # ScaledInt lives in returns.py, which this module does not import
    if not hasattr(v, "scale") or not hasattr(v, "value") or type(v.scale) is not int:
        raise StrictTypeError(f"{what} must be a ScaledInt, got {type(v).__name__}")
    if v.scale != scale:
        raise ScaleMismatchError(f"{what} has scale {v.scale}; the accumulator holds scale {scale}")
    return v.value


class Moments:
    __slots__ = ("n", "sx", "sy", "qx", "qy", "qxy", "schema")

    def __init__(self, schema=None):
        self.n = self.sx = self.sy = self.qx = self.qy = self.qxy = 0
        self.schema = integer_schema(schema, 2)

    @classmethod
    def from_pairs(cls, xs, ys, schema=None):
        xs, ys = list(xs), list(ys)
        if len(xs) != len(ys):
            raise ValueError("series must be aligned (same length)")
        m = cls(schema)
        for x, y in zip(xs, ys):
            m.update(x, y)
        return m

    @classmethod
    def from_scaled(cls, xs, ys, **labels):
        """From two aligned series of ``ScaledInt``. The schema is taken
        from the scales of the first pair (``labels`` are passed to
        ``pair_schema``); every later value must have the same scale."""
        xs, ys = list(xs), list(ys)
        if len(xs) != len(ys):
            raise ValueError("series must be aligned (same length)")
        if not xs:
            raise ValueError("no observations: the scales are unknown")
        for v in (xs[0], ys[0]):
            _scaled_value(v, getattr(v, "scale", None), "an observation")
        m = cls(pair_schema(xs[0].scale, ys[0].scale, **labels))
        for x, y in zip(xs, ys):
            m.update_scaled(x, y)
        return m

    def copy(self):
        m = Moments(self.schema)
        m.merge(self)
        return m

    # -- the foundation's form ------------------------------------------------

    def to_gram(self):
        """The same statistics as a two-column foundation ``Gram``, with
        the schema if there is one. Its evidence is NONE: this class does
        not track how its fields were filled, so the foundation decides
        definiteness itself when something needs it."""
        n, sx, sy, qx, qy, qxy = self._state()
        self._declared()
        return Gram.untrusted(n, [sx, sy], [[qx, qxy], [qxy, qy]], self.schema)

    @classmethod
    def from_gram(cls, gram, x=0, y=1):
        """The moments of two distinct columns (indices or field names) of
        a foundation ``Gram`` whose statistics for them are integers."""
        if not isinstance(gram, Gram):
            raise StrictTypeError("from_gram expects a dcm Gram")
        pair = gram.select([x, y])
        values = [pair.n, *pair.sums, pair.cross[0][0], pair.cross[1][1], pair.cross[0][1]]
        if any(v.denominator != 1 for v in values):
            raise StrictTypeError("the statistics of these columns are not integers")
        m = cls(pair.schema)
        m.n, m.sx, m.sy, m.qx, m.qy, m.qxy = (int(v) for v in values)
        return m

    # -- schema ---------------------------------------------------------------

    def __setstate__(self, state):
        """Also loads a pickle written before the schema slot existed."""
        slots = state[1] if isinstance(state, tuple) else state
        self.schema = None
        for name, value in slots.items():
            setattr(self, name, value)

    def _declared(self):
        """The declared (scale_x, scale_y), or None without a schema."""
        self.schema = integer_schema(self.schema, 2)
        if self.schema is None:
            return None
        sx, sy = self.schema.scales
        return int(sx), int(sy)

    def _read_scale(self, scale, axis):
        """The scale for a read-out: the declared one, which an explicit
        argument may repeat but not contradict; 1 with no schema."""
        declared = self._declared()
        if scale is None:
            return 1 if declared is None else declared[axis]
        scale = self._scale(scale)
        if declared is not None and scale != declared[axis]:
            raise ScaleMismatchError(
                f"scale {scale} was asked for; the schema declares {declared[axis]}")
        return scale

    def rescaled(self, scale_x=None, scale_y=None):
        """The moments of the same observations held at finer scales. Each
        new scale must be a multiple of the declared one, so that the
        result is still integer; a coarser scale would need rounding of
        the observations, which the moments cannot supply."""
        declared = self._declared()
        if declared is None:
            raise SchemaError("moments without a schema have no scales to convert")
        new = [d if s is None else self._scale(s) for s, d in zip((scale_x, scale_y), declared)]
        if any(s % d for s, d in zip(new, declared)):
            raise ScaleMismatchError(
                f"scales {tuple(new)} are not multiples of the declared {declared}")
        fx, fy = (s // d for s, d in zip(new, declared))
        nx, ny = self.schema.names
        m = Moments(integer_schema(self.schema.rescale({nx: new[0], ny: new[1]})[0], 2))
        n, sx, sy, qx, qy, qxy = self._state()
        m.n, m.sx, m.sy = n, sx * fx, sy * fy
        m.qx, m.qy, m.qxy = qx * fx * fx, qy * fy * fy, qxy * fx * fy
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

    def update_scaled(self, x, y):
        """Add one observation given as two ``ScaledInt``; their scales must
        be the declared ones."""
        declared = self._declared()
        if declared is None:
            raise SchemaError("update_scaled needs a schema: build the accumulator with one")
        self.update(_scaled_value(x, declared[0], "x"), _scaled_value(y, declared[1], "y"))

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
        """Add the statistics of a disjoint block in place. The block must
        have the same schema, or none if this accumulator has none."""
        if not isinstance(other, Moments):
            raise StrictTypeError("merge expects Moments")
        other._state()
        self._declared()
        other._declared()
        require_same(self.schema, other.schema, "moments")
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
        return self._key() == other._key() and self.schema == other.schema

    __hash__ = None  # mutable

    def __repr__(self):
        text = "Moments(n={}, sx={}, sy={}, qx={}, qy={}, qxy={}".format(*self._key())
        if self.schema is None:
            return text + ")"
        return text + ", fields={})".format(
            ", ".join(f"{f.name}/{f.scale}" for f in self.schema.fields))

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

    def mean_x(self, scale=None):
        self._need(1, "mean")
        return Rational(self.sx, self.n * self._read_scale(scale, 0))

    def mean_y(self, scale=None):
        self._need(1, "mean")
        return Rational(self.sy, self.n * self._read_scale(scale, 1))

    def variance_x(self, scale=None):
        """Sample variance A / (n (n-1) scale^2)."""
        self._need(2, "sample variance")
        return Rational(self.A, self.n * (self.n - 1) * self._read_scale(scale, 0) ** 2)

    def variance_y(self, scale=None):
        self._need(2, "sample variance")
        return Rational(self.B, self.n * (self.n - 1) * self._read_scale(scale, 1) ** 2)

    def covariance(self, scale_x=None, scale_y=None):
        """Sample covariance C / (n (n-1) scale_x scale_y)."""
        self._need(2, "sample covariance")
        return Rational(
            self.C,
            self.n * (self.n - 1) * self._read_scale(scale_x, 0) * self._read_scale(scale_y, 1)
        )

    def volatility_x(self, scale=None):
        """Sample standard deviation, kept as an exact radical."""
        return RadicalRatio.sqrt_of(self.variance_x(scale))

    def volatility_y(self, scale=None):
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

    def slope_in_units(self):
        """OLS slope of y on x in unscaled units: (C / A) * scale_x / scale_y
        with the declared scales."""
        declared = self._declared()
        if declared is None:
            raise SchemaError("moments without a schema have no scales; use slope()")
        return self.slope() * Rational(declared[0], declared[1])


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

    def __init__(self, window, schema=None):
        require_int(window, "window")
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.moments = Moments(schema)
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
