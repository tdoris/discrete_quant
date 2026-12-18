"""Exact returns, fixed-point quantisation and discrete log coordinates."""

from math import lcm

from .errors import ScaleMismatchError, StrictTypeError, UndefinedError, UnitMismatchError
from .money import Money
from .rational import Rational, div_round_half_even
from .strict import require_int


def _pair_values(a, b):
    if not isinstance(a, Money) or not isinstance(b, Money):
        raise StrictTypeError("returns are computed from Money values")
    if a.currency != b.currency:
        raise UnitMismatchError(f"cannot form a return from {a.currency} to {b.currency}")
    return a.value, b.value


def gross_return(a, b):
    """G = b / a for a price move a -> b. Both prices must be positive.

    Price-only and unadjusted: G(a,b) * G(b,c) == G(a,c) exactly.
    """
    va, vb = _pair_values(a, b)
    if va <= 0 or vb <= 0:
        raise UndefinedError("gross return requires positive prices")
    return vb / va


def net_return(a, b):
    """r = (b - a) / a for a price move a -> b. Requires a > 0 and b >= 0."""
    va, vb = _pair_values(a, b)
    if va <= 0 or vb < 0:
        raise UndefinedError("net return requires a positive start and non-negative end price")
    return (vb - va) / va


class ScaledInt:
    """Fixed-point value ``value / scale``. The scale is part of the type:
    values with different scales never combine silently."""

    __slots__ = ("_value", "_scale")

    def __init__(self, value, scale):
        require_int(value, "value")
        require_int(scale, "scale")
        if scale <= 0:
            raise ValueError("scale must be positive")
        self._value = value
        self._scale = scale

    @property
    def value(self):
        return self._value

    @property
    def scale(self):
        return self._scale

    def to_rational(self):
        return Rational(self._value, self._scale)

    def _check(self, other):
        if not isinstance(other, ScaledInt):
            raise StrictTypeError(f"expected ScaledInt, got {type(other).__name__}")
        if other._scale != self._scale:
            raise ScaleMismatchError(f"scale {self._scale} vs {other._scale}")

    def __add__(self, other):
        self._check(other)
        return ScaledInt(self._value + other._value, self._scale)

    def __sub__(self, other):
        self._check(other)
        return ScaledInt(self._value - other._value, self._scale)

    def __mul__(self, k):
        require_int(k, "multiplier")
        return ScaledInt(self._value * k, self._scale)

    __rmul__ = __mul__

    def __neg__(self):
        return ScaledInt(-self._value, self._scale)

    def __eq__(self, other):
        if not isinstance(other, ScaledInt):
            return NotImplemented
        return self._value == other._value and self._scale == other._scale

    def __hash__(self):
        return hash((self._value, self._scale))

    def __lt__(self, other):
        self._check(other)
        return self._value < other._value

    def __le__(self, other):
        self._check(other)
        return self._value <= other._value

    def __gt__(self, other):
        self._check(other)
        return self._value > other._value

    def __ge__(self, other):
        self._check(other)
        return self._value >= other._value

    def __repr__(self):
        return f"ScaledInt({self._value}, {self._scale})"


def quantise_return(r, scale):
    """x = round_half_even(scale * r), so that |x/scale - r| <= 1/(2*scale)."""
    if not isinstance(r, Rational):
        raise StrictTypeError("quantise_return expects a Rational")
    require_int(scale, "scale")
    if scale <= 0:
        raise ValueError("scale must be positive")
    return ScaledInt(div_round_half_even(r.num * scale, r.den), scale)


def _floor_log(g_num, g_den, a, b):
    """Largest k >= 0 with (a/b)^k <= g_num/g_den, given g >= 1 and a/b > 1."""

    def at_most_g(k):
        return a**k * g_den <= g_num * b**k

    hi = 1
    while at_most_g(hi):
        hi *= 2
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if at_most_g(mid):
            lo = mid
        else:
            hi = mid
    return lo


def log_bin(g, q):
    """Discrete log coordinate: the integer k with q^k <= g < q^(k+1).

    ``g`` is a positive rational gross factor and ``q > 1`` the grid ratio,
    e.g. ``Rational(10001, 10000)`` for one-basis-point bins. Decided purely by
    integer power comparisons. Floor bins are only approximately additive:
    ``log_bin(g*h) - log_bin(g) - log_bin(h)`` is 0 or 1.
    """
    if not isinstance(g, Rational) or not isinstance(q, Rational):
        raise StrictTypeError("log_bin expects Rationals")
    if g <= 0:
        raise UndefinedError("log_bin requires a positive gross factor")
    if q <= 1:
        raise ValueError("grid ratio q must exceed 1")
    a, b = q.num, q.den
    if g >= 1:
        return _floor_log(g.num, g.den, a, b)
    # g < 1: with h = 1/g > 1, k = -m where m is the smallest m with q^m >= h.
    j = _floor_log(g.den, g.num, a, b)
    exact = a**j * g.num == g.den * b**j
    return -j if exact else -(j + 1)


def log_state(price, anchor, q):
    """Log coordinate of ``price`` relative to a fixed ``anchor`` price.

    Differences of anchored states telescope exactly; sums of independently
    binned returns drift. Always difference anchored states.
    """
    return log_bin(gross_return(anchor, price), q)


def common_denominator(values):
    """Integers ``n_i`` and a positive ``L`` with ``values[i] == n_i / L``.

    Puts a rational series on one exact integer scale, so it can go through
    the integer ``Moments`` accumulator with ``scale=L`` and lose nothing.
    ``L`` is the lcm of the denominators and can be very large.
    """
    values = list(values)
    if not all(isinstance(v, Rational) for v in values):
        raise StrictTypeError("common_denominator expects Rationals")
    scale = lcm(*(v.den for v in values)) if values else 1
    return [v.num * (scale // v.den) for v in values], scale
