"""Closed intervals with rational endpoints.

An ``Interval`` is a validity contract: the denoted real number lies in
``[lo, hi]``. Arithmetic is the usual outward-safe interval arithmetic; with
rational endpoints it is exact, so the only widening comes from dependency
(the same quantity used twice) and from explicit ``round_out`` calls.
"""

from fractions import Fraction
from math import isqrt

from ..core import DomainError, Q, StrictTypeError, is_int, is_rational


def floor_to(x, bits):
    """Largest multiple of 2**-bits that is <= x."""
    scale = 1 << bits
    return Fraction((x.numerator * scale) // x.denominator, scale)


def ceil_to(x, bits):
    scale = 1 << bits
    return Fraction(-((-x.numerator * scale) // x.denominator), scale)


def sqrt_floor(x, bits):
    """Largest multiple of 2**-bits whose square is <= x (x >= 0)."""
    if x < 0:
        raise DomainError("square root of a negative number")
    if not isinstance(bits, int) or isinstance(bits, bool) or bits < 0:
        raise DomainError("precision must be a non-negative int")
    scale = 1 << (2 * bits)
    return Fraction(isqrt((x.numerator * scale) // x.denominator), 1 << bits)


def sqrt_ceil(x, bits):
    r = sqrt_floor(x, bits)
    return r if r * r == x else r + Fraction(1, 1 << bits)


class Interval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo = Q(lo)
        hi = lo if hi is None else Q(hi)
        if lo > hi:
            raise DomainError("interval with lo > hi")
        self.lo = lo
        self.hi = hi

    @staticmethod
    def _of(x):
        if isinstance(x, Interval):
            return x
        if is_rational(x):
            return Interval(x)
        raise StrictTypeError(f"cannot use {type(x).__name__} as an interval")

    @property
    def width(self):
        return self.hi - self.lo

    @property
    def midpoint(self):
        return (self.lo + self.hi) / 2

    @property
    def is_point(self):
        return self.lo == self.hi

    def contains(self, x):
        if isinstance(x, Interval):
            return self.lo <= x.lo and x.hi <= self.hi
        x = Q(x)
        return self.lo <= x <= self.hi

    def overlaps(self, other):
        return self.lo <= other.hi and other.lo <= self.hi

    def intersect(self, other):
        lo, hi = max(self.lo, other.lo), min(self.hi, other.hi)
        if lo > hi:
            raise DomainError("empty intersection")
        return Interval(lo, hi)

    def hull(self, other):
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    def round_out(self, bits):
        """The smallest enclosing interval with endpoints on the 2**-bits grid."""
        return Interval(floor_to(self.lo, bits), ceil_to(self.hi, bits))

    def sign(self):
        """1, -1 or 0 when every point has that sign; None when it straddles."""
        if self.lo > 0:
            return 1
        if self.hi < 0:
            return -1
        if self.lo == 0 == self.hi:
            return 0
        return None

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        o = Interval._of(other)
        return Interval(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __sub__(self, other):
        o = Interval._of(other)
        return Interval(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, other):
        return Interval._of(other) - self

    def __mul__(self, other):
        o = Interval._of(other)
        ps = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Interval(min(ps), max(ps))

    __rmul__ = __mul__

    def reciprocal(self):
        if self.lo <= 0 <= self.hi:
            raise DomainError("reciprocal of an interval containing zero")
        return Interval(1 / self.hi, 1 / self.lo)

    def __truediv__(self, other):
        return self * Interval._of(other).reciprocal()

    def __rtruediv__(self, other):
        return Interval._of(other) * self.reciprocal()

    def __pow__(self, n):
        if not is_int(n) or n < 0:
            raise DomainError("interval powers take a non-negative int exponent")
        if n == 0:
            return Interval(1)
        if n % 2 == 1 or self.lo >= 0:
            return Interval(self.lo ** n, self.hi ** n)
        if self.hi <= 0:
            return Interval(self.hi ** n, self.lo ** n)
        return Interval(0, max(self.lo ** n, self.hi ** n))

    def sqrt(self, bits):
        """Enclosure of the square roots of the non-negative part."""
        if self.hi < 0:
            raise DomainError("square root of a negative interval")
        return Interval(sqrt_floor(max(self.lo, Fraction(0)), bits), sqrt_ceil(self.hi, bits))

    def __eq__(self, other):
        return isinstance(other, Interval) and self.lo == other.lo and self.hi == other.hi

    def __hash__(self):
        return hash((self.lo, self.hi))

    def __repr__(self):
        return f"Interval({self.lo}, {self.hi})"
