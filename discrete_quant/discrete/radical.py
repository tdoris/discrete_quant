"""Signed square roots of rationals, kept symbolic.

A ``RadicalRatio`` is ``sign * sqrt(square)`` with ``square`` a non-negative
``Rational``. That is exactly the shape of a correlation ``C / sqrt(A*B)``, a
volatility ``sqrt(variance)`` or an annualisation factor ``sqrt(252)``.

The type is closed under multiplication and division and totally ordered, all
without evaluating a square root. It is not closed under addition, which is
deliberately unsupported. Use ``bracket`` for a certified rational interval.
"""

from math import isqrt

from .errors import StrictTypeError, UndefinedError
from .rational import Ordering, Rational, compare_rational
from .strict import require_int


class RadicalRatio:
    __slots__ = ("_sign", "_square")

    def __init__(self, sign, square):
        require_int(sign, "sign")
        if not isinstance(square, Rational):
            raise StrictTypeError("square must be a Rational")
        if sign not in (-1, 0, 1):
            raise ValueError("sign must be -1, 0 or 1")
        if square < 0:
            raise ValueError("square must be non-negative")
        if (sign == 0) != (square == 0):
            raise ValueError("sign is zero exactly when square is zero")
        self._sign = sign
        self._square = square

    @classmethod
    def from_rational(cls, r):
        r = Rational._coerce(r)
        if r is None:
            raise StrictTypeError("from_rational expects Rational or int")
        return cls(r.sign, r * r)

    @classmethod
    def sqrt_of(cls, r):
        """The non-negative square root of a non-negative rational."""
        r = Rational._coerce(r)
        if r is None:
            raise StrictTypeError("sqrt_of expects Rational or int")
        if r < 0:
            raise UndefinedError("square root of a negative rational")
        return cls(r.sign, r)

    @classmethod
    def ratio(cls, num, radicand):
        """``num / sqrt(radicand)`` for integer num and positive integer radicand."""
        require_int(num, "num")
        require_int(radicand, "radicand")
        if radicand <= 0:
            raise UndefinedError("radicand must be positive")
        return cls((num > 0) - (num < 0), Rational(num * num, radicand))

    @property
    def sign(self):
        return self._sign

    @property
    def square(self):
        return self._square

    # -- algebra -------------------------------------------------------------

    @staticmethod
    def _coerce(other):
        if isinstance(other, RadicalRatio):
            return other
        r = Rational._coerce(other)  # raises StrictTypeError on float
        if r is None:
            return None
        return RadicalRatio(r.sign, r * r)

    def __mul__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return RadicalRatio(self._sign * o._sign, self._square * o._square)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        if o._sign == 0:
            raise ZeroDivisionError("division by zero RadicalRatio")
        return RadicalRatio(self._sign * o._sign, self._square / o._square)

    def __rtruediv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o / self

    def __neg__(self):
        return RadicalRatio(-self._sign, self._square)

    def __abs__(self):
        return RadicalRatio(abs(self._sign), self._square)

    # -- exact ordering ------------------------------------------------------

    def compare(self, other):
        o = self._coerce(other)
        if o is None:
            raise StrictTypeError("cannot compare RadicalRatio with this type")
        if self._sign != o._sign:
            return Ordering.GREATER if self._sign > o._sign else Ordering.LESS
        if self._sign == 0:
            return Ordering.EQUAL
        c = compare_rational(self._square, o._square)
        return c if self._sign > 0 else c.reverse()

    def __eq__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._sign == o._sign and self._square == o._square

    def __hash__(self):
        # equal values must hash equally, and a rational-valued radical
        # compares equal to the corresponding Rational / int
        if self.is_rational():
            return hash(self.to_rational())
        return hash((self._sign, self._square))

    def __lt__(self, other):
        if self._coerce(other) is None:
            return NotImplemented
        return self.compare(other) is Ordering.LESS

    def __le__(self, other):
        if self._coerce(other) is None:
            return NotImplemented
        return self.compare(other) is not Ordering.GREATER

    def __gt__(self, other):
        if self._coerce(other) is None:
            return NotImplemented
        return self.compare(other) is Ordering.GREATER

    def __ge__(self, other):
        if self._coerce(other) is None:
            return NotImplemented
        return self.compare(other) is not Ordering.LESS

    # -- leaving the symbolic form -------------------------------------------

    def is_rational(self):
        p, q = self._square.num, self._square.den
        return isqrt(p) ** 2 == p and isqrt(q) ** 2 == q

    def to_rational(self):
        if not self.is_rational():
            raise UndefinedError(f"{self} is irrational")
        return Rational(self._sign * isqrt(self._square.num), isqrt(self._square.den))

    def bracket(self, resolution):
        """Certified rationals ``(lo, hi)`` with ``lo <= value <= hi`` and
        ``hi - lo <= 1/resolution``. ``lo == hi`` iff the value is rational
        with denominator dividing ``square.den * resolution``."""
        require_int(resolution, "resolution")
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        p, q = self._square.num, self._square.den
        # sqrt(p/q) = sqrt(p*q) / q
        target = p * q * resolution * resolution
        t = isqrt(target)
        den = q * resolution
        lo = Rational(t, den)
        hi = lo if t * t == target else Rational(t + 1, den)
        if self._sign < 0:
            return -hi, -lo
        return lo, hi

    def to_float(self):
        """Explicit float conversion, for the reporting/ML boundary only.

        Takes an integer square root at about 80 bits and divides once, so the
        result is accurate whenever it is representable, even if the square
        itself would overflow or underflow a float."""
        p, q = self._square.num, self._square.den
        if p == 0:
            return 0.0
        k = max(0, 80 - (p * q).bit_length() // 2)
        return self._sign * (isqrt((p * q) << (2 * k)) / (q << k))

    def __repr__(self):
        return f"RadicalRatio({self._sign}, {self._square!r})"

    def __str__(self):
        if self._sign == 0:
            return "0"
        return f"{'-' if self._sign < 0 else ''}sqrt({self._square})"
