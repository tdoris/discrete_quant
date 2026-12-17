"""Exact rational numbers on Python integers.

``Rational`` is the core type; ``fractions.Fraction`` is used only as an
independent oracle in the tests. Values are always stored in canonical form
(positive denominator, gcd 1), so equality and hashing are structural.
Floats are rejected everywhere, including in ``==``.
"""

import re
from enum import IntEnum
from fractions import Fraction
from math import gcd

from .errors import StrictTypeError
from .strict import require_int

_DECIMAL_RE = re.compile(r"([+-]?)(\d+)(?:\.(\d+))?")


class Ordering(IntEnum):
    LESS = -1
    EQUAL = 0
    GREATER = 1

    def reverse(self):
        return Ordering(-self.value)


def _ordering(diff):
    return Ordering((diff > 0) - (diff < 0))


def div_round_half_even(num, den):
    """Nearest integer to num/den, ties to even. Correct for negative num."""
    require_int(num, "num")
    require_int(den, "den")
    if den <= 0:
        raise ValueError("den must be positive")
    q, rem = divmod(num, den)  # floor quotient, 0 <= rem < den
    twice = 2 * rem
    if twice > den or (twice == den and q & 1):
        q += 1
    return q


class Rational:
    __slots__ = ("_num", "_den")

    def __init__(self, num, den=1):
        require_int(num, "num")
        require_int(den, "den")
        if den == 0:
            raise ZeroDivisionError("Rational with zero denominator")
        if den < 0:
            num, den = -num, -den
        g = gcd(num, den)
        if g > 1:
            num //= g
            den //= g
        self._num = num
        self._den = den

    # -- construction / boundary conversions ---------------------------------

    @classmethod
    def from_decimal_str(cls, text):
        """Exact value of a plain decimal literal such as ``"100.03"``."""
        if not isinstance(text, str):
            raise StrictTypeError("from_decimal_str expects a str")
        m = _DECIMAL_RE.fullmatch(text.strip())
        if m is None:
            raise ValueError(f"not a plain decimal literal: {text!r}")
        sign, whole, frac = m.group(1), m.group(2), m.group(3) or ""
        num = int(whole + frac)
        return cls(-num if sign == "-" else num, 10 ** len(frac))

    @classmethod
    def from_fraction(cls, f):
        if not isinstance(f, Fraction):
            raise StrictTypeError("from_fraction expects a Fraction")
        return cls(f.numerator, f.denominator)

    def as_fraction(self):
        return Fraction(self._num, self._den)

    def to_float(self):
        """Explicit float conversion, for the reporting/ML boundary only."""
        return self._num / self._den

    # -- accessors -----------------------------------------------------------

    @property
    def num(self):
        return self._num

    @property
    def den(self):
        return self._den

    @property
    def sign(self):
        return (self._num > 0) - (self._num < 0)

    def is_integer(self):
        return self._den == 1

    def floor(self):
        return self._num // self._den

    def round_half_even(self):
        return div_round_half_even(self._num, self._den)

    def reciprocal(self):
        return Rational(self._den, self._num)

    # -- arithmetic ----------------------------------------------------------

    @staticmethod
    def _coerce(other):
        if isinstance(other, Rational):
            return other
        if type(other) is int:
            return Rational(other)
        if isinstance(other, (float, bool)):
            raise StrictTypeError(
                f"{type(other).__name__} is not allowed in exact arithmetic"
            )
        return None

    def __add__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Rational(self._num * o._den + o._num * self._den, self._den * o._den)

    __radd__ = __add__

    def __sub__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Rational(self._num * o._den - o._num * self._den, self._den * o._den)

    def __rsub__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o - self

    def __mul__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Rational(self._num * o._num, self._den * o._den)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Rational(self._num * o._den, self._den * o._num)

    def __rtruediv__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o / self

    def __pow__(self, exponent):
        require_int(exponent, "exponent")
        if exponent >= 0:
            return Rational(self._num**exponent, self._den**exponent)
        return Rational(self._den**-exponent, self._num**-exponent)

    def __neg__(self):
        return Rational(-self._num, self._den)

    def __pos__(self):
        return self

    def __abs__(self):
        return Rational(abs(self._num), self._den)

    def __bool__(self):
        return self._num != 0

    # -- comparison (cross-products, no division) ----------------------------

    def _diff_sign_num(self, o):
        return self._num * o._den - o._num * self._den

    def __eq__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._num == o._num and self._den == o._den

    def __hash__(self):
        return hash(self._num) if self._den == 1 else hash((self._num, self._den))

    def __lt__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._diff_sign_num(o) < 0

    def __le__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._diff_sign_num(o) <= 0

    def __gt__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._diff_sign_num(o) > 0

    def __ge__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._diff_sign_num(o) >= 0

    def __repr__(self):
        return f"Rational({self._num}, {self._den})"

    def __str__(self):
        return str(self._num) if self._den == 1 else f"{self._num}/{self._den}"


def compare_rational(a, b):
    """Exact three-way comparison of two rationals (or ints)."""
    a = Rational._coerce(a)
    b = Rational._coerce(b)
    if a is None or b is None:
        raise StrictTypeError("compare_rational expects Rational or int")
    return _ordering(a._diff_sign_num(b))
