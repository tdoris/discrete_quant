"""Exact rational numbers for the finance package.

``Rational`` is a strict subclass of ``fractions.Fraction``, the number type
of the foundation (``dcm``). Being a Fraction, a Rational is accepted as it
is by every foundation routine, and a Fraction returned by one is accepted
here. What the subclass adds is strictness inside arithmetic: a float or a
bool is refused by every operator, including ``==``, where a plain Fraction
would silently return a float.

Values are in canonical form (positive denominator, gcd 1).
"""

import re
from fractions import Fraction

from ..dcm.core import Ordering, ordering_of
from ..dcm.scalar import semiring as _semiring
from ..dcm.scalar.modular import round_fraction
from .errors import StrictTypeError
from .strict import require_int

__all__ = ["Ordering", "Rational", "compare_rational", "div_round_half_even"]

_DECIMAL_RE = re.compile(r"([+-]?)(\d+)(?:\.(\d+))?")


def _ordering(diff):
    return ordering_of(diff)


def div_round_half_even(num, den):
    """Nearest integer to num/den, ties to even. Correct for negative num."""
    require_int(num, "num")
    require_int(den, "den")
    if den <= 0:
        raise ValueError("den must be positive")
    return round_fraction(Fraction(num, den), "half_even")[0]


def _wrap(f):
    """A Fraction in lowest terms as a Rational, without a second gcd. Only
    for Fractions built here from validated operands."""
    return Rational._from_coprime_ints(f.numerator, f.denominator)


def _adopt(f):
    """A foreign Fraction as a Rational. Its components must be Python ints:
    a Fraction can be built over numpy integers, which overflow silently."""
    if type(f.numerator) is not int or type(f.denominator) is not int:
        raise StrictTypeError("a Fraction must hold Python ints to enter exact arithmetic")
    return Rational._from_coprime_ints(f.numerator, f.denominator)


def _binary(name, reflected=False):
    op = getattr(Fraction, name)

    def method(self, other):
        o = Rational._coerce(other)
        if o is None:
            return NotImplemented
        return _wrap(op(o, self) if reflected else op(self, o))

    return method


def _relation(name):
    op = getattr(Fraction, name)

    def method(self, other):
        o = Rational._coerce(other)
        if o is None:
            return NotImplemented
        return op(self, o)

    return method


class Rational(Fraction):
    __slots__ = ()

    def __new__(cls, num=0, den=1):
        require_int(num, "num")
        require_int(den, "den")
        if den == 0:
            raise ZeroDivisionError("Rational with zero denominator")
        return super().__new__(cls, num, den)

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
        return f if isinstance(f, Rational) else _adopt(f)

    @classmethod
    def from_float(cls, value):
        raise StrictTypeError("a Rational is never built from a float")

    @classmethod
    def from_decimal(cls, value):
        raise StrictTypeError("use from_decimal_str: a Rational is built from ints or exact text")

    def as_fraction(self):
        return Fraction(self.numerator, self.denominator)

    def to_float(self):
        """Explicit float conversion, for the reporting/ML boundary only."""
        return self.numerator / self.denominator

    def __float__(self):
        raise StrictTypeError("no implicit float conversion: use to_float() at the boundary")

    # -- accessors -----------------------------------------------------------

    @property
    def num(self):
        return self.numerator

    @property
    def den(self):
        return self.denominator

    @property
    def sign(self):
        n = self.numerator
        return (n > 0) - (n < 0)

    def is_integer(self):
        return self.denominator == 1

    def floor(self):
        return self.numerator // self.denominator

    def round_half_even(self):
        return round_fraction(self, "half_even")[0]

    def reciprocal(self):
        return Rational(self.denominator, self.numerator)

    # -- arithmetic ----------------------------------------------------------

    @staticmethod
    def _coerce(other):
        """A Rational for an int or any Fraction; None for a foreign type.
        Floats and bools are refused outright."""
        if isinstance(other, Rational):
            return other
        if isinstance(other, Fraction):
            return _adopt(other)
        if type(other) is int:
            return _wrap(Fraction(other))
        if isinstance(other, (float, bool)):
            raise StrictTypeError(
                f"{type(other).__name__} is not allowed in exact arithmetic"
            )
        return None

    __add__ = _binary("__add__")
    __radd__ = _binary("__add__", reflected=True)
    __sub__ = _binary("__sub__")
    __rsub__ = _binary("__sub__", reflected=True)
    __mul__ = _binary("__mul__")
    __rmul__ = _binary("__mul__", reflected=True)
    __truediv__ = _binary("__truediv__")
    __rtruediv__ = _binary("__truediv__", reflected=True)
    __mod__ = _binary("__mod__")
    __rmod__ = _binary("__mod__", reflected=True)

    def __floordiv__(self, other):
        o = Rational._coerce(other)
        return NotImplemented if o is None else Fraction.__floordiv__(self, o)

    def __rfloordiv__(self, other):
        o = Rational._coerce(other)
        return NotImplemented if o is None else Fraction.__floordiv__(o, self)

    def __divmod__(self, other):
        o = Rational._coerce(other)
        if o is None:
            return NotImplemented
        q, r = Fraction.__divmod__(self, o)
        return q, _wrap(r)

    def __rdivmod__(self, other):
        o = Rational._coerce(other)
        return NotImplemented if o is None else divmod(o, self)

    def __round__(self, ndigits=None):
        """Nearest integer (ties to even), or the nearest multiple of
        10**-ndigits as a Rational."""
        if ndigits is None:
            return Fraction.__round__(self)
        require_int(ndigits, "ndigits")
        return _wrap(Fraction.__round__(self, ndigits))

    def limit_denominator(self, max_denominator=1000000):
        require_int(max_denominator, "max_denominator")
        return _wrap(Fraction.limit_denominator(self, max_denominator))

    def __pow__(self, exponent):
        require_int(exponent, "exponent")
        return _wrap(Fraction.__pow__(self, exponent))

    def __rpow__(self, base):
        raise StrictTypeError("a Rational exponent has no exact value in general")

    def __neg__(self):
        return _wrap(Fraction.__neg__(self))

    def __pos__(self):
        return self

    def __abs__(self):
        return _wrap(Fraction.__abs__(self))

    # -- comparison ----------------------------------------------------------

    __eq__ = _relation("__eq__")
    __lt__ = _relation("__lt__")
    __le__ = _relation("__le__")
    __gt__ = _relation("__gt__")
    __ge__ = _relation("__ge__")
    __hash__ = Fraction.__hash__

    def __reduce__(self):
        return (Rational, (self.numerator, self.denominator))

    def __setstate__(self, state):
        """Load a pickle written when Rational was a standalone class with
        ``_num`` and ``_den`` slots."""
        slots = state[1] if isinstance(state, tuple) else state
        value = Rational(slots["_num"], slots["_den"])
        self._numerator, self._denominator = value.numerator, value.denominator

    def __repr__(self):
        return f"Rational({self.numerator}, {self.denominator})"

    def __str__(self):
        return str(self.numerator) if self.denominator == 1 else f"{self.numerator}/{self.denominator}"


def semiring_for(*collections):
    """The foundation semiring in which to combine the given values: the
    integers when every value is an int (so results stay ints), otherwise
    the rationals."""
    for values in collections:
        for x in values:
            if type(x) is not int:
                return _semiring.RATIONAL
    return _semiring.INTEGER


def compare_rational(a, b):
    """Exact three-way comparison of two rationals (or ints)."""
    a = Rational._coerce(a)
    b = Rational._coerce(b)
    if a is None or b is None:
        raise StrictTypeError("compare_rational expects Rational or int")
    return ordering_of((a > b) - (a < b))
