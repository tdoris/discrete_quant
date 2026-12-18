"""Money as an integer count of a declared quantum.

``Money(10003, Rational(1, 100), "USD")`` is exactly $100.03. Negative amounts
are allowed (signed money); the multiplicative return primitives reject them.
"""

from .errors import StrictTypeError, UnitMismatchError
from .rational import Rational
from .strict import require_int


class Money:
    __slots__ = ("_units", "_quantum", "_currency")

    def __init__(self, units, quantum, currency):
        require_int(units, "units")
        if not isinstance(quantum, Rational):
            raise StrictTypeError("quantum must be a Rational")
        if quantum <= 0:
            raise ValueError("quantum must be positive")
        if not isinstance(currency, str) or not currency:
            raise ValueError("currency must be a non-empty str")
        self._units = units
        self._quantum = quantum
        self._currency = currency

    @classmethod
    def parse(cls, text, quantum, currency):
        """Exact parse of a decimal literal; rejects values off the quantum."""
        units = Rational.from_decimal_str(text) / quantum
        if not units.is_integer():
            raise ValueError(f"{text!r} is not a multiple of quantum {quantum}")
        return cls(units.num, quantum, currency)

    @property
    def units(self):
        return self._units

    @property
    def quantum(self):
        return self._quantum

    @property
    def currency(self):
        return self._currency

    @property
    def value(self):
        """Exact amount in currency units."""
        return self._quantum * self._units

    def rescale(self, quantum):
        """Re-express on another quantum; fails unless the result is exact."""
        units = self.value / quantum
        if not units.is_integer():
            raise ValueError(f"{self} is not a multiple of quantum {quantum}")
        return Money(units.num, quantum, self._currency)

    def _check(self, other):
        if not isinstance(other, Money):
            raise StrictTypeError(
                f"expected Money, got {type(other).__name__}"
            )
        if other._currency != self._currency or other._quantum != self._quantum:
            raise UnitMismatchError(
                f"cannot combine {self._currency}@{self._quantum} "
                f"with {other._currency}@{other._quantum}"
            )

    def __add__(self, other):
        self._check(other)
        return Money(self._units + other._units, self._quantum, self._currency)

    def __sub__(self, other):
        self._check(other)
        return Money(self._units - other._units, self._quantum, self._currency)

    def __mul__(self, quantity):
        require_int(quantity, "quantity")
        return Money(self._units * quantity, self._quantum, self._currency)

    __rmul__ = __mul__

    def __neg__(self):
        return Money(-self._units, self._quantum, self._currency)

    def __abs__(self):
        return Money(abs(self._units), self._quantum, self._currency)

    def __eq__(self, other):
        if not isinstance(other, Money):
            return NotImplemented
        return (
            self._units == other._units
            and self._quantum == other._quantum
            and self._currency == other._currency
        )

    def __hash__(self):
        return hash((self._units, self._quantum, self._currency))

    def __lt__(self, other):
        self._check(other)
        return self._units < other._units

    def __le__(self, other):
        self._check(other)
        return self._units <= other._units

    def __gt__(self, other):
        self._check(other)
        return self._units > other._units

    def __ge__(self, other):
        self._check(other)
        return self._units >= other._units

    def __repr__(self):
        return f"Money({self._units}, {self._quantum!r}, {self._currency!r})"

    def __str__(self):
        return f"{self.value} {self._currency}"
