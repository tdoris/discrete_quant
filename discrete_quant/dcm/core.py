"""L0: contracts shared by every layer.

Nothing here depends on any other module of the package. It defines

* the strict coercion rules (no floats, no booleans as numbers);
* the result vocabulary: an operation returns an exact value, an enclosure,
  or an explicit ``ResourceLimit`` / ``Undetermined`` outcome, and never a
  silently rounded value;
* resource budgets;
* reproducible sources of unbiased random bits.
"""

import hashlib
import os
import re
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction


class DcmError(Exception):
    """Base class for every error raised by the package."""


class StrictTypeError(DcmError, TypeError):
    """A value of a type the exact core refuses (float, bool as number, ...)."""


class DomainError(DcmError, ValueError):
    """The operation is not defined for this input (division by zero, ...)."""


class DimensionError(DcmError, ValueError):
    """Shapes, axes or supports do not match."""


class BudgetExceeded(DcmError):
    """Internal signal: the budget ran out. Public entry points convert it
    to a ``ResourceLimit`` result where their contract says so."""


class Unresolved(DcmError):
    """A decision could not be made within the budget, in a context that
    needs a definite answer (for example a branch inside an algorithm)."""


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


_DECIMAL = re.compile(r"\s*([+-]?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?\s*\Z")
_RATIO = re.compile(r"\s*([+-]?\d+)\s*/\s*(\d+)\s*\Z")


def parse_decimal(text):
    """Exact rational value of a decimal or ``a/b`` string.

    The text is never passed through a binary float.
    """
    if not isinstance(text, str):
        raise StrictTypeError(f"expected text, got {type(text).__name__}")
    m = _RATIO.match(text)
    if m:
        den = int(m.group(2))
        if den == 0:
            raise DomainError("zero denominator")
        return Fraction(int(m.group(1)), den)
    m = _DECIMAL.match(text)
    if not m:
        raise DomainError(f"not an exact decimal: {text!r}")
    sign, whole, frac, exp = m.groups()
    frac = frac or ""
    num = int(whole + frac)
    power = int(exp or 0) - len(frac)
    value = Fraction(num * 10 ** power) if power >= 0 else Fraction(num, 10 ** -power)
    return -value if sign == "-" else value


def Q(x):
    """Coerce to an exact rational. Accepts int, Fraction and exact text."""
    if isinstance(x, Fraction):
        return x
    if is_int(x):
        return Fraction(x)
    if isinstance(x, str):
        return parse_decimal(x)
    raise StrictTypeError(f"not an exact rational: {type(x).__name__}")


def require_int(x, name="value"):
    if not is_int(x):
        raise StrictTypeError(f"{name} must be an int, got {type(x).__name__}")
    return x


def is_rational(x):
    return is_int(x) or isinstance(x, Fraction)


def from_float_exact(x):
    """The exact rational a binary float denotes. An explicit conversion for
    the certified hybrid profile: a float is admitted as a *candidate* only."""
    if not isinstance(x, float):
        raise StrictTypeError("from_float_exact takes a float")
    if x != x or x in (float("inf"), float("-inf")):
        raise DomainError("not a finite float")
    return Fraction(*x.as_integer_ratio())


class Ordering(Enum):
    LESS = -1
    EQUAL = 0
    GREATER = 1
    UNDETERMINED = None

    @property
    def decided(self):
        return self is not Ordering.UNDETERMINED

    def reverse(self):
        if self is Ordering.LESS:
            return Ordering.GREATER
        if self is Ordering.GREATER:
            return Ordering.LESS
        return self


def ordering_of(diff_sign):
    return Ordering((diff_sign > 0) - (diff_sign < 0))


@dataclass(frozen=True)
class Comparison:
    """Outcome of ``compare``. ``evidence`` is whatever justifies it: the two
    exact values, or the pair of separating enclosures, or the last
    overlapping enclosures when undetermined."""

    ordering: Ordering
    evidence: object = None

    @property
    def decided(self):
        return self.ordering.decided


@dataclass(frozen=True)
class ResourceLimit:
    """The computation stopped because a budget ran out. It says nothing
    about whether a mathematical answer exists."""

    reason: str = ""


def require_exact(values, what="value"):
    """Refuse floats and bools among values that are about to be compared
    or combined with native operators."""
    values = list(values)
    for v in values:
        if isinstance(v, (float, bool)):
            raise StrictTypeError(f"{what} must be exact, got {type(v).__name__} {v!r}")
    return values


class Budget:
    """Resource limits for one call.

    steps      elementary steps an algorithm may spend (None: unlimited)
    bits       largest integer size, in bits, it may create (None: unlimited)
    precision  finest enclosure width, 2**-precision, a refinement may reach
    """

    __slots__ = ("steps", "bits", "precision", "spent")

    def __init__(self, steps=None, bits=None, precision=256):
        for name, v in (("steps", steps), ("bits", bits)):
            if v is not None and (not is_int(v) or v < 0):
                raise DomainError(f"{name} must be a non-negative int or None")
        if not is_int(precision) or precision < 1:
            raise DomainError("precision must be a positive int")
        self.steps = steps
        self.bits = bits
        self.precision = precision
        self.spent = 0

    def spend(self, n=1):
        if not is_int(n) or n < 0:
            raise DomainError("a budget is spent in non-negative whole steps")
        self.spent += n
        if self.steps is not None and self.spent > self.steps:
            raise BudgetExceeded(f"step budget of {self.steps} exhausted")

    def check(self, value):
        """Check the size of an integer or rational against the bit limit."""
        if self.bits is None:
            return value
        if isinstance(value, Fraction):
            size = max(value.numerator.bit_length(), value.denominator.bit_length())
        else:
            size = value.bit_length()
        if size > self.bits:
            raise BudgetExceeded(f"value of {size} bits exceeds the {self.bits}-bit budget")
        return value


def budget_or_default(budget):
    if budget is None:
        return Budget()
    if not isinstance(budget, Budget):
        raise StrictTypeError("budget must be a Budget or None")
    return budget


def bit_size(value):
    """Bits needed to write a value: integers, rationals and nested lists."""
    if isinstance(value, Fraction):
        return value.numerator.bit_length() + value.denominator.bit_length()
    if is_int(value):
        return value.bit_length()
    if isinstance(value, (list, tuple)):
        return sum(bit_size(v) for v in value)
    if isinstance(value, dict):
        return sum(bit_size(v) for v in value.values())
    raise StrictTypeError(f"no bit size for {type(value).__name__}")


class BitSource:
    """A reproducible stream of unbiased bits.

    ``BitSource(seed)`` expands the seed with SHA-256 in counter mode, so a
    run can be repeated from the seed alone. ``BitSource.system()`` draws from
    the operating system. Either way every bit handed out is recorded and can
    be replayed with ``BitSource.replay(source.recorded())``.
    """

    def __init__(self, seed=0):
        if is_int(seed):
            if seed < 0:
                raise DomainError("seed must be non-negative")
            key = b"int:" + str(seed).encode()
        elif isinstance(seed, str):
            key = b"str:" + seed.encode()
        elif isinstance(seed, bytes):
            key = b"bytes:" + seed
        else:
            raise StrictTypeError("seed must be an int, str or bytes")
        self._key = key
        self._counter = 0
        self._pool = 0
        self._pool_bits = 0
        self._record = []
        self._mode = "seed"
        self._replay = None

    @classmethod
    def system(cls):
        s = cls(0)
        s._mode = "system"
        return s

    @classmethod
    def replay(cls, bits):
        s = cls(0)
        s._mode = "replay"
        s._replay = [require_int(b, "bit") for b in bits]
        if any(b not in (0, 1) for b in s._replay):
            raise DomainError("replayed bits must be 0 or 1")
        s._replay.reverse()
        return s

    def _refill(self):
        if self._mode == "system":
            block = os.urandom(32)
        else:
            block = hashlib.sha256(self._key + b":" + str(self._counter).encode()).digest()
            self._counter += 1
        self._pool = int.from_bytes(block, "big")
        self._pool_bits = 256

    def bit(self):
        if self._mode == "replay":
            if not self._replay:
                raise BudgetExceeded("replayed bit stream exhausted")
            b = self._replay.pop()
        else:
            if self._pool_bits == 0:
                self._refill()
            self._pool_bits -= 1
            b = (self._pool >> self._pool_bits) & 1
        self._record.append(b)
        return b

    def bits(self, n):
        """An integer made of the next ``n`` bits, first bit most significant."""
        require_int(n, "n")
        if n < 0:
            raise DomainError("n must be non-negative")
        value = 0
        for _ in range(n):
            value = (value << 1) | self.bit()
        return value

    def recorded(self):
        return list(self._record)

    @property
    def used(self):
        return len(self._record)
