"""Algebraic capabilities: semirings, rings and fields as explicit objects.

Generic operators (matrix product, tensor contraction, path closure, factor
elimination) take a ``Semiring`` and use only the laws it declares. A
semiring supplies two operations: ``add`` combines alternatives and ``mul``
composes along a path.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

from ..core import DomainError, StrictTypeError, is_int, is_rational


class _Infinity:
    """The top element of the min-plus semiring."""

    __slots__ = ()

    def __repr__(self):
        return "INF"

    def __eq__(self, other):
        return other is self

    def __hash__(self):
        return hash("dcm.INF")

    def __lt__(self, other):
        return False

    def __le__(self, other):
        return other is self

    def __gt__(self, other):
        return other is not self

    def __ge__(self, other):
        return True


INF = _Infinity()


@dataclass(frozen=True)
class Semiring:
    name: str
    zero: object
    one: object
    add: Callable
    mul: Callable
    contains: Callable
    idempotent: bool = False      # a + a = a
    has_negation: bool = False    # a ring
    has_division: bool = False    # a field
    ordered: bool = False
    divide: Callable = None       # exact division, for fields

    def check(self, x):
        if not self.contains(x):
            raise StrictTypeError(f"{x!r} is not an element of the {self.name} semiring")
        return x

    def sum(self, values):
        acc = self.zero
        for v in values:
            acc = self.add(acc, v)
        return acc

    def product(self, values):
        acc = self.one
        for v in values:
            acc = self.mul(acc, v)
        return acc

    def neg(self, x):
        if not self.has_negation:
            raise DomainError(f"the {self.name} semiring has no subtraction")
        return -x

    def div(self, a, b):
        if not self.has_division:
            raise DomainError(f"the {self.name} semiring has no division")
        if b == self.zero:
            raise DomainError("division by zero")
        if self.divide is None:   # a field whose elements divide exactly with "/"
            a, b = self.check(a), self.check(b)
            if is_rational(a) and is_rational(b):
                return Fraction(a) / Fraction(b)      # never int / int
            return a / b
        return self.divide(self.check(a), self.check(b))


def _min_add(a, b):
    return a if a <= b else b


def _plus_mul(a, b):
    return INF if a is INF or b is INF else a + b


def _max_add(a, b):
    return a if a >= b else b


def _nonneg(x):
    return is_rational(x) and x >= 0


COUNTING = Semiring("counting", 0, 1, lambda a, b: a + b, lambda a, b: a * b,
                    lambda x: is_int(x) and x >= 0, ordered=True)
BOOLEAN = Semiring("boolean", False, True, lambda a, b: a or b, lambda a, b: a and b,
                   lambda x: isinstance(x, bool), idempotent=True)
MIN_PLUS = Semiring("min-plus", INF, 0, _min_add, _plus_mul,
                    lambda x: x is INF or is_rational(x), idempotent=True, ordered=True)
MAX_PRODUCT = Semiring("max-product", 0, 1, _max_add, lambda a, b: a * b, _nonneg,
                       idempotent=True, ordered=True)
NONNEG_RATIONAL = Semiring("non-negative rational", Fraction(0), Fraction(1),
                           lambda a, b: a + b, lambda a, b: a * b, _nonneg, ordered=True)
INTEGER = Semiring("integer", 0, 1, lambda a, b: a + b, lambda a, b: a * b, is_int,
                   has_negation=True, ordered=True)
RATIONAL = Semiring("rational", Fraction(0), Fraction(1), lambda a, b: a + b,
                    lambda a, b: a * b, is_rational, has_negation=True, has_division=True,
                    ordered=True, divide=lambda a, b: Fraction(a) / Fraction(b))

ALL = (COUNTING, BOOLEAN, MIN_PLUS, MAX_PRODUCT, NONNEG_RATIONAL, INTEGER, RATIONAL)


def modular(p):
    """The ring of integers modulo p (a field when p is prime)."""
    from .modular import Mod, is_prime

    return Semiring(f"integers mod {p}", Mod(0, p), Mod(1, p), lambda a, b: a + b,
                    lambda a, b: a * b, lambda x: isinstance(x, Mod) and x.modulus == p,
                    has_negation=True, has_division=is_prime(p), divide=lambda a, b: a / b)


def check_laws(sr, samples):
    """Verify the semiring axioms on a finite sample. Returns the list of
    violated laws (empty when all hold)."""
    bad = []
    for a in samples:
        if sr.add(a, sr.zero) != a or sr.add(sr.zero, a) != a:
            bad.append(("additive identity", a))
        if sr.mul(a, sr.one) != a or sr.mul(sr.one, a) != a:
            bad.append(("multiplicative identity", a))
        if sr.mul(a, sr.zero) != sr.zero or sr.mul(sr.zero, a) != sr.zero:
            bad.append(("annihilation", a))
        if sr.idempotent and sr.add(a, a) != a:
            bad.append(("idempotence", a))
        for b in samples:
            if sr.add(a, b) != sr.add(b, a):
                bad.append(("additive commutativity", a, b))
            for c in samples:
                if sr.add(sr.add(a, b), c) != sr.add(a, sr.add(b, c)):
                    bad.append(("additive associativity", a, b, c))
                if sr.mul(sr.mul(a, b), c) != sr.mul(a, sr.mul(b, c)):
                    bad.append(("multiplicative associativity", a, b, c))
                if sr.mul(a, sr.add(b, c)) != sr.add(sr.mul(a, b), sr.mul(a, c)):
                    bad.append(("left distributivity", a, b, c))
                if sr.mul(sr.add(a, b), c) != sr.add(sr.mul(a, c), sr.mul(b, c)):
                    bad.append(("right distributivity", a, b, c))
    return bad
