"""Polynomials and truncated power series over the rationals.

``Polynomial`` is an immutable value with exact arithmetic, division,
greatest common divisors, real-root isolation and evaluation at rational or
algebraic points. ``Series`` is a formal power series known to a stated
number of terms: it has no notion of convergence, and operations keep only
the terms both operands determine.
"""

from fractions import Fraction

from ..core import DomainError, Q, StrictTypeError, is_int, is_rational
from ..scalar import qpoly
from ..scalar.algebraic import Algebraic


class Polynomial:
    __slots__ = ("coeffs",)

    def __init__(self, coeffs):
        """Coefficients lowest degree first."""
        self.coeffs = qpoly.norm(coeffs)

    @classmethod
    def x(cls):
        return cls([0, 1])

    @classmethod
    def from_roots(cls, roots):
        out = (Fraction(1),)
        for r in roots:
            out = qpoly.mul(out, (-Q(r), Fraction(1)))
        return cls(out)

    @staticmethod
    def _of(other):
        if isinstance(other, Polynomial):
            return other
        if is_rational(other):
            return Polynomial([other])
        return None

    @property
    def degree(self):
        return qpoly.degree(self.coeffs)

    @property
    def leading(self):
        if not self.coeffs:
            raise DomainError("the zero polynomial has no leading coefficient")
        return self.coeffs[-1]

    def is_zero(self):
        return not self.coeffs

    def __call__(self, x):
        if isinstance(x, Algebraic):
            acc = Algebraic.of(0)
            for c in reversed(self.coeffs):
                acc = acc * x + c
            return acc
        if isinstance(x, Polynomial):
            return Polynomial(qpoly.compose(self.coeffs, x.coeffs))
        return qpoly.evaluate(self.coeffs, Q(x))

    def __add__(self, o):
        o = Polynomial._of(o)
        return NotImplemented if o is None else Polynomial(qpoly.add(self.coeffs, o.coeffs))

    __radd__ = __add__

    def __neg__(self):
        return Polynomial(qpoly.neg(self.coeffs))

    def __sub__(self, o):
        o = Polynomial._of(o)
        return NotImplemented if o is None else Polynomial(qpoly.sub(self.coeffs, o.coeffs))

    def __rsub__(self, o):
        o = Polynomial._of(o)
        return NotImplemented if o is None else o - self

    def __mul__(self, o):
        o = Polynomial._of(o)
        return NotImplemented if o is None else Polynomial(qpoly.mul(self.coeffs, o.coeffs))

    __rmul__ = __mul__

    def __pow__(self, n):
        if not is_int(n) or n < 0:
            raise StrictTypeError("polynomial powers take a non-negative int")
        return Polynomial(qpoly.power(self.coeffs, n))

    def __divmod__(self, o):
        o = Polynomial._of(o)
        if o is None:
            return NotImplemented
        q, r = qpoly.divmod_(self.coeffs, o.coeffs)
        return Polynomial(q), Polynomial(r)

    def __floordiv__(self, o):
        return divmod(self, o)[0]

    def __mod__(self, o):
        return divmod(self, o)[1]

    def exact_div(self, o):
        q, r = divmod(self, o)
        if not r.is_zero():
            raise DomainError("polynomial division leaves a remainder")
        return q

    def gcd(self, o):
        return Polynomial(qpoly.gcd(self.coeffs, Polynomial._of(o).coeffs))

    def derivative(self):
        return Polynomial(qpoly.derivative(self.coeffs))

    def squarefree(self):
        return Polynomial(qpoly.squarefree(self.coeffs))

    def squarefree_factors(self):
        return [(Polynomial(f), k) for f, k in qpoly.squarefree_factors(self.coeffs)]

    def resultant(self, o):
        return qpoly.resultant(self.coeffs, Polynomial._of(o).coeffs)

    def discriminant(self):
        n = self.degree
        if n < 1:
            raise DomainError("discriminant needs a non-constant polynomial")
        res = qpoly.resultant(self.coeffs, qpoly.derivative(self.coeffs))
        return (-1) ** (n * (n - 1) // 2) * res / self.leading

    def real_roots(self):
        """Distinct real roots, increasing, as exact algebraic numbers."""
        return Algebraic.roots(self.coeffs)

    def count_real_roots(self):
        return len(qpoly.isolate(self.coeffs)) if self.degree > 0 else 0

    def rational_roots(self):
        return [r.as_fraction() for r in self.real_roots() if _settle(r)]

    def __eq__(self, o):
        o = Polynomial._of(o)
        return NotImplemented if o is None else self.coeffs == o.coeffs

    def __hash__(self):
        # a constant polynomial equals its scalar, so it must hash like it
        if len(self.coeffs) <= 1:
            return hash(self.coeffs[0] if self.coeffs else 0)
        return hash(self.coeffs)

    def __repr__(self):
        return f"Polynomial({[str(c) for c in self.coeffs]})"


def _settle(root):
    """Decide exactly whether an algebraic root is rational, using the
    rational root theorem on its defining polynomial."""
    if root.is_rational:
        return True
    poly = root.poly
    scale = 1
    for c in poly:
        scale = scale * c.denominator // _gcd(scale, c.denominator)
    ints = [int(c * scale) for c in poly]
    for p in _divisors(abs(ints[0])):
        for q in _divisors(abs(ints[-1])):
            for cand in (Fraction(p, q), Fraction(-p, q)):
                if root.lo < cand < root.hi and qpoly.evaluate(poly, cand) == 0:
                    root._cmp_rational(cand)
                    return root.is_rational
    return False


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0] if n else [1]


class Series:
    """A formal power series known up to (not including) x**terms."""

    __slots__ = ("coeffs",)

    def __init__(self, coeffs):
        self.coeffs = tuple(Q(c) for c in coeffs)

    @property
    def terms(self):
        return len(self.coeffs)

    def __add__(self, o):
        n = min(self.terms, o.terms)
        return Series([a + b for a, b in zip(self.coeffs[:n], o.coeffs[:n])])

    def __sub__(self, o):
        n = min(self.terms, o.terms)
        return Series([a - b for a, b in zip(self.coeffs[:n], o.coeffs[:n])])

    def __mul__(self, o):
        if is_rational(o):
            return Series([c * o for c in self.coeffs])
        if not isinstance(o, Series):
            raise StrictTypeError(f"cannot multiply a Series by {type(o).__name__}")
        n = min(self.terms, o.terms)
        out = [Fraction(0)] * n
        for i, a in enumerate(self.coeffs[:n]):
            if a:
                for j, b in enumerate(o.coeffs[:n - i]):
                    out[i + j] += a * b
        return Series(out)

    def reciprocal(self):
        if not self.coeffs or self.coeffs[0] == 0:
            raise DomainError("series has no reciprocal: constant term is zero")
        a0 = self.coeffs[0]
        out = [1 / a0]
        for n in range(1, self.terms):
            acc = sum((self.coeffs[k] * out[n - k] for k in range(1, n + 1)), Fraction(0))
            out.append(-acc / a0)
        return Series(out)

    def __truediv__(self, o):
        return self * o.reciprocal()

    def derivative(self):
        return Series([i * c for i, c in enumerate(self.coeffs)][1:])

    def integral(self):
        return Series([Fraction(0)] + [c / (i + 1) for i, c in enumerate(self.coeffs)])

    def __eq__(self, o):
        return isinstance(o, Series) and self.coeffs == o.coeffs

    def __hash__(self):
        return hash(self.coeffs)

    def __repr__(self):
        return f"Series({[str(c) for c in self.coeffs]} + O(x^{self.terms}))"
