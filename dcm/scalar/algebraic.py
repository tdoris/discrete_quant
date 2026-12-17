"""Real algebraic numbers with exact equality and order.

An ``Algebraic`` is a square-free rational polynomial together with an
isolating interval: the interval holds exactly one real root of the
polynomial, and that root is the number. A rational value is stored with a
degenerate interval. The polynomial need not be minimal, which is why the
type is not hashable; equality and order are nevertheless decided exactly,
by building the polynomial of the difference and isolating its root.

Arithmetic uses resultants, so degrees multiply. This is a reference
implementation for small degrees.
"""

from fractions import Fraction

from ..core import DomainError, Ordering, Q, StrictTypeError, is_int, is_rational, ordering_of
from . import qpoly
from .interval import Interval

_X = (Fraction(0), Fraction(1))


def _sum_poly(p, q):
    """A polynomial vanishing at every a + b, p(a) = q(b) = 0."""
    deg = qpoly.degree(p) * qpoly.degree(q)
    pts = []
    for x0 in range(deg + 1):
        shifted = qpoly.compose(p, (Fraction(x0), Fraction(-1)))  # p(x0 - y)
        pts.append((x0, qpoly.resultant(shifted, q)))
    return qpoly.interpolate(pts)


def _product_poly(p, q):
    """A polynomial vanishing at every a * b, p(a) = q(b) = 0 (q(0) != 0)."""
    m = qpoly.degree(p)
    deg = m * qpoly.degree(q)
    pts = []
    for x0 in range(deg + 1):
        # y**m * p(x0 / y), as a polynomial in y
        hom = qpoly.norm([p[m - k] * Fraction(x0) ** (m - k) for k in range(m + 1)])
        pts.append((x0, qpoly.resultant(hom, q) if hom else Fraction(0)))
    return qpoly.interpolate(pts)


class Algebraic:
    __slots__ = ("poly", "lo", "hi", "_seq")

    def __init__(self, poly, lo, hi):
        """Internal constructor; use ``Algebraic.of``, ``root`` or ``roots``."""
        self.poly = poly
        self.lo = lo
        self.hi = hi
        self._seq = None

    # ---- construction -------------------------------------------------

    @classmethod
    def of(cls, x):
        if isinstance(x, Algebraic):
            return x
        x = Q(x)
        return cls((-x, Fraction(1)), x, x)

    @classmethod
    def _make(cls, poly, lo, hi):
        """Normalise: square-free polynomial, no root at zero unless the
        value is zero, endpoints that are not roots."""
        sf = qpoly.squarefree(poly)
        if lo == hi:
            return cls.of(lo)
        if sf[0] == 0:
            if lo < 0 < hi:
                return cls.of(0)
            while sf[0] == 0:
                sf = sf[1:]
        if qpoly.degree(sf) == 1:
            return cls.of(-sf[0] / sf[1])
        return cls(sf, lo, hi)

    @classmethod
    def roots(cls, coeffs):
        """All distinct real roots of a rational polynomial, increasing.
        Coefficients are given lowest degree first."""
        p = qpoly.norm(coeffs)
        if qpoly.degree(p) < 1:
            raise DomainError("roots needs a non-constant polynomial")
        return [cls._make(p, lo, hi) for lo, hi in qpoly.isolate(p)]

    @classmethod
    def root(cls, coeffs, lo, hi):
        """The unique real root of the polynomial in the closed interval."""
        lo, hi = Q(lo), Q(hi)
        found = [r for r in cls.roots(coeffs) if r._cmp_rational(lo) >= 0 and r._cmp_rational(hi) <= 0]
        if len(found) != 1:
            raise DomainError(f"expected one root in the interval, found {len(found)}")
        return found[0]

    # ---- basic queries ------------------------------------------------

    @property
    def is_rational(self):
        """True when the value is stored as an exact rational."""
        return self.lo == self.hi

    def as_fraction(self):
        if not self.is_rational:
            raise DomainError("value is not stored as a rational")
        return self.lo

    def _sturm(self):
        if self._seq is None:
            self._seq = qpoly.sturm(self.poly)
        return self._seq

    def _refine(self):
        if self.lo != self.hi:
            self.lo, self.hi = qpoly.refine(self.poly, self.lo, self.hi)
            if self.lo == self.hi:
                self.poly = (-self.lo, Fraction(1))
                self._seq = None

    def enclosure(self, tolerance):
        """An interval of width at most ``tolerance`` containing the value."""
        tolerance = Q(tolerance)
        if tolerance <= 0:
            raise DomainError("tolerance must be positive")
        while self.hi - self.lo > tolerance:
            self._refine()
        return Interval(self.lo, self.hi)

    def interval(self):
        return Interval(self.lo, self.hi)

    def _cmp_rational(self, c):
        """Sign of self - c for a rational c."""
        if self.is_rational:
            return (self.lo > c) - (self.lo < c)
        if self.lo < c < self.hi and qpoly.evaluate(self.poly, c) == 0:
            # The interval holds exactly one root and c is a root inside it.
            self.poly, self.lo, self.hi, self._seq = (-c, Fraction(1)), c, c, None
            return 0
        # The endpoints are never roots, so the value differs from c and
        # bisection separates them.
        while self.lo < c < self.hi:
            self._refine()
        if self.is_rational:
            return (self.lo > c) - (self.lo < c)
        return 1 if self.lo >= c else -1

    def sign(self):
        return self._cmp_rational(Fraction(0))

    # ---- arithmetic ---------------------------------------------------

    def __neg__(self):
        if self.is_rational:
            return Algebraic.of(-self.lo)
        flipped = tuple(c if i % 2 == 0 else -c for i, c in enumerate(self.poly))
        return Algebraic._make(flipped, -self.hi, -self.lo)

    def _shift(self, c):
        return Algebraic._make(qpoly.compose(self.poly, (-c, Fraction(1))), self.lo + c, self.hi + c)

    def _scale(self, c):
        if c == 0:
            return Algebraic.of(0)
        poly = qpoly.compose(self.poly, (Fraction(0), 1 / c))
        lo, hi = sorted((self.lo * c, self.hi * c))
        return Algebraic._make(poly, lo, hi)

    @staticmethod
    def _combine(a, b, poly, op):
        """Shrink both operands until ``op`` of their intervals isolates one
        root of ``poly``."""
        sf = qpoly.squarefree(poly)
        seq = qpoly.sturm(sf)
        while True:
            iv = op(Interval(a.lo, a.hi), Interval(b.lo, b.hi))
            if iv.lo == iv.hi:
                return Algebraic.of(iv.lo)
            if (qpoly.evaluate(sf, iv.lo) != 0 and qpoly.evaluate(sf, iv.hi) != 0
                    and qpoly.count_roots(seq, iv.lo, iv.hi) == 1):
                return Algebraic._make(sf, iv.lo, iv.hi)
            a._refine()
            b._refine()

    def _coerce(self, other):
        if isinstance(other, Algebraic):
            return other
        if is_rational(other):
            return Algebraic.of(other)
        return None

    def __add__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        if o.is_rational:
            return Algebraic.of(self.lo + o.lo) if self.is_rational else self._shift(o.lo)
        if self.is_rational:
            return o._shift(self.lo)
        return Algebraic._combine(self, o, _sum_poly(self.poly, o.poly), lambda x, y: x + y)

    __radd__ = __add__

    def __sub__(self, other):
        o = self._coerce(other)
        return NotImplemented if o is None else self + (-o)

    def __rsub__(self, other):
        o = self._coerce(other)
        return NotImplemented if o is None else o + (-self)

    def __mul__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        if o.is_rational:
            return Algebraic.of(self.lo * o.lo) if self.is_rational else self._scale(o.lo)
        if self.is_rational:
            return o._scale(self.lo)
        return Algebraic._combine(self, o, _product_poly(self.poly, o.poly), lambda x, y: x * y)

    __rmul__ = __mul__

    def reciprocal(self):
        if self.sign() == 0:
            raise DomainError("reciprocal of zero")
        if self.is_rational:
            return Algebraic.of(1 / self.lo)
        while self.lo <= 0 <= self.hi:
            self._refine()
        if self.is_rational:
            return Algebraic.of(1 / self.lo)
        return Algebraic._make(tuple(reversed(self.poly)), 1 / self.hi, 1 / self.lo)

    def __truediv__(self, other):
        o = self._coerce(other)
        return NotImplemented if o is None else self * o.reciprocal()

    def __rtruediv__(self, other):
        o = self._coerce(other)
        return NotImplemented if o is None else o * self.reciprocal()

    def __pow__(self, n):
        if not is_int(n):
            raise StrictTypeError("use nth_root for fractional powers")
        if n < 0:
            return self.reciprocal() ** (-n)
        out = Algebraic.of(1)
        for _ in range(n):
            out = out * self
        return out

    def nth_root(self, n):
        """The non-negative real n-th root of a non-negative value (for odd n
        the real root of any value)."""
        if not is_int(n) or n < 1:
            raise DomainError("root index must be a positive int")
        if n == 1:
            return self
        s = self.sign()
        if s == 0:
            return Algebraic.of(0)
        if s < 0:
            if n % 2 == 0:
                raise DomainError("even root of a negative number")
            return -((-self).nth_root(n))
        lifted = qpoly.compose(self.poly, tuple([Fraction(0)] * n + [Fraction(1)]))
        cands = [r for r in Algebraic.roots(lifted) if r.sign() > 0]
        while True:
            me = Interval(self.lo, self.hi)
            keep = [r for r in cands if (Interval(r.lo, r.hi) ** n).overlaps(me)]
            if len(keep) == 1:
                return keep[0]
            if not keep:
                raise DomainError("no real root found")  # unreachable
            cands = keep
            self._refine()
            for r in cands:
                r._refine()

    def sqrt(self):
        return self.nth_root(2)

    # ---- comparison ---------------------------------------------------

    def compare(self, other):
        o = self._coerce(other)
        if o is None:
            raise StrictTypeError(f"cannot compare Algebraic with {type(other).__name__}")
        if o.is_rational:
            return ordering_of(self._cmp_rational(o.lo))
        if self.is_rational:
            return ordering_of(-o._cmp_rational(self.lo))
        # Both are irrational, each strictly inside its open isolating
        # interval, whose endpoints are not roots of its polynomial.
        if self.hi <= o.lo:
            return Ordering.LESS
        if o.hi <= self.lo:
            return Ordering.GREATER
        # The intervals overlap in (lo, hi). The two numbers are equal exactly
        # when the gcd of their polynomials has a root there: the gcd divides
        # both square-free polynomials, so it has at most one root in the
        # overlap, a simple one, and that root would be both numbers.
        g = qpoly.gcd(self.poly, o.poly)
        if qpoly.degree(g) >= 1:
            lo, hi = max(self.lo, o.lo), min(self.hi, o.hi)
            if qpoly.evaluate(g, lo) * qpoly.evaluate(g, hi) < 0:
                return Ordering.EQUAL
        # They differ, so refinement separates them.
        while True:
            self._refine()
            o._refine()
            if self.is_rational or o.is_rational:
                return self.compare(o)
            if self.hi <= o.lo:
                return Ordering.LESS
            if o.hi <= self.lo:
                return Ordering.GREATER

    def __eq__(self, other):
        if self._coerce(other) is None:
            return NotImplemented
        return self.compare(other) is Ordering.EQUAL

    def __lt__(self, other):
        return self.compare(other) is Ordering.LESS

    def __le__(self, other):
        return self.compare(other) is not Ordering.GREATER

    def __gt__(self, other):
        return self.compare(other) is Ordering.GREATER

    def __ge__(self, other):
        return self.compare(other) is not Ordering.LESS

    __hash__ = None

    def __repr__(self):
        if self.is_rational:
            return f"Algebraic({self.lo})"
        return f"Algebraic(root of {list(map(str, self.poly))} in [{self.lo}, {self.hi}])"


def sqrt(x):
    """Exact square root of a non-negative rational or algebraic number."""
    return Algebraic.of(x).sqrt()


def nth_root(x, n):
    return Algebraic.of(x).nth_root(n)
