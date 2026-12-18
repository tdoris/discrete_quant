"""Computable reals: numbers given by certified rational enclosures.

A ``Real`` wraps a procedure that, for any k, returns a rational interval of
width at most 2**-k containing the number. Arithmetic composes procedures.
Equality of two computable reals is not decidable in general, so ``compare``
takes a budget and may answer ``UNDETERMINED``; nothing here ever decides a
comparison from an unseparated enclosure.

Elementary functions (exp, log, sqrt, sin, cos, pi) use rational series with
proven remainder bounds, evaluated in outward-rounded interval arithmetic.
"""

from fractions import Fraction

from ..core import (Comparison, DomainError, Ordering, Q, StrictTypeError, Unresolved,
                    budget_or_default, is_int, is_rational)
from .algebraic import Algebraic
from .interval import Interval

# How far past the requested precision an operation may search for a
# convergent enclosure (for example a denominator separated from zero).
SEARCH_LIMIT = 1 << 15


class _NeedMore(Exception):
    """The inputs are not yet precise enough to evaluate the operation."""


class Real:
    __slots__ = ("_fn", "_cache", "label")

    def __init__(self, fn, label="real"):
        self._fn = fn
        self._cache = {}
        self.label = label

    @classmethod
    def of(cls, x):
        if isinstance(x, Real):
            return x
        if is_rational(x) or isinstance(x, str):
            v = Q(x)
            return cls(lambda k: Interval(v), label=str(v))
        if isinstance(x, Algebraic):
            return cls(lambda k: x.enclosure(Fraction(1, 1 << k)), label=repr(x))
        raise StrictTypeError(f"cannot make a Real from {type(x).__name__}")

    def enclose(self, k):
        """A rational interval of width at most 2**-k containing the value."""
        if not is_int(k) or k < 0:
            raise DomainError("precision must be a non-negative int")
        iv = self._cache.get(k)
        if iv is None:
            iv = self._fn(k)
            if iv.width > Fraction(1, 1 << k):
                raise AssertionError(f"enclosure of {self.label} is wider than promised")
            self._cache[k] = iv
        return iv

    # ---- arithmetic ---------------------------------------------------

    def __neg__(self):
        return Real(lambda k: -self.enclose(k), f"-({self.label})")

    def __add__(self, other):
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return Real(lambda k: self.enclose(k + 1) + o.enclose(k + 1), f"({self.label} + {o.label})")

    __radd__ = __add__

    def __sub__(self, other):
        o = _coerce(other)
        return NotImplemented if o is None else self + (-o)

    def __rsub__(self, other):
        o = _coerce(other)
        return NotImplemented if o is None else o + (-self)

    def __mul__(self, other):
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return lift(lambda p, a, b: a * b, self, o, label=f"({self.label} * {o.label})")

    __rmul__ = __mul__

    def reciprocal(self):
        def f(p, a):
            if a.lo <= 0 <= a.hi:
                raise _NeedMore
            return a.reciprocal()
        return lift(f, self, label=f"1/({self.label})")

    def __truediv__(self, other):
        o = _coerce(other)
        return NotImplemented if o is None else self * o.reciprocal()

    def __rtruediv__(self, other):
        o = _coerce(other)
        return NotImplemented if o is None else o * self.reciprocal()

    def __pow__(self, n):
        if not is_int(n):
            raise StrictTypeError("Real powers take an int exponent; use exp and log otherwise")
        if n < 0:
            return self.reciprocal() ** (-n)
        return lift(lambda p, a: a ** n, self, label=f"({self.label})**{n}")

    # Comparison operators are deliberately absent: use compare().
    __hash__ = None

    def __eq__(self, other):
        raise StrictTypeError("equality of computable reals is undecidable; use compare()")

    def __repr__(self):
        return f"Real({self.label})"


def _coerce(x):
    if isinstance(x, Real):
        return x
    if is_rational(x) or isinstance(x, Algebraic):
        return Real.of(x)
    return None


def lift(f, *args, label="real"):
    """Turn an interval function ``f(p, *intervals)`` into a Real.

    ``f`` must return an enclosure of the image of its interval arguments,
    and that enclosure must shrink to a point as the inputs shrink and the
    working precision ``p`` grows. It may raise ``_NeedMore``.
    """

    def fn(k):
        target = Fraction(1, 1 << (k + 1))
        p = k + 4
        while p <= k + SEARCH_LIMIT:
            try:
                iv = f(p, *[a.enclose(p) for a in args])
            except _NeedMore:
                iv = None
            if iv is not None and iv.width <= target:
                return iv.round_out(k + 2)
            p += max(8, p // 2)
        raise Unresolved(f"{label}: no enclosure of width 2**-{k} within the search limit")

    return Real(fn, label)


# ---- series kernels: enclosures of functions at a rational point ---------


def _exp_point(x, w):
    """Enclosure of exp(x) for rational x >= 0, absolute error about 2**-w
    relative to the result's size."""
    m = max(x.numerator.bit_length() - x.denominator.bit_length() + 2, 0)
    y = x / (1 << m)  # 0 <= y <= 1/2
    bits = w + m + 8
    eps = Fraction(1, 1 << bits)
    total, term, i = Interval(1), Interval(1), 0
    while True:
        i += 1
        term = (term * y / i).round_out(bits + 8)
        total = total + term
        if term.hi < eps:
            break
    # tail after the last term is at most 2 * term for y <= 1/2
    total = Interval(total.lo, total.hi + 2 * term.hi)
    for _ in range(m):
        total = (total * total).round_out(bits + 8)
    return total


def _exp_iv(p, a):
    def at(x):
        if x >= 0:
            return _exp_point(x, p)
        return _exp_point(-x, p).reciprocal()
    return Interval(at(a.lo).lo, at(a.hi).hi)


def _atanh_point(y, bits):
    """Enclosure of atanh(y) for rational |y| <= 1/2."""
    eps = Fraction(1, 1 << bits)
    y2 = y * y
    total, power, n = Interval(0), Interval(y), 0
    while True:
        total = total + power / (2 * n + 1)
        n += 1
        power = (power * y2).round_out(bits + 8)
        bound = max(abs(power.lo), abs(power.hi)) / ((2 * n + 1) * (1 - y2))
        if bound < eps:
            break
    return Interval(total.lo - bound, total.hi + bound)


def _log_point(x, bits):
    """Enclosure of log(x) for rational x > 0."""
    m = x.numerator.bit_length() - x.denominator.bit_length()
    z = x / (1 << m) if m >= 0 else x * (1 << -m)
    while z > Fraction(4, 3):
        z /= 2
        m += 1
    while z < Fraction(2, 3):
        z *= 2
        m -= 1
    extra = bits + abs(m).bit_length() + 4
    out = _atanh_point((z - 1) / (z + 1), extra) * 2
    if m:
        out = out + _atanh_point(Fraction(1, 3), extra) * (2 * m)
    return out


def _log_iv(p, a):
    if a.hi <= 0:
        raise DomainError("log of a non-positive number")
    if a.lo <= 0:
        raise _NeedMore
    return Interval(_log_point(a.lo, p).lo, _log_point(a.hi, p).hi)


def _sqrt_iv(p, a):
    if a.hi < 0:
        raise DomainError("square root of a negative number")
    return a.sqrt(p)


def _trig_point(x, bits, start):
    """Enclosure of sin (start=1) or cos (start=0) at a rational point, from
    the alternating Taylor series; the tail is bounded by |x|**n / n!
    once n exceeds |x|."""
    eps = Fraction(1, 1 << bits)
    ax = abs(x)
    term = Interval(x) if start else Interval(1)
    total, n = term, start
    while True:
        term = (-(term * x * x) / ((n + 1) * (n + 2))).round_out(bits + 8)
        n += 2
        total = total + term
        mag = max(abs(term.lo), abs(term.hi))
        if n > 2 * ax and mag < eps:
            break
    # beyond n > 2|x| successive terms at least halve, so the tail is < mag
    return Interval(total.lo - mag, total.hi + mag)


def _trig_iv(start):
    def f(p, a):
        mid = _trig_point(a.midpoint, p, start)
        rad = a.width / 2  # both functions are 1-Lipschitz
        return Interval(mid.lo - rad, mid.hi + rad)
    return f


def _atan_inv(n, bits):
    """Enclosure of atan(1/n) for an integer n >= 2 (alternating series)."""
    x = Fraction(1, n)
    total, power, k = Fraction(0), x, 0
    eps = Fraction(1, 1 << bits)
    while True:
        term = power / (2 * k + 1)
        total += term if k % 2 == 0 else -term
        k += 1
        power *= x * x
        if power / (2 * k + 1) < eps:
            break
    nxt = power / (2 * k + 1)
    return Interval(total - nxt, total + nxt)


def _pi(k):
    bits = k + 8
    iv = _atan_inv(5, bits) * 16 - _atan_inv(239, bits) * 4
    return iv.round_out(k + 3)


# ---- public functions ----------------------------------------------------

pi = Real(_pi, "pi")


def exp(x):
    x = Real.of(x)
    return lift(_exp_iv, x, label=f"exp({x.label})")


def log(x):
    x = Real.of(x)
    return lift(_log_iv, x, label=f"log({x.label})")


def sqrt(x):
    """Square root. The argument must be non-negative; a violation is
    reported only once an enclosure proves it."""
    x = Real.of(x)
    return lift(_sqrt_iv, x, label=f"sqrt({x.label})")


def sin(x):
    x = Real.of(x)
    return lift(_trig_iv(1), x, label=f"sin({x.label})")


def cos(x):
    x = Real.of(x)
    return lift(_trig_iv(0), x, label=f"cos({x.label})")


def log2(x):
    return log(x) / log(2)


def power(x, y):
    """x**y for positive x, as exp(y log x)."""
    return exp(Real.of(y) * log(x))


def compare_reals(a, b, budget=None):
    """Compare by refinement. Decided only when two enclosures separate."""
    budget = budget_or_default(budget)
    a, b = Real.of(a), Real.of(b)
    k, ia, ib = 4, None, None
    while True:
        k = min(k, budget.precision)
        budget.spend()
        ia, ib = a.enclose(k), b.enclose(k)
        if ia.hi < ib.lo:
            return Comparison(Ordering.LESS, (ia, ib))
        if ib.hi < ia.lo:
            return Comparison(Ordering.GREATER, (ia, ib))
        if ia.is_point and ib.is_point and ia.lo == ib.lo:
            return Comparison(Ordering.EQUAL, (ia, ib))
        if k >= budget.precision:
            return Comparison(Ordering.UNDETERMINED, (ia, ib))
        k *= 2
