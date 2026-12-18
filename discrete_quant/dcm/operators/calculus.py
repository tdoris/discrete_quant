"""Discrete calculus on sequences and grids.

Functions on the integers are represented either as Python callables or as
polynomials (coefficient lists over the rationals, lowest degree first).
The forward difference and indefinite summation are exact inverses up to a
boundary constant.
"""

from fractions import Fraction
from math import comb

from ..core import DimensionError, DomainError, Q, require_exact, require_int
from ..scalar import qpoly


def difference(values, order=1):
    """Forward differences of a finite sequence: out[k] = v[k+1] - v[k]."""
    require_int(order, "order")
    if order < 0:
        raise DomainError("order must be non-negative")
    out = require_exact(values)
    for _ in range(order):
        out = [b - a for a, b in zip(out, out[1:])]
    return out


def delta(f, order=1):
    """The forward difference operator applied to a callable."""
    require_int(order, "order")
    if order < 0:
        raise DomainError("order must be non-negative")

    def g(k):
        return sum((-1) ** (order - j) * comb(order, j) * f(k + j) for j in range(order + 1))

    return g


def cumulative(values, start=0):
    """Indefinite sum: out[0] = start, out[k+1] = out[k] + v[k], so that
    difference(cumulative(v, c)) == v."""
    out = [start]
    for v in values:
        out.append(out[-1] + v)
    return out


def divided_differences(xs, ys):
    """Newton divided differences f[x0], f[x0,x1], ... on an irregular grid."""
    if len(xs) != len(ys):
        raise DimensionError("grid and values differ in length")
    xs = [Q(x) for x in xs]
    if len(set(xs)) != len(xs):
        raise DomainError("grid points must be distinct")
    table = [Q(y) for y in ys]
    out = [table[0]] if table else []
    for j in range(1, len(xs)):
        table = [(table[i + 1] - table[i]) / (xs[i + j] - xs[i]) for i in range(len(table) - 1)]
        out.append(table[0])
    return out


def falling(x, r):
    """Falling factorial x (x-1) ... (x-r+1)."""
    require_int(r, "r")
    if r < 0:
        raise DomainError("r must be non-negative")
    out = 1
    for i in range(r):
        out *= x - i
    return out


def falling_poly(r):
    """Coefficients of the falling factorial of order r."""
    out = (Fraction(1),)
    for i in range(r):
        out = qpoly.mul(out, (Fraction(-i), Fraction(1)))
    return out


def to_falling_basis(coeffs):
    """Rewrite a polynomial in the falling-factorial basis: the returned
    list c satisfies p(x) = sum c[r] * falling(x, r)."""
    p = qpoly.norm(coeffs)
    n = len(p)
    # c[r] = (Delta^r p)(0) / r!
    values = [qpoly.evaluate(p, Fraction(k)) for k in range(n)]
    out, fact = [], 1
    for r in range(n):
        if r:
            fact *= r
        out.append(values[0] / fact)
        values = difference(values)
    return out


def from_falling_basis(c):
    out = ()
    for r, a in enumerate(c):
        out = qpoly.add(out, qpoly.scale(falling_poly(r), a))
    return out


def poly_difference(coeffs):
    """Coefficients of p(x+1) - p(x)."""
    p = qpoly.norm(coeffs)
    return list(qpoly.sub(qpoly.compose(p, (Fraction(1), Fraction(1))), p))


def poly_sum(coeffs):
    """The polynomial S with S(0) = 0 and S(x+1) - S(x) = p(x); hence
    S(n) = p(0) + ... + p(n-1)."""
    c = to_falling_basis(coeffs)
    # the sum of falling(x, r) is falling(x, r+1) / (r+1)
    lifted = [Fraction(0)] + [a / (r + 1) for r, a in enumerate(c)]
    return list(from_falling_basis(lifted))


def product_rule_holds(f, g, k):
    """Check Delta(fg)(k) = f(k+1) Delta g(k) + g(k) Delta f(k). The shifted
    factor is what distinguishes it from the differential product rule."""
    lhs = f(k + 1) * g(k + 1) - f(k) * g(k)
    rhs = f(k + 1) * (g(k + 1) - g(k)) + g(k) * (f(k + 1) - f(k))
    return lhs == rhs


def newton_interpolate(xs, ys):
    """The interpolating polynomial through the given points."""
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys):
        raise DimensionError("abscissae and ordinates differ in length")
    return list(qpoly.interpolate(list(zip(xs, ys))))
