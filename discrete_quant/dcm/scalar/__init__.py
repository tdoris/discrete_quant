"""L1: scalar domains and the generic comparison contract.

The hierarchy, each level closed under more operations and more expensive:

    int  <  Fraction  <  Algebraic  <  Real (computable)

``compare`` decides the order of any two values in the hierarchy. It is
total and exact up to algebraic numbers. Once a computable real is involved
it works by refinement under a budget and may return ``UNDETERMINED``.
"""

from fractions import Fraction

from ..core import (Budget, BudgetExceeded, Comparison, DomainError, Ordering, Q, ResourceLimit,
                    StrictTypeError, Unresolved, budget_or_default, is_rational, ordering_of)
from . import computable, symbolic
from .algebraic import Algebraic
from .computable import Real, compare_reals
from .interval import Interval
from .symbolic import Expr


def lift(x):
    """Evaluate expressions; pass exact scalars through."""
    if isinstance(x, Expr):
        return symbolic.evaluate(x)
    if isinstance(x, (Algebraic, Real)):
        return x
    return Q(x)


def compare(a, b, budget=None):
    """Order of a and b: LESS, EQUAL, GREATER, or UNDETERMINED with evidence."""
    a, b = lift(a), lift(b)
    if isinstance(a, Real) or isinstance(b, Real):
        try:
            return compare_reals(a, b, budget)
        except (Unresolved, BudgetExceeded) as exc:
            return Comparison(Ordering.UNDETERMINED, str(exc))
    if isinstance(a, Algebraic) or isinstance(b, Algebraic):
        a = Algebraic.of(a)
        return Comparison(a.compare(b), (a, b))
    return Comparison(ordering_of((a > b) - (a < b)), (a, b))


def sign(x, budget=None):
    """Comparison of x with zero."""
    return compare(x, 0, budget)


def decide(a, b, budget=None):
    """Like compare, but an undetermined outcome raises ``Unresolved``. For
    use where an algorithm must branch and has no third path."""
    c = compare(a, b, budget)
    if not c.decided:
        raise Unresolved("comparison not decided within the budget")
    return c.ordering


def enclose(x, tolerance, budget=None):
    """A rational interval of width at most ``tolerance`` containing x, or a
    ``ResourceLimit`` when the budget's precision does not reach it."""
    budget = budget_or_default(budget)
    tolerance = Q(tolerance)
    if tolerance <= 0:
        raise DomainError("tolerance must be positive")
    x = lift(x)
    if isinstance(x, Fraction):
        return Interval(x)
    if isinstance(x, Algebraic):
        return x.enclosure(tolerance)
    k = 0
    while Fraction(1, 1 << k) > tolerance:
        k += 1
    if k > budget.precision:
        return ResourceLimit(f"tolerance needs {k} bits; budget allows {budget.precision}")
    try:
        return x.enclose(k)
    except Unresolved as exc:
        return ResourceLimit(str(exc))


__all__ = ["Algebraic", "Budget", "Comparison", "Expr", "Fraction", "Interval", "Ordering", "Real",
           "compare", "computable", "decide", "enclose", "is_rational", "lift", "sign", "symbolic"]
