"""Regression with coefficients on an integer lattice, and resolution
selection by description length.

Coefficients are restricted to step * {-K, ..., K}. The residual sum of
squares is a quadratic in the coefficients, so loss differences between
lattice points are exact. Two searches are provided:

* ``coordinate_search``: exact coordinate-wise minimisation, ending at a
  point no single-coefficient change improves. It is not a global optimum.
* ``exhaustive``: every lattice point, for small problems; the global
  optimum, with all tied minimisers reported.

``select_resolution`` weighs the bits needed to name a lattice model
against the bits needed to describe the data given the model. That
trade-off is a research direction, not an established benefit of integer
arithmetic; the code makes the comparison exact so that it can be studied.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from ..core import DimensionError, DomainError, Ordering, Q, Unresolved, require_int
from ..information.coding import lattice_model_bits
from ..operators import linalg
from ..scalar import compare, computable


@dataclass(frozen=True)
class LatticeFit:
    multiples: tuple       # integer multiples of the step
    beta: tuple            # the coefficients, step * multiples
    rss: Fraction
    global_optimum: bool
    ties: tuple = ()


def _loss(g, h, yy, beta):
    return yy - 2 * linalg.dot(h, beta) + linalg.quadratic_form(g, beta)


def _nearest_int(x, lo, hi):
    """The integer in [lo, hi] nearest to x; a tie goes to the smaller
    absolute value, then to the smaller value."""
    floor = x.numerator // x.denominator
    cands = sorted({min(max(c, lo), hi) for c in (floor, floor + 1)},
                   key=lambda c: (abs(Q(c) - x), abs(c), c))
    return cands[0]


def coordinate_search(g, h, yy, step, bound, start=None, max_sweeps=10000):
    g, h, yy, step = linalg.matrix(g), linalg.vector(h), Q(yy), Q(step)
    require_int(bound, "bound")
    n = len(h)
    if linalg.shape(g) != (n, n):
        raise DimensionError("G must be square and match h")
    if step <= 0 or bound < 0:
        raise DomainError("step must be positive and bound non-negative")
    if any(g[j][j] <= 0 for j in range(n)):
        raise DomainError("a coefficient has no variation in the data")
    m = [0] * n if start is None else [require_int(v, "start") for v in start]
    if len(m) != n or any(abs(v) > bound for v in m):
        raise DomainError("the start must be a lattice point within the bounds")
    for _ in range(max_sweeps):
        changed = False
        for j in range(n):
            others = sum((g[j][i] * step * m[i] for i in range(n) if i != j), Fraction(0))
            best_real = (h[j] - others) / (g[j][j] * step)   # optimum in units of the step
            new = _nearest_int(best_real, -bound, bound)
            if new != m[j]:
                old_beta = [step * v for v in m]
                trial = list(m)
                trial[j] = new
                if _loss(g, h, yy, [step * v for v in trial]) < _loss(g, h, yy, old_beta):
                    m, changed = trial, True
        if not changed:
            beta = tuple(step * v for v in m)
            return LatticeFit(tuple(m), beta, _loss(g, h, yy, beta), False)
    raise DomainError("coordinate search did not settle")


def exhaustive(g, h, yy, step, bound, limit=200000):
    g, h, yy, step = linalg.matrix(g), linalg.vector(h), Q(yy), Q(step)
    require_int(bound, "bound")
    n = len(h)
    if linalg.shape(g) != (n, n):
        raise DimensionError("G must be square and match h")
    if step <= 0 or bound < 0:
        raise DomainError("step must be positive and bound non-negative")
    if (2 * bound + 1) ** n > limit:
        raise DomainError("lattice too large to enumerate")
    best, ties = None, []
    for m in product(range(-bound, bound + 1), repeat=n):
        loss = _loss(g, h, yy, [step * v for v in m])
        if best is None or loss < best:
            best, ties = loss, [m]
        elif loss == best:
            ties.append(m)
    m = ties[0]
    return LatticeFit(tuple(m), tuple(step * v for v in m), best, True, tuple(ties))


def gaussian_data_bits(rss, n):
    """Code length, in bits, of n residuals under a Gaussian model with the
    maximum-likelihood variance: (n / 2) log2(2 pi e rss / n). A computable
    real. It is a density-based length, comparable across models fitted to
    the same data at the same data resolution."""
    rss = Q(rss)
    if rss <= 0:
        raise DomainError("a zero residual has no Gaussian code length")
    inner = computable.pi * 2 * computable.exp(1) * (rss / n)
    return computable.log2(inner) * Fraction(n, 2)


def select_resolution(g, h, yy, n, options, budget=None):
    """Choose among (step, bound) lattices by two-part description length:
    bits to name the model plus Gaussian bits for the residuals.

    Returns (index, fits, totals). Raises Unresolved if two totals cannot be
    separated within the budget.
    """
    options = list(options)
    if not options:
        raise DomainError("no lattice to choose from")
    fits, totals = [], []
    for step, bound in options:
        fit = coordinate_search(g, h, yy, step, bound)
        fits.append(fit)
        model = lattice_model_bits(len(h), 2 * bound + 1)
        totals.append(gaussian_data_bits(fit.rss, n) + model)
    best = 0
    for i in range(1, len(totals)):
        c = compare(totals[i], totals[best], budget)
        if not c.decided:
            raise Unresolved("two description lengths could not be separated")
        if c.ordering is Ordering.LESS:
            best = i
    return best, fits, totals
