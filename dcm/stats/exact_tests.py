"""Exact finite-sample tests. Every p-value is a rational number.

Exact arithmetic removes rounding from these p-values. It does not make the
sampling assumptions behind them true: independence, exchangeability and
the choice of what to test remain assumptions of the caller.

Two-sided p-values use the "at most as probable" rule: the sum of the
probabilities of all outcomes no more probable than the observed one, with
the comparison made exactly.
"""

from fractions import Fraction
from itertools import combinations
from math import comb

from ..core import (BitSource, BudgetExceeded, DimensionError, DomainError, Q, ResourceLimit,
                    budget_or_default, require_int)
from ..probability.sampling import shuffle
from ..probability.space import binomial_pmf, hypergeometric_pmf

ALTERNATIVES = ("two-sided", "greater", "less")


def _alt(alternative):
    if alternative not in ALTERNATIVES:
        raise DomainError(f"alternative must be one of {ALTERNATIVES}")


def _p_value(pmf, support, observed, alternative):
    _alt(alternative)
    if alternative == "greater":
        return sum((pmf(k) for k in support if k >= observed), Fraction(0))
    if alternative == "less":
        return sum((pmf(k) for k in support if k <= observed), Fraction(0))
    here = pmf(observed)
    return sum((pmf(k) for k in support if pmf(k) <= here), Fraction(0))


def binomial_test(k, n, p=Fraction(1, 2), alternative="two-sided"):
    require_int(k, "k")
    require_int(n, "n")
    if not 0 <= k <= n:
        raise DomainError("need 0 <= k <= n")
    p = Q(p)
    return _p_value(lambda j: binomial_pmf(n, j, p), range(n + 1), k, alternative)


def sign_test(differences, alternative="two-sided"):
    """Sign test of zero median; zeros are dropped, as is conventional, and
    the number dropped is returned: (p_value, positives, used, dropped)."""
    signs = [(d > 0) - (d < 0) for d in differences]
    pos, used = signs.count(1), sum(1 for s in signs if s)
    if used == 0:
        raise DomainError("every difference is zero")
    return binomial_test(pos, used, Fraction(1, 2), alternative), pos, used, len(signs) - used


def fisher_exact(table, alternative="two-sided"):
    """Fisher's exact test on a 2 x 2 table [[a, b], [c, d]], conditioning
    on the margins. ``greater`` means a larger top-left count."""
    (a, b), (c, d) = table
    for v in (a, b, c, d):
        require_int(v, "count")
        if v < 0:
            raise DomainError("counts must be non-negative")
    population, successes, draws = a + b + c + d, a + c, a + b
    lo, hi = max(0, draws - (population - successes)), min(draws, successes)
    return _p_value(lambda k: hypergeometric_pmf(population, successes, draws, k),
                    range(lo, hi + 1), a, alternative)


def permutation_test(xs, ys, statistic=None, alternative="two-sided", budget=None):
    """Exact two-sample permutation test by full enumeration.

    ``statistic(group_x, group_y)`` defaults to the difference of means.
    The p-value is the fraction of the C(n+m, n) relabellings whose
    statistic is at least as extreme as the observed one. Returns
    ResourceLimit when the budget does not cover the enumeration; use
    ``permutation_test_sampled`` then.
    """
    _alt(alternative)
    budget = budget_or_default(budget)
    xs, ys = [Q(v) for v in xs], [Q(v) for v in ys]
    if not xs or not ys:
        raise DimensionError("both samples must be non-empty")
    stat = statistic or (lambda a, b: sum(a, Fraction(0)) / len(a) - sum(b, Fraction(0)) / len(b))
    pooled = xs + ys
    observed = stat(xs, ys)
    total = comb(len(pooled), len(xs))
    if budget.steps is not None and total > budget.steps:
        return ResourceLimit(f"{total} relabellings exceed the step budget")
    hits = 0
    for idx in combinations(range(len(pooled)), len(xs)):
        chosen = set(idx)
        a = [pooled[i] for i in idx]
        b = [pooled[i] for i in range(len(pooled)) if i not in chosen]
        if _extreme(stat(a, b), observed, alternative):
            hits += 1
    return Fraction(hits, total)


def _extreme(value, observed, alternative):
    if alternative == "greater":
        return value >= observed
    if alternative == "less":
        return value <= observed
    return abs(value) >= abs(observed)


def permutation_test_sampled(xs, ys, draws, bits, statistic=None, alternative="two-sided"):
    """Monte Carlo permutation test with exactly uniform relabellings.

    Returns (hits + 1) / (draws + 1), which is a valid p-value for any
    number of draws. The draws come from a BitSource, so the result is
    reproducible.
    """
    _alt(alternative)
    require_int(draws, "draws")
    if draws < 1:
        raise DomainError("draws must be positive")
    if not isinstance(bits, BitSource):
        raise DomainError("a BitSource is required")
    xs, ys = [Q(v) for v in xs], [Q(v) for v in ys]
    stat = statistic or (lambda a, b: sum(a, Fraction(0)) / len(a) - sum(b, Fraction(0)) / len(b))
    pooled, n = xs + ys, len(xs)
    observed = stat(xs, ys)
    hits = 0
    for _ in range(draws):
        perm = shuffle(pooled, bits)
        if _extreme(stat(perm[:n], perm[n:]), observed, alternative):
            hits += 1
    return Fraction(hits + 1, draws + 1)


def clopper_pearson_contains(k, n, p, level):
    """Exact test of whether p lies in the Clopper-Pearson interval at the
    given confidence level, without computing the interval's irrational
    endpoints: p is inside iff neither one-sided binomial test rejects at
    (1 - level) / 2."""
    alpha = (1 - Q(level)) / 2
    if not 0 < alpha < Fraction(1, 2):
        raise DomainError("level must be in (0, 1)")
    p = Q(p)
    if not 0 <= p <= 1:
        return False
    # the interval is closed: its endpoints are where a tail equals alpha
    return (binomial_test(k, n, p, "greater") >= alpha) and (binomial_test(k, n, p, "less") >= alpha)


__all__ = ["ALTERNATIVES", "BudgetExceeded", "binomial_test", "clopper_pearson_contains",
           "fisher_exact", "permutation_test", "permutation_test_sampled", "sign_test"]
