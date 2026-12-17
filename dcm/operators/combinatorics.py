"""Counting, enumeration and recurrences, all in exact integers."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial

from ..core import DimensionError, DomainError, Q, require_int
from . import linalg

__all__ = ["bell", "binomial", "catalan", "combinations", "compositions", "derangements",
           "factorial", "integer_partitions", "linear_recurrence", "multinomial",
           "partition_count", "permutations", "product", "series_inverse", "series_mul",
           "set_partitions", "stirling1", "stirling2", "subsets"]


def binomial(n, k):
    require_int(n, "n")
    require_int(k, "k")
    if k < 0:
        return 0
    if n >= 0:
        return comb(n, k)
    return (-1) ** k * comb(k - n - 1, k)  # upper negation


def multinomial(counts):
    total, out = 0, 1
    for c in counts:
        require_int(c, "count")
        if c < 0:
            raise DomainError("counts must be non-negative")
        total += c
        out *= comb(total, c)
    return out


def stirling2(n, k):
    """Partitions of an n-set into k non-empty blocks."""
    return _stirling2(require_int(n, "n"), require_int(k, "k"))


@lru_cache(maxsize=None)
def _stirling2(n, k):
    if n == k:
        return 1
    if k <= 0 or k > n:
        return 0
    return k * _stirling2(n - 1, k) + _stirling2(n - 1, k - 1)


def stirling1(n, k):
    """Unsigned Stirling numbers of the first kind: permutations of n with k cycles."""
    return _stirling1(require_int(n, "n"), require_int(k, "k"))


@lru_cache(maxsize=None)
def _stirling1(n, k):
    if n == k:
        return 1
    if k <= 0 or k > n:
        return 0
    return (n - 1) * _stirling1(n - 1, k) + _stirling1(n - 1, k - 1)


def bell(n):
    return sum(stirling2(n, k) for k in range(n + 1))


def catalan(n):
    return comb(2 * n, n) // (n + 1)


def derangements(n):
    a, b = 1, 0
    for i in range(2, n + 1):
        a, b = b, (i - 1) * (a + b)
    return b if n >= 1 else 1


def partition_count(n):
    """Number of integer partitions of n (Euler's pentagonal recurrence)."""
    require_int(n, "n")
    if n < 0:
        return 0
    p = [1] + [0] * n
    for m in range(1, n + 1):
        k, total = 1, 0
        while True:
            g1, g2 = k * (3 * k - 1) // 2, k * (3 * k + 1) // 2
            if g1 > m:
                break
            sign = 1 if k % 2 else -1
            total += sign * p[m - g1]
            if g2 <= m:
                total += sign * p[m - g2]
            k += 1
        p[m] = total
    return p[n]


def integer_partitions(n, largest=None):
    """Partitions of n as non-increasing tuples, in lexicographic order."""
    largest = n if largest is None else largest
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest), 0, -1):
        for rest in integer_partitions(n - first, first):
            yield (first,) + rest


def compositions(n, k):
    """Ways to write n as an ordered sum of k non-negative integers."""
    if k == 0:
        if n == 0:
            yield ()
        return
    for first in range(n + 1):
        for rest in compositions(n - first, k - 1):
            yield (first,) + rest


def subsets(items):
    items = list(items)
    for mask in range(1 << len(items)):
        yield tuple(x for i, x in enumerate(items) if mask >> i & 1)


def set_partitions(items):
    """All partitions of a list into non-empty blocks."""
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part


def linear_recurrence(coeffs, initial, n):
    """a(n) for a(k) = c[0] a(k-1) + ... + c[d-1] a(k-d), by matrix powers."""
    d = len(coeffs)
    if d == 0 or len(initial) != d:
        raise DimensionError("need as many initial values as coefficients")
    require_int(n, "n")
    if n < 0:
        raise DomainError("n must be non-negative")
    if n < d:
        return Q(initial[n])
    companion = [[Q(c) for c in coeffs]] + [[Fraction(int(i == j)) for j in range(d)]
                                            for i in range(d - 1)]
    power = linalg.matpow(companion, n - d + 1)
    state = [Q(x) for x in reversed(initial)]
    return linalg.dot(power[0], state)


def series_mul(a, b, terms):
    """Product of two power series, truncated to the given number of terms."""
    out = [Fraction(0)] * terms
    for i, x in enumerate(a[:terms]):
        if x:
            for j, y in enumerate(b[:terms - i]):
                out[i + j] += Q(x) * Q(y)
    return out


def series_inverse(a, terms):
    """Reciprocal of a power series with a non-zero constant term."""
    a = [Q(x) for x in a]
    require_int(terms, "terms")
    if terms < 0:
        raise DomainError("the number of terms must be non-negative")
    if not a or a[0] == 0:
        raise DomainError("series has no reciprocal: constant term is zero")
    if terms == 0:
        return []
    a0 = a[0]
    out = [1 / a0]
    for n in range(1, terms):
        acc = sum((Q(a[k]) * out[n - k] for k in range(1, min(n, len(a) - 1) + 1)), Fraction(0))
        out.append(-acc / a0)
    return out
