"""Rank statistics from exact counts.

Ranks with ties are midranks (rationals with denominator at most two).
Kendall's statistics are integer counts of concordant, discordant and tied
pairs; tau-a is rational, and tau-b and Spearman's rho are exact
``Correlation`` values.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..core import DimensionError, DomainError, require_exact
from .sufficient import Correlation, Gram


def midranks(values):
    """Ranks 1..n with tied values sharing the mean of their positions."""
    values = require_exact(values, "an observation")
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [None] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = Fraction(i + j + 2, 2)
        for k in range(i, j + 1):
            out[order[k]] = rank
        i = j + 1
    return out


@dataclass(frozen=True)
class KendallCounts:
    concordant: int
    discordant: int
    ties_x: int      # tied in x only
    ties_y: int      # tied in y only
    ties_both: int

    @property
    def pairs(self):
        return self.concordant + self.discordant + self.ties_x + self.ties_y + self.ties_both

    def tau_a(self):
        if self.pairs == 0:
            raise DomainError("tau needs at least two observations")
        return Fraction(self.concordant - self.discordant, self.pairs)

    def tau_b(self):
        """(C - D) / sqrt((pairs - tied in x) (pairs - tied in y))."""
        nx = self.pairs - self.ties_x - self.ties_both
        ny = self.pairs - self.ties_y - self.ties_both
        return Correlation(self.concordant - self.discordant, nx, ny)


def _inversions(values):
    """(number of pairs i < j with values[i] > values[j], sorted copy)."""
    n = len(values)
    if n < 2:
        return 0, values
    mid = n // 2
    left_count, left = _inversions(values[:mid])
    right_count, right = _inversions(values[mid:])
    merged, i, j, count = [], 0, 0, left_count + right_count
    while i < len(left) and j < len(right):
        if right[j] < left[i]:
            merged.append(right[j])
            j += 1
            count += len(left) - i
        else:
            merged.append(left[i])
            i += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return count, merged


def _tied_pairs(sorted_keys):
    total, run = 0, 1
    for a, b in zip(sorted_keys, sorted_keys[1:]):
        if a == b:
            run += 1
        else:
            total += run * (run - 1) // 2
            run = 1
    return total + run * (run - 1) // 2 if sorted_keys else 0


def kendall(xs, ys):
    """Concordant, discordant and tie counts in O(n log n): sort by x, then
    count inversions of y by merge sort. Order is decided by exact
    comparison, so the counts are the same for any strictly increasing
    transformation of either sample."""
    xs, ys = require_exact(xs, "an observation"), require_exact(ys, "an observation")
    if len(xs) != len(ys):
        raise DimensionError("samples differ in length")
    n = len(xs)
    pairs = sorted(zip(xs, ys))
    tied_x = _tied_pairs([p[0] for p in pairs])
    tied_both = _tied_pairs(pairs)
    tied_y = _tied_pairs(sorted(ys))
    discordant, _ = _inversions([p[1] for p in pairs])
    concordant = n * (n - 1) // 2 - tied_x - tied_y + tied_both - discordant
    return KendallCounts(concordant, discordant, tied_x - tied_both, tied_y - tied_both, tied_both)


def kendall_direct(xs, ys):
    """The same counts by comparing every pair: the O(n^2) definition, kept
    as an independent check of ``kendall``."""
    xs, ys = require_exact(xs, "an observation"), require_exact(ys, "an observation")
    if len(xs) != len(ys):
        raise DimensionError("samples differ in length")
    c = d = tx = ty = tb = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            sx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            sy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if sx == 0 and sy == 0:
                tb += 1
            elif sx == 0:
                tx += 1
            elif sy == 0:
                ty += 1
            elif sx == sy:
                c += 1
            else:
                d += 1
    return KendallCounts(c, d, tx, ty, tb)


def spearman(xs, ys):
    """Spearman's rho: the correlation of the midranks."""
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys):
        raise DimensionError("samples differ in length")
    if len(xs) < 2:
        raise DomainError("rho needs at least two observations")
    g = Gram.of(zip(midranks(xs), midranks(ys)))
    return g.correlation(0, 1)


def sign_agreement(xs, ys):
    """(agree, disagree, zero): counts of pairs of signs that match, differ,
    or involve a zero."""
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys):
        raise DimensionError("samples differ in length")
    agree = disagree = zero = 0
    for x, y in zip(xs, ys):
        sx, sy = (x > 0) - (x < 0), (y > 0) - (y < 0)
        if sx == 0 or sy == 0:
            zero += 1
        elif sx == sy:
            agree += 1
        else:
            disagree += 1
    return agree, disagree, zero
