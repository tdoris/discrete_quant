"""Native discrete dependence: count tables, count tensors and rank statistics.

Observations are mapped to a finite alphabet by a declared symbol map, joint
occurrences are counted, and every statistic is read from the integer counts:

    conditional probability   N_ij / N_i.
    departure from independence   R_ij = N * N_ij - N_i. * N_.j
    total variation           sum |R_ij| / (2 N^2)
    Pearson chi-squared       sum R_ij^2 / (N * N_i. * N_.j)
    directional agreement     (same - opposite) / (same + opposite)

Counts are kept separate from any smoothing. Missing observations are never
encoded as a symbol value: they are either excluded and tallied, or classified
under the explicit ``MISSING`` symbol, according to the table's declared policy.

Kendall's tau-b is computed from exact concordant/discordant/tie counts, with
ordering decided by exact comparison.

Mutual information needs logarithms and is generally irrational. What is exact
is exp(N * MI), a rational; comparisons use it, and a float is produced only by
the explicit boundary method.
"""

from bisect import bisect_right
from enum import IntEnum
from math import log
from typing import NamedTuple

from .errors import StrictTypeError, UndefinedError
from .radical import RadicalRatio
from .rational import Rational, _ordering
from .strict import require_int


# -- symbols ------------------------------------------------------------------

class _Missing:
    __slots__ = ()

    def __repr__(self):
        return "MISSING"


MISSING = _Missing()


class Direction(IntEnum):
    DOWN = -1
    UNCHANGED = 0
    UP = 1


DIRECTIONS = (Direction.DOWN, Direction.UNCHANGED, Direction.UP)


def _exact(value, name="value"):
    """An int or Rational, as a Rational. Floats and bools are rejected."""
    r = Rational._coerce(value)
    if r is None:
        raise StrictTypeError(f"{name} must be an int or Rational, got {type(value).__name__}")
    return r


def direction(value):
    """The minimal alphabet: the sign of an exact change or return."""
    if value is MISSING:
        return MISSING
    return Direction(_exact(value).sign)


class Bands:
    """A magnitude alphabet from exact rational edges.

    With edges e_0 < e_1 < ... < e_{k-1}, band 0 is x < e_0, band i is
    e_{i-1} <= x < e_i and band k is x >= e_{k-1}. Membership is decided by
    exact comparison, so a value exactly on an edge always lands in the upper
    band. Edges must be fixed before the data they classify is seen.
    """

    def __init__(self, edges):
        self.edges = tuple(_exact(e, "edge") for e in edges)
        if not self.edges:
            raise ValueError("at least one edge is required")
        if any(a >= b for a, b in zip(self.edges, self.edges[1:])):
            raise ValueError("edges must be strictly increasing")
        self.alphabet = tuple(range(len(self.edges) + 1))

    def __call__(self, value):
        if value is MISSING:
            return MISSING
        return bisect_right(self.edges, _exact(value))


# -- two-way count table ------------------------------------------------------

class CountTable:
    """Joint counts N_ij of two symbol streams on one alignment clock.

    ``missing`` declares what happens to an observation where either side is
    ``MISSING``: ``"exclude"`` (default) leaves it out of N and tallies it in
    ``excluded``; ``"classify"`` requires ``MISSING`` to be a member of the
    relevant alphabet and counts it like any other symbol.
    """

    def __init__(self, x_alphabet, y_alphabet, missing="exclude"):
        self.x_alphabet = tuple(x_alphabet)
        self.y_alphabet = tuple(y_alphabet)
        for alphabet in (self.x_alphabet, self.y_alphabet):
            if not alphabet or len(set(alphabet)) != len(alphabet):
                raise ValueError("an alphabet needs distinct symbols")
        if missing not in ("exclude", "classify"):
            raise ValueError("missing policy must be 'exclude' or 'classify'")
        self.missing = missing
        self._xi = {s: i for i, s in enumerate(self.x_alphabet)}
        self._yi = {s: i for i, s in enumerate(self.y_alphabet)}
        self.counts = [[0] * len(self.y_alphabet) for _ in self.x_alphabet]
        self.excluded = 0

    @classmethod
    def from_symbols(cls, xs, ys, x_alphabet, y_alphabet, missing="exclude"):
        xs, ys = list(xs), list(ys)
        if len(xs) != len(ys):
            raise ValueError("streams must be aligned (same length)")
        table = cls(x_alphabet, y_alphabet, missing)
        for x, y in zip(xs, ys):
            table.update(x, y)
        return table

    def _locate(self, x, y):
        if self.missing == "exclude" and (x is MISSING or y is MISSING):
            return None
        try:
            return self._xi[x], self._yi[y]
        except KeyError:
            raise ValueError(f"symbol pair ({x!r}, {y!r}) is outside the declared alphabets") from None
        except TypeError:
            raise StrictTypeError("symbols must be hashable members of the alphabet") from None

    def update(self, x, y):
        cell = self._locate(x, y)
        if cell is None:
            self.excluded += 1
        else:
            self.counts[cell[0]][cell[1]] += 1

    def remove(self, x, y):
        """Remove a previously counted observation (rolling windows)."""
        cell = self._locate(x, y)
        if cell is None:
            if self.excluded == 0:
                raise ValueError("no excluded observation to remove")
            self.excluded -= 1
        else:
            if self.counts[cell[0]][cell[1]] == 0:
                raise ValueError("no such observation to remove")
            self.counts[cell[0]][cell[1]] -= 1

    def _compatible(self, other):
        if not isinstance(other, CountTable):
            raise StrictTypeError("expected a CountTable")
        if (other.x_alphabet, other.y_alphabet, other.missing) != \
                (self.x_alphabet, self.y_alphabet, self.missing):
            raise ValueError("tables differ in alphabet or missing-data policy")

    def merge(self, other):
        self._compatible(other)
        for row, other_row in zip(self.counts, other.counts):
            for j, c in enumerate(other_row):
                row[j] += c
        self.excluded += other.excluded

    def __add__(self, other):
        if not isinstance(other, CountTable):
            return NotImplemented
        out = CountTable(self.x_alphabet, self.y_alphabet, self.missing)
        out.merge(self)
        out.merge(other)
        return out

    def __eq__(self, other):
        if not isinstance(other, CountTable):
            return NotImplemented
        return (self.x_alphabet, self.y_alphabet, self.missing, self.counts, self.excluded) == \
            (other.x_alphabet, other.y_alphabet, other.missing, other.counts, other.excluded)

    __hash__ = None

    # -- counts ---------------------------------------------------------------

    def _checked(self):
        for row in self.counts:
            for c in row:
                require_int(c, "count")
                if c < 0:
                    raise ValueError("counts must be non-negative")
        return self.counts

    def count(self, x, y):
        return self._checked()[self._xi[x]][self._yi[y]]

    @property
    def total(self):
        return sum(sum(row) for row in self._checked())

    def row_totals(self):
        return [sum(row) for row in self._checked()]

    def column_totals(self):
        return [sum(col) for col in zip(*self._checked())]

    def _need_total(self):
        n = self.total
        if n == 0:
            raise UndefinedError("the table is empty")
        return n

    # -- exact statistics -----------------------------------------------------

    def conditional(self, x, y):
        """P(Y = y | X = x) = N_xy / N_x. ."""
        i, j = self._xi[x], self._yi[y]
        row = self.row_totals()[i]
        if row == 0:
            raise UndefinedError(f"no observations with X = {x!r}")
        return Rational(self.counts[i][j], row)

    def smoothed_conditional(self, x, y, alpha, prior="uniform"):
        """Shrunk estimate of P(Y = y | X = x); the counts are not modified.

        ``prior="uniform"``: (N_xy + alpha) / (N_x. + K alpha), K = |Y alphabet|.
        ``prior="pooled"``:  (N_xy + K alpha p_y) / (N_x. + K alpha), with
        p_y = N_.y / N the pooled column frequency. ``alpha`` is a non-negative
        Rational pseudo-count per cell; alpha = 0 gives the raw conditional.
        """
        a = _exact(alpha, "alpha")
        if a < 0:
            raise ValueError("alpha must be non-negative")
        i, j = self._xi[x], self._yi[y]
        k = len(self.y_alphabet)
        row = self.row_totals()[i]
        if prior == "uniform":
            weight = a
        elif prior == "pooled":
            weight = a * k * Rational(self.column_totals()[j], self._need_total())
        else:
            raise ValueError("prior must be 'uniform' or 'pooled'")
        denominator = a * k + row
        if denominator == 0:
            raise UndefinedError(f"no observations with X = {x!r} and no smoothing")
        return (weight + self.counts[i][j]) / denominator

    def departure(self):
        """R_ij = N * N_ij - N_i. * N_.j. All zero iff empirically independent."""
        n = self._need_total()
        rows, cols = self.row_totals(), self.column_totals()
        return [[n * c - rows[i] * cols[j] for j, c in enumerate(row)]
                for i, row in enumerate(self.counts)]

    def total_variation(self):
        """Total-variation distance between the empirical joint distribution
        and the product of its marginals: sum |R_ij| / (2 N^2), in [0, 1)."""
        n = self._need_total()
        return Rational(sum(abs(r) for row in self.departure() for r in row), 2 * n * n)

    def chi_squared(self):
        """Pearson chi-squared, sum (N_ij - E_ij)^2 / E_ij with E_ij =
        N_i. N_.j / N, as an exact Rational. Symbols that never occur are left
        out (their expected counts are zero). Significance needs a reference
        distribution or a permutation procedure; that is not provided here."""
        n = self._need_total()
        rows, cols = self.row_totals(), self.column_totals()
        total = Rational(0)
        for i, row in enumerate(self.departure()):
            for j, r in enumerate(row):
                if rows[i] and cols[j]:
                    total = total + Rational(r * r, n * rows[i] * cols[j])
        return total

    def degrees_of_freedom(self):
        rows = sum(1 for r in self.row_totals() if r)
        cols = sum(1 for c in self.column_totals() if c)
        return max(rows - 1, 0) * max(cols - 1, 0)

    def mutual_information_exp(self):
        """exp(N * MI) exactly, as the rational

            prod_ij ( N N_ij / (N_i. N_.j) ) ^ N_ij

        over non-empty cells. It is 1 iff the table is empirically
        independent and exceeds 1 otherwise. Can be a very large number."""
        n = self._need_total()
        rows, cols = self.row_totals(), self.column_totals()
        num = den = 1
        for i, row in enumerate(self.counts):
            for j, c in enumerate(row):
                if c:
                    num *= (n * c) ** c
                    den *= (rows[i] * cols[j]) ** c
        return Rational(num, den)

    def mutual_information_float(self):
        """Mutual information in nats as a float, for the reporting boundary.
        Computed from the exact counts; the logarithms are the only inexact
        step."""
        n = self._need_total()
        rows, cols = self.row_totals(), self.column_totals()
        return sum(c * (log(n * c) - log(rows[i] * cols[j]))
                   for i, row in enumerate(self.counts) for j, c in enumerate(row) if c) / n


def compare_mutual_information(a, b):
    """Exact three-way comparison of two tables' mutual information.

    MI_a > MI_b  iff  exp(N_a MI_a)^N_b > exp(N_b MI_b)^N_a; both sides are
    rationals, so no logarithm is evaluated.
    """
    ea, eb = a.mutual_information_exp(), b.mutual_information_exp()
    na, nb = a.total, b.total
    return _ordering(ea.num ** nb * eb.den ** na - eb.num ** na * ea.den ** nb)


class Agreement(NamedTuple):
    value: Rational      # (same - opposite) / (same + opposite)
    coverage: Rational   # (same + opposite) / N: share of observations that count
    same: int
    opposite: int


def directional_agreement(table, up=Direction.UP, down=Direction.DOWN):
    """Agreement of non-zero directions, conditional on both sides moving.

    Always read it with its coverage and the marginals: high agreement can come
    from a shared drift or factor exposure rather than from useful dependence.
    """
    same = table.count(up, up) + table.count(down, down)
    opposite = table.count(up, down) + table.count(down, up)
    n = table._need_total()
    if same + opposite == 0:
        raise UndefinedError("no observation has both sides moving")
    return Agreement(Rational(same - opposite, same + opposite),
                     Rational(same + opposite, n), same, opposite)


# -- sparse count tensor ------------------------------------------------------

class CountTensor:
    """Sparse counts over named axes, e.g. ("x", "y", "regime", "lag").

    Only observed cells are stored. A two-way ``CountTable`` is obtained by
    fixing the other axes; marginalising sums them out.
    """

    def __init__(self, axes):
        self.axes = tuple(axes)
        if not self.axes or len(set(self.axes)) != len(self.axes):
            raise ValueError("axes need distinct names")
        self.cells = {}

    def update(self, key, count=1):
        key = tuple(key)
        if len(key) != len(self.axes):
            raise ValueError(f"key has {len(key)} coordinates, expected {len(self.axes)}")
        require_int(count, "count")
        new = self.cells.get(key, 0) + count
        if new < 0:
            raise ValueError("counts must be non-negative")
        if new:
            self.cells[key] = new
        else:
            self.cells.pop(key, None)

    def merge(self, other):
        if not isinstance(other, CountTensor) or other.axes != self.axes:
            raise ValueError("tensors differ in axes")
        for key, c in other.cells.items():
            self.update(key, c)

    @property
    def total(self):
        return sum(self.cells.values())

    def marginal(self, axes):
        """Sum out every axis not named."""
        idx = [self.axes.index(a) for a in axes]
        out = CountTensor(axes)
        for key, c in self.cells.items():
            out.update(tuple(key[i] for i in idx), c)
        return out

    def table(self, x_axis, y_axis, x_alphabet, y_alphabet, **fixed):
        """The two-way table of ``x_axis`` against ``y_axis`` with the axes in
        ``fixed`` held at the given values and any remaining axes summed out.
        Cells outside the given alphabets are an error, not silently dropped."""
        xi, yi = self.axes.index(x_axis), self.axes.index(y_axis)
        unknown = set(fixed) - set(self.axes)
        if unknown or {x_axis, y_axis} & set(fixed):
            raise ValueError("fixed axes must be other named axes of the tensor")
        held = [(self.axes.index(a), v) for a, v in fixed.items()]
        out = CountTable(x_alphabet, y_alphabet, missing="classify")
        for key, c in self.cells.items():
            if all(key[i] == v for i, v in held):
                cell = out._locate(key[xi], key[yi])
                out.counts[cell[0]][cell[1]] += c
        return out


def lagged_table(xs, ys, lag, x_alphabet, y_alphabet, missing="exclude"):
    """Counts of (X_t, Y_{t+lag}) for a non-negative lag: does X lead Y?

    The symbol at t is paired only with a strictly later (or, at lag 0,
    simultaneous) symbol, so a feature built from this table at time t+lag
    uses nothing from after t+lag.
    """
    require_int(lag, "lag")
    if lag < 0:
        raise ValueError("lag must be non-negative; swap the streams to test the other direction")
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys):
        raise ValueError("streams must be aligned (same length)")
    n = len(xs) - lag
    return CountTable.from_symbols(xs[:max(n, 0)], ys[lag:], x_alphabet, y_alphabet, missing)


# -- Kendall's tau ------------------------------------------------------------

class KendallCounts(NamedTuple):
    n: int
    concordant: int
    discordant: int
    ties_x: int      # tied in x only
    ties_y: int      # tied in y only
    ties_both: int

    def tau_a(self):
        """(C - D) / (n (n-1) / 2); ignores ties."""
        if self.n < 2:
            raise UndefinedError("Kendall's tau requires n >= 2")
        return Rational(2 * (self.concordant - self.discordant), self.n * (self.n - 1))

    def tau_b(self):
        """(C - D) / sqrt((C + D + T_x)(C + D + T_y)), exact as a radical.
        Both-tied pairs are excluded. Undefined if either variable is
        constant."""
        if self.n < 2:
            raise UndefinedError("Kendall's tau requires n >= 2")
        cd = self.concordant + self.discordant
        a, b = cd + self.ties_x, cd + self.ties_y
        if a == 0 or b == 0:
            raise UndefinedError("Kendall's tau-b is undefined when a variable is constant")
        return RadicalRatio.ratio(self.concordant - self.discordant, a * b)


def _inversions(values):
    """Number of pairs i < j with values[i] > values[j] (merge sort)."""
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


def kendall_counts(xs, ys):
    """Concordant, discordant and tie counts for two aligned exact series, in
    O(n log n). Ordering is by exact comparison of ints / Rationals, so it is
    the same for simple, gross or (conceptually) log returns."""
    xs = [_exact(x, "x") for x in xs]
    ys = [_exact(y, "y") for y in ys]
    if len(xs) != len(ys):
        raise ValueError("series must be aligned (same length)")
    n = len(xs)
    pairs = sorted(zip(xs, ys))
    pairs_total = n * (n - 1) // 2
    tied_x = _tied_pairs([p[0] for p in pairs])
    tied_both = _tied_pairs(pairs)
    tied_y = _tied_pairs(sorted(ys))
    discordant, _ = _inversions([p[1] for p in pairs])
    concordant = pairs_total - tied_x - tied_y + tied_both - discordant
    return KendallCounts(n, concordant, discordant, tied_x - tied_both,
                         tied_y - tied_both, tied_both)


def kendall_tau_b(xs, ys):
    return kendall_counts(xs, ys).tau_b()


def compare_kendall(a, b):
    """Exact three-way comparison of two tau-b values."""
    return a.tau_b().compare(b.tau_b())
