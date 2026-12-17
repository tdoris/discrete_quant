"""Sufficient statistics and exact second-moment quantities.

``Gram`` accumulates n, the column sums and the matrix of cross-products of
a fixed set of columns: the matrix Z^t Z of the data matrix with a leading
column of ones. For disjoint datasets it adds; a known contribution can be
subtracted again. Means, variances, covariances and least-squares fits are
rational functions of it.

A correlation is C / sqrt(A B), which is generally irrational. It is kept
as the exact triple (C, A, B) in ``Correlation``; thresholds and
comparisons between two correlations are decided with integer arithmetic,
and an algebraic value is available on request.
"""

from fractions import Fraction

from ..core import DimensionError, DomainError, Ordering, Q, StrictTypeError, is_int, ordering_of
from ..operators import linalg
from ..scalar.algebraic import Algebraic


class Gram:
    __slots__ = ("k", "n", "sums", "cross")

    def __init__(self, k):
        if not isinstance(k, int) or k < 1:
            raise DimensionError("number of columns must be a positive int")
        self.k = k
        self.n = 0
        self.sums = [Fraction(0)] * k
        self.cross = [[Fraction(0)] * k for _ in range(k)]

    @classmethod
    def of(cls, rows):
        rows = list(rows)
        if not rows:
            raise DimensionError("no rows")
        g = cls(len(rows[0]))
        for r in rows:
            g.add(r)
        return g

    def add(self, row, weight=1):
        """Add one observation (``weight`` -1 removes it again)."""
        row = [Q(x) for x in row]
        if len(row) != self.k:
            raise DimensionError("row has the wrong number of columns")
        if not is_int(weight):
            raise StrictTypeError("an observation weight must be an int")
        self.n += weight
        for i, x in enumerate(row):
            self.sums[i] += weight * x
            for j in range(i, self.k):
                v = weight * x * row[j]
                self.cross[i][j] += v
                if j != i:
                    self.cross[j][i] += v
        return self

    def _same(self, other):
        if not isinstance(other, Gram) or other.k != self.k:
            raise DimensionError("statistics are over different columns")

    def __add__(self, other):
        """Statistics of the union of two disjoint datasets."""
        self._same(other)
        out = Gram(self.k)
        out.n = self.n + other.n
        out.sums = [a + b for a, b in zip(self.sums, other.sums)]
        out.cross = [[a + b for a, b in zip(r, s)] for r, s in zip(self.cross, other.cross)]
        return out

    def __sub__(self, other):
        """Remove a known sub-dataset."""
        self._same(other)
        if other.n > self.n:
            raise DomainError("cannot remove more observations than are held")
        out = Gram(self.k)
        out.n = self.n - other.n
        out.sums = [a - b for a, b in zip(self.sums, other.sums)]
        out.cross = [[a - b for a, b in zip(r, s)] for r, s in zip(self.cross, other.cross)]
        if any(out.cross[i][i] < 0 for i in range(self.k)):
            raise DomainError("the removed statistics are not a sub-dataset of these")
        return out

    def __eq__(self, other):
        return (isinstance(other, Gram) and self.k == other.k and self.n == other.n
                and self.sums == other.sums and self.cross == other.cross)

    __hash__ = None

    def matrix(self):
        """The full (k+1) x (k+1) matrix Z^t Z, ones column first."""
        top = [Fraction(self.n)] + list(self.sums)
        return [top] + [[self.sums[i]] + list(self.cross[i]) for i in range(self.k)]

    def _need(self, n):
        if self.n < n:
            raise DomainError(f"needs at least {n} observations, have {self.n}")

    def mean(self, i):
        self._need(1)
        return self.sums[i] / self.n

    def scatter(self, i, j):
        """n * sum(x y) - sum(x) sum(y): n squared times the covariance."""
        return self.n * self.cross[i][j] - self.sums[i] * self.sums[j]

    def covariance(self, i, j, sample=False):
        self._need(2 if sample else 1)
        return self.scatter(i, j) / (self.n * (self.n - 1 if sample else self.n))

    def variance(self, i, sample=False):
        return self.covariance(i, i, sample)

    def covariance_matrix(self, sample=False):
        return [[self.covariance(i, j, sample) for j in range(self.k)] for i in range(self.k)]

    def correlation(self, i, j):
        self._need(2)
        return Correlation(self.scatter(i, j), self.scatter(i, i), self.scatter(j, j))

    def regression(self, y, xs, intercept=True):
        """Least squares of column y on columns xs. Returns a ``Fit``."""
        xs = list(xs)
        if y in xs:
            raise DomainError("the response cannot also be a regressor")
        self._need(1)
        z = self.matrix()
        cols = ([0] if intercept else []) + [i + 1 for i in xs]
        g = [[z[a][b] for b in cols] for a in cols]
        h = [z[a][y + 1] for a in cols]
        res = linalg.solve(g, h)
        if isinstance(res, linalg.Inconsistent):
            raise DomainError("normal equations are inconsistent")  # cannot happen for a Gram matrix
        beta = res.solution if isinstance(res, linalg.Unique) else res.particular
        rss = z[y + 1][y + 1] - linalg.dot(beta, h)
        tss = z[y + 1][y + 1] - (self.sums[y] ** 2 / self.n if intercept else 0)
        return Fit(tuple(beta), isinstance(res, linalg.Unique), rss, tss, res)


class Fit:
    """A least-squares fit. ``unique`` is False when the regressors are
    collinear; the coefficients are then one minimiser among a family
    (``system`` describes it) but ``rss`` is the same for all of them."""

    __slots__ = ("coefficients", "unique", "rss", "tss", "system")

    def __init__(self, coefficients, unique, rss, tss, system):
        self.coefficients = coefficients
        self.unique = unique
        self.rss = rss
        self.tss = tss
        self.system = system

    @property
    def r_squared(self):
        if self.tss == 0:
            raise DomainError("the response has no variation")
        return 1 - self.rss / self.tss

    def __repr__(self):
        return f"Fit({[str(c) for c in self.coefficients]}, unique={self.unique}, rss={self.rss})"


class Correlation:
    """The exact value C / sqrt(A * B) with A, B >= 0."""

    __slots__ = ("c", "a", "b")

    def __init__(self, c, a, b):
        self.c, self.a, self.b = Q(c), Q(a), Q(b)
        if self.a < 0 or self.b < 0:
            raise DomainError("scatter terms must be non-negative")
        if self.c * self.c > self.a * self.b:
            raise DomainError("not a correlation: C^2 exceeds A B")

    @property
    def defined(self):
        """False when either variable is constant."""
        return self.a > 0 and self.b > 0

    def _need(self):
        if not self.defined:
            raise DomainError("correlation is undefined: a variable is constant")

    def sign(self):
        self._need()
        return (self.c > 0) - (self.c < 0)

    def compare_to(self, threshold):
        """Exact Ordering of the correlation against a rational threshold."""
        self._need()
        t = Q(threshold)
        sc, st = self.sign(), (t > 0) - (t < 0)
        if sc != st:
            return ordering_of(sc - st)
        if sc == 0:
            return Ordering.EQUAL
        lhs, rhs = self.c * self.c, t * t * self.a * self.b
        return ordering_of(sc * ((lhs > rhs) - (lhs < rhs)))

    def exceeds(self, threshold):
        return self.compare_to(threshold) is Ordering.GREATER

    def compare(self, other):
        """Exact Ordering against another correlation."""
        self._need()
        other._need()
        s1, s2 = self.sign(), other.sign()
        if s1 != s2:
            return ordering_of(s1 - s2)
        if s1 == 0:
            return Ordering.EQUAL
        lhs = self.c * self.c * other.a * other.b
        rhs = other.c * other.c * self.a * self.b
        return ordering_of(s1 * ((lhs > rhs) - (lhs < rhs)))

    def squared(self):
        self._need()
        return self.c * self.c / (self.a * self.b)

    def value(self):
        """The correlation as an exact algebraic number."""
        self._need()
        return Algebraic.of(self.c) / Algebraic.of(self.a * self.b).sqrt()

    def __repr__(self):
        return f"Correlation({self.c} / sqrt({self.a} * {self.b}))"
