"""Exact portfolio risk on integer return matrices.

For an n x m matrix X of aligned integer observations (rows are dates, columns
are instruments) with column sums s, the covariance numerator is the integer
matrix

    K = n X'X - s s',        Sigma = K / (n (n-1) S^2)

for a common return scale S. For any integer vector v,

    v'Kv = n * sum(z_t^2) - (sum z_t)^2 >= 0,   z = X v

so K is exactly positive semidefinite whenever every instrument is observed on
the same rows. Pairwise deletion over different samples can break this
regardless of arithmetic; ``psd_check`` decides it exactly.

Per-instrument scales are supported throughout: pass ``scales`` as a sequence
and column i is read as x_i / scales[i].

A ``GramAccumulator`` built from a schema (an integer
``dcm.stats.schema.Schema`` with one field per instrument) knows its
instruments and their scales. It merges only with an accumulator whose
schema is equal, its read-outs use the declared scales, and an explicit
``scales`` that disagrees raises ``ScaleMismatchError``.
"""

from math import lcm
from typing import NamedTuple

from ..dcm.core import ordering_of
from ..dcm.operators import linalg
from ..dcm.stats.schema import Schema, require_same
from ..dcm.stats.sufficient import Gram
from .errors import ScaleMismatchError, StrictTypeError, UndefinedError
from .moments import Moments, integer_schema
from .radical import RadicalRatio
from ..dcm.scalar.semiring import INTEGER
from .rational import Rational, semiring_for
from .strict import require_int


# -- helpers ------------------------------------------------------------------

def _int_vector(v, m, name="vector"):
    v = list(v)
    if len(v) != m:
        raise ValueError(f"{name} has length {len(v)}, expected {m}")
    for x in v:
        require_int(x, name)
    return v


def _scale_list(scales, m):
    if type(scales) is int:
        scales = [scales] * m
    scales = _int_vector(scales, m, "scales")
    if any(s <= 0 for s in scales):
        raise ValueError("scales must be positive")
    return scales


def _positive_int(x, name):
    require_int(x, name)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _checked_matrix(matrix):
    """A square matrix whose entries are all Python int or Rational."""
    rows = [list(row) for row in matrix]
    m = len(rows)
    for row in rows:
        if len(row) != m:
            raise ValueError("matrix must be square")
        for x in row:
            if Rational._coerce(x) is None:
                raise StrictTypeError(
                    f"matrix entries must be int or Rational, got {type(x).__name__}"
                )
    return rows


def quadratic_form(matrix, v):
    """v' M v for an integer (or Rational) square matrix and integer vector."""
    matrix = _checked_matrix(matrix)
    v = _int_vector(v, len(matrix))
    if semiring_for(*matrix) is INTEGER:
        # the foundation's product in the integer semiring: ints in, an int out
        return sum(x * y for x, y in zip(v, linalg.matvec(matrix, v, INTEGER)))
    # mixed int / Rational entries: sum term by term over the non-zero
    # weights, so each result has the type its own terms give it
    m = len(matrix)
    return sum(v[i] * sum(matrix[i][j] * v[j] for j in range(m) if v[j]) for i in range(m) if v[i])


def _integer_matrix(matrix):
    """Scale a symmetric int/Rational matrix by a positive integer so that all
    entries are ints. Returns the integer matrix."""
    rows = [[Rational._coerce(x) for x in row] for row in _checked_matrix(matrix)]
    m = len(rows)
    scale = lcm(*(x.den for row in rows for x in row)) if m else 1
    return [[x.num * (scale // x.den) for x in row] for row in rows]


# -- accumulator --------------------------------------------------------------

class GramAccumulator:
    """Mergeable sufficient statistics for an m-instrument covariance matrix:
    the row count n, column sums s and the cross-product matrix Q = X'X."""

    def __init__(self, m):
        """``m`` is the number of instruments, or a schema naming them."""
        if isinstance(m, Schema):
            self.schema, m = integer_schema(m), len(m)
        else:
            self.schema = None
            _positive_int(m, "m")
        self.m = m
        self.n = 0
        self.s = [0] * m
        self.q = [[0] * m for _ in range(m)]

    @classmethod
    def from_rows(cls, rows, schema=None):
        rows = list(rows)
        if not rows:
            raise ValueError("no rows")
        acc = cls(len(rows[0]) if schema is None else schema)
        for row in rows:
            acc.update(row)
        return acc

    @classmethod
    def from_columns(cls, columns, schema=None):
        columns = [list(c) for c in columns]
        if len({len(c) for c in columns}) != 1:
            raise ValueError("columns must be aligned (same length)")
        return cls.from_rows(zip(*columns), schema)

    def copy(self):
        acc = GramAccumulator(self.schema or self.m)
        acc.merge(self)
        return acc

    def __setstate__(self, state):
        """Also loads a pickle written before accumulators had a schema."""
        self.schema = None
        self.__dict__.update(state)

    def to_gram(self):
        """The same statistics as a foundation ``Gram``, with the schema if
        there is one."""
        self.K()                                  # checks that the state is integer
        g = Gram(integer_schema(self.schema) or self.m)
        g.n, g.sums, g.cross = self.n, list(self.s), [list(row) for row in self.q]
        return g

    @classmethod
    def from_gram(cls, gram):
        """From a foundation ``Gram`` whose statistics are integers."""
        if not isinstance(gram, Gram):
            raise StrictTypeError("from_gram expects a dcm Gram")
        values = [gram.n, *gram.sums, *(v for row in gram.cross for v in row)]
        if any(v.denominator != 1 for v in values):
            raise StrictTypeError("the statistics are not integers")
        acc = cls(gram.schema or gram.k)
        acc.n = gram.n
        acc.s = [int(v) for v in gram.sums]
        acc.q = [[int(v) for v in row] for row in gram.cross]
        return acc

    def _scales(self, scales):
        """Per-instrument scales for a read-out: the declared ones, which
        an explicit argument may repeat but not contradict; 1 with no
        schema."""
        declared = None
        if self.schema is not None:
            declared = [int(x) for x in integer_schema(self.schema).scales]
        if scales is None:
            return [1] * self.m if declared is None else declared
        given = _scale_list(scales, self.m)
        if declared is not None and given != declared:
            raise ScaleMismatchError("the scales asked for are not the ones the schema declares")
        return given

    def _apply(self, row, sign):
        row = _int_vector(row, self.m, "row")
        self.n += sign
        for i, x in enumerate(row):
            if x:
                self.s[i] += sign * x
                qi = self.q[i]
                for j, y in enumerate(row):
                    if y:
                        qi[j] += sign * x * y

    def update(self, row):
        self._apply(row, 1)

    def remove(self, row):
        """Remove a previously added row (rolling windows)."""
        if self.n == 0:
            raise ValueError("cannot remove from an empty accumulator")
        self._apply(row, -1)

    def merge(self, other):
        if not isinstance(other, GramAccumulator):
            raise StrictTypeError("merge expects a GramAccumulator")
        if other.m != self.m:
            raise ValueError("accumulators cover different numbers of instruments")
        require_same(integer_schema(self.schema), integer_schema(other.schema), "accumulators")
        self.n += other.n
        for i in range(self.m):
            self.s[i] += other.s[i]
            for j in range(self.m):
                self.q[i][j] += other.q[i][j]

    def __add__(self, other):
        if not isinstance(other, GramAccumulator):
            return NotImplemented
        acc = self.copy()
        acc.merge(other)
        return acc

    def __eq__(self, other):
        if not isinstance(other, GramAccumulator):
            return NotImplemented
        return ((self.m, self.n, self.s, self.q, self.schema)
                == (other.m, other.n, other.s, other.q, other.schema))

    __hash__ = None

    # -- exact read-outs ------------------------------------------------------

    def _need(self, n_min, what):
        if self.n < n_min:
            raise UndefinedError(f"{what} requires n >= {n_min}, have n = {self.n}")

    def K(self):
        """Integer covariance numerator n X'X - s s'."""
        n, s, q = self.n, self.s, self.q
        # fields are plain attributes: check them before any arithmetic
        require_int(n, "accumulator state")
        _int_vector(s, self.m, "accumulator state")
        for row in q:
            _int_vector(row, self.m, "accumulator state")
        return [[n * q[i][j] - s[i] * s[j] for j in range(self.m)] for i in range(self.m)]

    def pair_moments(self, i, j):
        """The bivariate ``Moments`` of instruments i and j. With a schema
        and i != j the result carries the schema of the two fields."""
        schema = None
        if self.schema is not None and i != j:
            names = integer_schema(self.schema).names
            schema = self.schema.select([names[i], names[j]])
        mo = Moments(schema)
        mo.n, mo.sx, mo.sy = self.n, self.s[i], self.s[j]
        mo.qx, mo.qy, mo.qxy = self.q[i][i], self.q[j][j], self.q[i][j]
        return mo

    def covariance(self, scales=None):
        """Sample covariance matrix of Rationals, K_ij / (n (n-1) S_i S_j)."""
        self._need(2, "sample covariance")
        sc = self._scales(scales)
        d = self.n * (self.n - 1)
        k = self.K()
        return [[Rational(k[i][j], d * sc[i] * sc[j]) for j in range(self.m)]
                for i in range(self.m)]

    def portfolio_variance(self, v, weight_den=1, scales=None):
        """Variance of the portfolio with weights v / weight_den:
        v'Kv / (n (n-1) S^2 W^2)."""
        self._need(2, "portfolio variance")
        v = _int_vector(v, self.m, "weights")
        w = _positive_int(weight_den, "weight_den")
        sc = self._scales(scales)
        common = lcm(*sc)
        u = [vi * (common // si) for vi, si in zip(v, sc)]
        return Rational(quadratic_form(self.K(), u),
                        self.n * (self.n - 1) * common * common * w * w)

    def portfolio_volatility(self, v, weight_den=1, scales=None):
        return RadicalRatio.sqrt_of(self.portfolio_variance(v, weight_den, scales))


def compare_portfolio_variance(acc, v1, v2, weight_den1=1, weight_den2=1, scales=None):
    """Exact three-way comparison of two portfolios' variances (and so of
    their volatilities), with no square root."""
    a = acc.portfolio_variance(v1, weight_den1, scales)
    b = acc.portfolio_variance(v2, weight_den2, scales)
    return ordering_of((a > b) - (a < b))


def volatility_within_budget(acc, v, budget, weight_den=1, scales=None, periods=1):
    """Exact risk-budget predicate: sqrt(periods) * volatility <= budget.

    ``budget`` is a non-negative Rational volatility limit and ``periods`` the
    annualisation count (e.g. 252). Decided as periods * variance <= budget^2.
    """
    limit = Rational._coerce(budget)
    if limit is None:
        raise StrictTypeError("budget must be a Rational or int")
    if limit < 0:
        raise ValueError("budget must be non-negative")
    _positive_int(periods, "periods")
    return acc.portfolio_variance(v, weight_den, scales) * periods <= limit * limit


# -- positive semidefiniteness ------------------------------------------------

# (is_psd, rank, is_pd): rank is exact when is_psd, else the pivots taken.
PsdResult = linalg.PsdDecision


def psd_check(matrix):
    """Exact positive-semidefiniteness test for a symmetric int/Rational matrix.

    The decision is the foundation's fraction-free symmetric elimination
    (``dcm.operators.linalg.psd_decide``). No tolerance is involved: a
    singular PSD matrix is reported as PSD with its exact rank. For a result
    that carries a certificate another program can check, use
    ``dcm.operators.linalg.psd_check``.
    """
    return linalg.psd_decide(_checked_matrix(matrix))


def diagonal_target(cov):
    """The diagonal of a covariance matrix as a (PSD) shrinkage target."""
    cov = _checked_matrix(cov)
    m = len(cov)
    return [[cov[i][j] if i == j else Rational(0) for j in range(m)] for i in range(m)]


def shrink(cov, target, weight):
    """(1 - weight) * cov + weight * target, for a Rational weight in [0, 1].
    A convex combination of PSD matrices is PSD."""
    lam = Rational._coerce(weight)
    if lam is None:
        raise StrictTypeError("weight must be a Rational or int")
    if lam < 0 or lam > 1:
        raise ValueError("shrinkage weight must be in [0, 1]")
    cov, target = _checked_matrix(cov), _checked_matrix(target)
    m = len(cov)
    if len(target) != m:
        raise ValueError("target has a different shape")
    keep = 1 - lam
    return [[keep * cov[i][j] + lam * target[i][j] for j in range(m)] for i in range(m)]


# -- exact linear solve and OLS -----------------------------------------------

def solve_exact(a, b):
    """Solve A x = b exactly for a square int/Rational system.

    Delegates to the foundation's solver, which eliminates fraction-free on
    integers. Raises ``UndefinedError`` if A is singular.
    """
    a = [list(row) for row in a]
    b = list(b)
    m = len(a)
    if len(b) != m:
        raise ValueError("right-hand side has the wrong length")
    if any(len(row) != m for row in a):
        raise ValueError("matrix must be square")
    for x in (x for row in a + [b] for x in row):
        if Rational._coerce(x) is None:
            raise StrictTypeError("entries must be int or Rational")
    if m == 0:
        return []
    res = linalg.solve(a, b)
    if not isinstance(res, linalg.Unique):
        raise UndefinedError("singular system: no unique solution")
    return [Rational.from_fraction(x) for x in res.solution]


class OlsResult(NamedTuple):
    betas: list          # Rational slope per regressor, in unscaled units
    intercept: Rational
    r_squared: Rational


def ols(acc, y, xs, scales=None):
    """Exact OLS of instrument ``y`` on instruments ``xs`` with an intercept,
    from the accumulator's sufficient statistics (normal equations on K).

    Raises ``UndefinedError`` for collinear regressors. A constant response is
    also rejected as a whole: its slopes would all be zero but R^2 is
    undefined, and one policy for the result is simpler than a partial one."""
    acc._need(2, "OLS")
    xs = list(xs)
    if y in xs or len(set(xs)) != len(xs) or not xs:
        raise ValueError("regressors must be distinct and exclude the response")
    sc = acc._scales(scales)
    k = acc.K()
    if k[y][y] == 0:
        raise UndefinedError("response has zero variance")
    kxx = [[k[i][j] for j in xs] for i in xs]
    kxy = [k[i][y] for i in xs]
    raw = solve_exact(kxx, kxy)  # slopes in scaled-integer units
    explained = sum((b * c for b, c in zip(raw, kxy)), Rational(0))
    intercept_raw = (Rational(acc.s[y]) - sum((b * acc.s[i] for b, i in zip(raw, xs)),
                                              Rational(0))) / acc.n
    betas = [b * sc[i] / sc[y] for b, i in zip(raw, xs)]
    return OlsResult(betas, intercept_raw / sc[y], explained / k[y][y])


# -- historical scenarios -----------------------------------------------------

def scenario_pnl(quantities, scenarios):
    """P&L per scenario: sum_i quantity_i * change_i. Quantities are integers
    (lots, shares); changes are ints or Rationals (money units per share)."""
    quantities = list(quantities)
    for qty in quantities:
        require_int(qty, "quantity")
    out = []
    for row in scenarios:
        row = list(row)
        if len(row) != len(quantities):
            raise ValueError("scenario width does not match the positions")
        total = Rational(0)
        for qty, change in zip(quantities, row):
            c = Rational._coerce(change)
            if c is None:
                raise StrictTypeError("scenario changes must be int or Rational")
            total = total + c * qty
        out.append(total)
    return out


def _tail(losses, alpha):
    a = alpha if isinstance(alpha, Rational) else None
    if a is None or not (0 < a < 1):
        raise ValueError("alpha must be a Rational strictly between 0 and 1")
    ordered = []
    for x in losses:
        r = Rational._coerce(x)
        if r is None:
            raise StrictTypeError("losses must be int or Rational")
        ordered.append(r)
    if not ordered:
        raise UndefinedError("no scenarios")
    ordered.sort()
    n = len(ordered)
    k = -((-a.num * n) // a.den)  # ceil(alpha * n), 1-indexed order statistic
    return ordered, n, a, k


def historical_var(losses, alpha):
    """Historical value-at-risk: the ceil(alpha*n)-th smallest loss.

    Losses are positive for money lost. With n = 100 and alpha = 95/100 this is
    the 95th smallest loss, i.e. the 6th largest.
    """
    ordered, _, _, k = _tail(losses, alpha)
    return ordered[k - 1]


def historical_es(losses, alpha):
    """Historical expected shortfall: the mean loss over the worst (1 - alpha)
    of the equally weighted scenarios,

        ES = [ sum_{i > k} L_(i) + (k - alpha*n) * L_(k) ] / (n * (1 - alpha)),

    with k = ceil(alpha*n). The boundary scenario carries the fractional
    weight needed to make the tail mass exactly 1 - alpha.
    """
    ordered, n, a, k = _tail(losses, alpha)
    tail = sum(ordered[k:], Rational(0)) + (k - a * n) * ordered[k - 1]
    return tail / ((1 - a) * n)
