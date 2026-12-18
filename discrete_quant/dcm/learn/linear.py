"""Least squares, ridge regression and certified hybrid solving.

Strict profile: the normal equations are solved exactly in rationals.

The functions here take the compiled statistics G = X^t X and h = X^t y.
``quadratic.QuadraticProblem`` is the shared interface over them: it holds
the statistics with the meaning of the coefficients and fits every
squared-error model family from them.

Certified hybrid profile: any candidate coefficient vector (for instance
from a floating-point solver) is accepted as a *proposal*, converted to the
exact rationals its floats denote, and given a proven error bound from its
exact residual.

Theorem (``certify_ridge``). Let A be a symmetric rational matrix and mu > 0
a rational with A - mu I positive semidefinite. Then A is invertible, the
system A beta = h has exactly one solution beta*, and for every candidate b
with residual r = A b - h,

    | b - beta* |^2  <=  r.r / mu^2,

because b - beta* = A^-1 r and every eigenvalue of A^-1 lies in (0, 1/mu].

Both hypotheses are established here, exactly, for the actual penalised
matrix A = G + lam P on every call; neither is taken from the caller. When
G is a Gram matrix X^t X and every coordinate is penalised by lam > 0, the
hypotheses hold with mu = lam, which is the default. They do not follow
from lam > 0 alone: G must be symmetric positive semidefinite, and an
unpenalised coordinate has no lam on its diagonal, so lam bounds nothing
there and the caller must propose a mu, which is then checked like any other.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..core import DimensionError, DomainError, Q, StrictTypeError, from_float_exact
from ..operators import linalg


def design(xs, intercept=True):
    rows = [[Q(v) for v in row] for row in xs]
    if not rows:
        raise DimensionError("no observations")
    if any(len(r) != len(rows[0]) for r in rows):
        raise DimensionError("ragged design matrix")
    return [[Fraction(1)] + r for r in rows] if intercept else rows


def normal_equations(xs, ys, intercept=True):
    """(G, h, yy) = (X^t X, X^t y, y^t y)."""
    x = design(xs, intercept)
    y = [Q(v) for v in ys]
    if len(x) != len(y):
        raise DimensionError("design and response differ in length")
    xt = linalg.transpose(x)
    return linalg.matmul(xt, x), linalg.matvec(xt, y), linalg.dot(y, y)


def rss(g, h, yy, beta):
    """Residual sum of squares from the sufficient statistics."""
    beta = linalg.vector(beta)
    return yy - 2 * linalg.dot(h, beta) + linalg.quadratic_form(g, beta)


def ols(xs, ys, intercept=True):
    """Exact least squares. Returns the ``linalg.solve`` result: ``Unique``
    for a full-rank design, ``AffineFamily`` when regressors are collinear.

    The observations are compiled into a ``quadratic.QuadraticProblem`` and
    the fit is made from that; use the problem directly to fit several
    models to the same data."""
    from .quadratic import QuadraticProblem      # quadratic builds on this module
    return QuadraticProblem.from_observations(xs, ys, intercept).ols().result


def _flags(penalise):
    """Materialise penalty flags once, so that an iterator cannot be read
    as "all penalised" on a second pass."""
    if penalise is None:
        return None
    flags = list(penalise)
    if any(not isinstance(v, bool) for v in flags):
        raise StrictTypeError("penalty flags must be booleans")
    return flags


def _penalty(n, penalise):
    if penalise is None:
        return [Fraction(1)] * n
    p = [Fraction(int(v)) for v in penalise]
    if len(p) != n:
        raise DimensionError("one penalty flag per coefficient is required")
    return p


def ridge_system(g, h, lam, penalise=None):
    """The matrix G + lam P and right-hand side of the ridge equations."""
    g, h, lam = linalg.matrix(g), linalg.vector(h), Q(lam)
    if lam < 0:
        raise DomainError("the ridge penalty must be non-negative")
    if len(g) != len(h) or any(len(r) != len(g) for r in g):
        raise DimensionError("G must be square and match h")
    p = _penalty(len(g), _flags(penalise))
    return [[g[i][j] + (lam * p[i] if i == j else 0) for j in range(len(g))]
            for i in range(len(g))], h


def ridge(g, h, lam, penalise=None):
    """Exact ridge coefficients from the sufficient statistics.

    With lam = a / b this is the integer-friendly system (b G + a P) beta = b h.
    """
    a, rhs = ridge_system(g, h, lam, penalise)
    return linalg.solve(a, rhs)


@dataclass(frozen=True)
class CertifiedCandidate:
    """A proposed solution with a proven bound on its squared distance
    from the exact one. ``eigenvalue_bound`` is the mu the bound rests on:
    G + lam P - mu I was verified symmetric positive semidefinite."""

    beta: tuple
    residual: tuple
    error_bound_squared: Fraction
    exact: bool            # True when the residual is zero
    eigenvalue_bound: Fraction


def exact_candidate(values):
    """Turn a proposal into exact rationals: floats become the binary
    rationals they denote; ints, Fractions and decimal strings pass through."""
    return [from_float_exact(v) if isinstance(v, float) else Q(v) for v in values]


def certify_ridge(g, h, lam, candidate, penalise=None, mu=None):
    """Bound the error of a candidate ridge solution (theorem in the module
    documentation).

    mu is a proposed positive lower bound on the eigenvalues of G + lam P.
    It defaults to lam when every coordinate is penalised and must be given
    otherwise. Whatever its source, it is used only after G + lam P - mu I
    has been verified symmetric positive semidefinite here. If that fails
    (G is not symmetric, G is not positive semidefinite, mu is too large or
    not positive) a ``DomainError`` is raised and no bound is returned.
    """
    penalise = _flags(penalise)
    a, rhs = ridge_system(g, h, lam, penalise)
    n = len(a)
    beta = exact_candidate(candidate)
    if len(beta) != n:
        raise DimensionError("candidate has the wrong length")
    if mu is None:
        if penalise is not None and not all(penalise):
            raise DomainError("with unpenalised coordinates a lower eigenvalue bound mu is required")
        mu = Q(lam)
    else:
        mu = Q(mu)
    if mu <= 0:
        raise DomainError("the eigenvalue bound must be positive")
    if any(a[i][j] != a[j][i] for i in range(n) for j in range(i)):
        raise DomainError("no error bound: the matrix G is not symmetric")
    shifted = [[a[i][j] - (mu if i == j else 0) for j in range(n)] for i in range(n)]
    if not linalg.psd_decide(shifted).is_psd:
        raise DomainError(
            "no error bound: G + lam P - mu I is not positive semidefinite, so mu is not a "
            "lower bound on the eigenvalues of the penalised system")
    return residual_bound(a, rhs, beta, mu)


def residual_bound(a, rhs, beta, mu):
    """The certificate for ``beta`` given that A - mu I is positive
    semidefinite with mu > 0. That hypothesis is the caller's to have
    established: ``certify_ridge`` decides it, and a compiled problem with
    PSD evidence has it for mu = lam when every coordinate is penalised."""
    r = [x - y for x, y in zip(linalg.matvec(a, beta), rhs)]
    rr = linalg.dot(r, r)
    return CertifiedCandidate(tuple(beta), tuple(r), rr / (mu * mu), rr == 0, mu)


def float_solve(a, b):
    """A plain floating-point Gaussian elimination with partial pivoting.

    This is deliberately outside the exact core. It exists to produce
    candidates for ``certify_ridge`` and similar checks; nothing may rely on
    its output without one.
    """
    n = len(a)
    m = [[float(x) for x in row] + [float(b[i])] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(m[i][c]))
        if m[piv][c] == 0.0:
            raise DomainError("float_solve: singular to working precision")
        m[c], m[piv] = m[piv], m[c]
        for i in range(c + 1, n):
            f = m[i][c] / m[c][c]
            for j in range(c, n + 1):
                m[i][j] -= f * m[c][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def predict(beta, xs, intercept=True):
    beta = linalg.vector(beta)
    return [linalg.dot(row, beta) for row in design(xs, intercept)]
