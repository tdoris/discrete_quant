"""Exact lasso and elastic net.

The problem, in terms of the sufficient statistics G = X^t X and h = X^t y,

    minimise  (1/2) b^t G b - h^t b + lam * sum_P |b_j| + (lam2/2) sum_P b_j^2

where P is the set of penalised coefficients: all of them except those
listed in ``free``. A free coefficient (an intercept, usually) carries
neither penalty. The problem has piecewise-linear optimality conditions. With a rational penalty the
solution is rational: on its support S with signs s it solves
G_SS b_S = h_S - lam s. ``lasso`` finds the support with an exact active-set
method, and the result is returned only after ``kkt_check`` has verified
the optimality conditions exactly, so the answer does not depend on trusting
the search. ``lasso_enumerate`` tries every sign pattern and is the
reference for small problems.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from ..core import (BudgetExceeded, DimensionError, DomainError, Q, ResourceLimit, budget_or_default,
                    is_int)
from ..operators import linalg


def _sign(x):
    return (x > 0) - (x < 0)


def _free(free, n):
    """The unpenalised indices as a set, validated."""
    free = set(free)
    if any(not is_int(j) or not 0 <= j < n for j in free):
        raise DimensionError(f"unpenalised coefficients are indices in 0..{n - 1}")
    return free


def _prepare(g, h, lam, lam2, free=()):
    """G with lam2 added to the diagonal of every penalised coefficient,
    h, lam and the set of free indices. After this the L2 penalty is part
    of the matrix and only the L1 penalty remains to be handled."""
    g, h = linalg.matrix(g), linalg.vector(h)
    n = len(h)
    if linalg.shape(g) != (n, n):
        raise DimensionError("G must be square and match h")
    lam, lam2 = Q(lam), Q(lam2)
    if lam < 0 or lam2 < 0:
        raise DomainError("penalties must be non-negative")
    free = _free(free, n)
    if lam2:
        g = [[g[i][j] + (lam2 if i == j and i not in free else 0) for j in range(n)]
             for i in range(n)]
    return g, h, lam, free


def objective(g, h, lam, beta, lam2=0, free=()):
    """Value of the penalised objective; coefficients listed in ``free``
    carry neither the L1 nor the L2 penalty."""
    g, h, lam, free = _prepare(g, h, lam, lam2, free)
    beta = linalg.vector(beta)
    return (linalg.quadratic_form(g, beta) / 2 - linalg.dot(h, beta)
            + lam * sum((abs(b) for j, b in enumerate(beta) if j not in free), Fraction(0)))


def kkt_check(g, h, lam, beta, lam2=0, free=()):
    """Exact optimality test. Returns the list of violated conditions as
    (index, description); empty means beta is a minimiser, provided G is
    positive semidefinite (the conditions are then sufficient as well as
    necessary). ``free`` coefficients carry neither penalty."""
    g, h, lam, free = _prepare(g, h, lam, lam2, free)
    beta = linalg.vector(beta)
    grad = [a - b for a, b in zip(linalg.matvec(g, beta), h)]
    bad = []
    for j, (b, gj) in enumerate(zip(beta, grad)):
        if j in free:
            if gj != 0:
                bad.append((j, "gradient of an unpenalised coefficient is not zero"))
        elif b != 0:
            if gj + lam * _sign(b) != 0:
                bad.append((j, "stationarity fails on the support"))
        elif abs(gj) > lam:
            bad.append((j, "an excluded coefficient has |gradient| > lam"))
    return bad


def solve_support(g, h, lam, signs):
    """Solve the stationarity equations for a given sign pattern
    {index: +1 or -1 (penalised) or 0 (unpenalised)}. Returns a full-length
    vector, or None when the restricted system is inconsistent. When it has
    many solutions (collinear columns) one of them is returned; the caller's
    sign and optimality checks decide whether it is acceptable."""
    idx = sorted(signs)
    n = len(h)
    if not idx:
        return [Fraction(0)] * n
    sub = [[g[i][j] for j in idx] for i in idx]
    rhs = [h[i] - lam * signs[i] for i in idx]
    res = linalg.solve(sub, rhs)
    if isinstance(res, linalg.Inconsistent):
        return None
    values = res.solution if isinstance(res, linalg.Unique) else res.particular
    beta = [Fraction(0)] * n
    for i, v in zip(idx, values):
        beta[i] = v
    return beta


@dataclass(frozen=True)
class LassoSolution:
    beta: tuple
    support: tuple
    objective: Fraction
    method: str


def lasso(g, h, lam, lam2=0, free=(), budget=None):
    """Exact lasso / elastic net solution, verified by ``kkt_check``.

    Returns LassoSolution, or ResourceLimit when the active-set search does
    not finish within the budget and the problem is too large to enumerate.
    """
    budget = budget_or_default(budget)
    g0, h0, lam0 = [list(row) for row in g], list(h), lam   # read the inputs once
    g, h, lam, free = _prepare(g0, h0, lam, lam2, free)
    n = len(h)
    try:
        beta = _active_set(g, h, lam, n, free, budget)
        if beta is None or kkt_check(g, h, lam, beta, 0, free):
            # The search stalled (a degenerate problem). Enumeration is the
            # fallback, under the same budget.
            if n - len(free) > 12:
                return ResourceLimit("active-set search did not reach a verified optimum")
            out = lasso_enumerate(g0, h0, lam0, lam2, free, budget)
        else:
            out = LassoSolution(tuple(beta), tuple(j for j in range(n) if beta[j] != 0),
                                objective(g, h, lam, beta, 0, free), "active-set")
        for v in out.beta + (out.objective,):
            budget.check(v)
    except BudgetExceeded as exc:
        return ResourceLimit(str(exc))
    return out


def _active_set(g, h, lam, n, free, budget):
    signs = {j: 0 for j in free}
    beta = solve_support(g, h, lam, signs)
    if beta is None:
        return None
    for _ in range(50 * (n + 1)):
        budget.spend()
        grad = [a - b for a, b in zip(linalg.matvec(g, beta), h)]
        worst, excess = None, Fraction(0)
        for j in range(n):
            if j not in signs and abs(grad[j]) - lam > excess:
                worst, excess = j, abs(grad[j]) - lam
        if worst is None:
            return beta
        signs[worst] = -_sign(grad[worst])
        while True:
            budget.spend()
            target = solve_support(g, h, lam, signs)
            if target is None:
                return None
            # largest step toward the target that keeps every sign
            step, blocker = Fraction(1), None
            for j, s in signs.items():
                if s == 0:
                    continue
                if _sign(target[j]) != s:
                    denom = beta[j] - target[j]
                    alpha = beta[j] / denom if denom != 0 else Fraction(0)
                    if alpha < step or blocker is None and alpha <= step:
                        step, blocker = alpha, j
            beta = [b + step * (t - b) for b, t in zip(beta, target)]
            if blocker is None:
                break
            beta[blocker] = Fraction(0)
            del signs[blocker]
    return None


def lasso_enumerate(g, h, lam, lam2=0, free=(), budget=None):
    """Reference solver: try every support and sign pattern, keep the one
    that satisfies the optimality conditions. Exponential in the number of
    penalised coefficients. Raises BudgetExceeded when a budget runs out."""
    budget = budget_or_default(budget)
    g, h, lam, free = _prepare(g, h, lam, lam2, free)
    n = len(h)
    pen = [j for j in range(n) if j not in free]
    if len(pen) > 16:
        raise DomainError("too many coefficients to enumerate")
    for pattern in product((0, 1, -1), repeat=len(pen)):
        budget.spend()
        signs = {j: 0 for j in free}
        signs.update({j: s for j, s in zip(pen, pattern) if s})
        beta = solve_support(g, h, lam, signs)
        if beta is None:
            continue
        if any(_sign(beta[j]) != s for j, s in signs.items() if s):
            continue
        if not kkt_check(g, h, lam, beta, 0, free):
            return LassoSolution(tuple(beta), tuple(j for j in range(n) if beta[j] != 0),
                                 objective(g, h, lam, beta, 0, free), "enumeration")
    raise DomainError("no sign pattern satisfies the optimality conditions: the inputs are "
                      "not the sufficient statistics of a least-squares problem")


def lambda_max(h, free=()):
    """Smallest penalty at which every penalised coefficient is zero, when
    there are no unpenalised coefficients: max |h_j|."""
    if free:
        raise DomainError("lambda_max with unpenalised coefficients depends on their fit")
    return max((abs(Q(x)) for x in h), default=Fraction(0))
