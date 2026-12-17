"""Exact convex quadratic programmes with equality constraints.

    minimise  (1/2) x^t Q x - c^t x   subject to   E x = d

The optimality conditions are a linear system, solved exactly. The result
states whether the minimiser is unique, which needs Q to be positive
definite on the null space of E, and that is checked exactly.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..core import DimensionError, DomainError
from ..operators import linalg


@dataclass(frozen=True)
class QpSolution:
    x: tuple
    multipliers: tuple
    value: Fraction
    unique: bool


@dataclass(frozen=True)
class QpInfeasible:
    witness: tuple


@dataclass(frozen=True)
class QpUnbounded:
    """A feasible direction along which the objective decreases without bound."""

    direction: tuple


def objective(q, c, x):
    return linalg.quadratic_form(q, x) / 2 - linalg.dot(linalg.vector(c), linalg.vector(x))


def solve_qp(q, c, e=(), d=()):
    q = linalg.matrix(q)
    c = linalg.vector(c)
    n = len(c)
    if linalg.shape(q) != (n, n):
        raise DimensionError("Q must be square and match c")
    if any(q[i][j] != q[j][i] for i in range(n) for j in range(i)):
        raise DomainError("Q must be symmetric")
    e = linalg.matrix(e)
    d = linalg.vector(d)
    m = len(e)
    if len(d) != m or any(len(r) != n for r in e):
        raise DimensionError("constraint dimensions do not match")
    if m:
        feas = linalg.solve(e, d)
        if isinstance(feas, linalg.Inconsistent):
            return QpInfeasible(feas.witness)
        null = [] if isinstance(feas, linalg.Unique) else [list(v) for v in feas.basis]
        x0 = list(feas.solution if isinstance(feas, linalg.Unique) else feas.particular)
    else:
        null = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
        x0 = [Fraction(0)] * n
    # Reduced Hessian Z^t Q Z on the null space of E.
    unique = True
    if null:
        zq = [linalg.matvec(q, v) for v in null]
        reduced = [[linalg.dot(u, w) for w in null] for u in zq]
        psd = linalg.psd_check(reduced)
        if not psd.is_psd:
            direction = [sum((w * v[i] for w, v in zip(psd.witness, null)), Fraction(0))
                         for i in range(n)]
            return QpUnbounded(tuple(direction))
        unique = psd.is_pd
        if not unique:
            # Feasible directions v on which the quadratic term vanishes.
            # From a feasible point x0 the objective along v is linear with
            # slope (Q x0 - c).v; a non-zero slope means unbounded below.
            grad0 = [a - b for a, b in zip(linalg.matvec(q, x0), c)]
            for w in linalg.nullspace(reduced):
                v = [sum((a * z[i] for a, z in zip(w, null)), Fraction(0)) for i in range(n)]
                slope = linalg.dot(grad0, v)
                if slope != 0:
                    return QpUnbounded(tuple(-x if slope > 0 else x for x in v))
    kkt = [q[i] + [e[k][i] for k in range(m)] for i in range(n)]
    kkt += [e[k] + [Fraction(0)] * m for k in range(m)]
    res = linalg.solve(kkt, c + d)
    if isinstance(res, linalg.Inconsistent):
        raise DomainError("optimality system is inconsistent")  # excluded by the checks above
    sol = res.solution if isinstance(res, linalg.Unique) else res.particular
    x, lam = sol[:n], sol[n:]
    return QpSolution(tuple(x), tuple(lam), objective(q, c, x), unique)


def kkt_residual(q, c, x):
    """Gradient Q x - c of the unconstrained objective at x."""
    return [a - b for a, b in zip(linalg.matvec(linalg.matrix(q), linalg.vector(x)), linalg.vector(c))]
