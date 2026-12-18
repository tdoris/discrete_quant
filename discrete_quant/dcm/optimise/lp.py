"""Exact linear programming.

``solve_lp`` runs the simplex method in rational arithmetic with Bland's
rule (so it terminates) on

    maximise c.x   subject to   A x <= b,  x >= 0.

Every outcome carries a certificate that ``dcm.certify.verify`` can check
without trusting the solver: an optimal dual solution, a Farkas vector for
infeasibility, or an improving ray for unboundedness.

``solve_general`` accepts equalities, >= rows and free variables and maps
them onto that standard form.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..core import BudgetExceeded, DimensionError, DomainError, Q, ResourceLimit, budget_or_default


@dataclass(frozen=True)
class LpOptimal:
    x: tuple
    value: Fraction
    dual: tuple


@dataclass(frozen=True)
class LpInfeasible:
    farkas: tuple


@dataclass(frozen=True)
class LpUnbounded:
    x: tuple
    ray: tuple


class _Dictionary:
    """Simplex dictionary: basic[i] = rhs[i] + sum coef[i][j] * nonbasic[j];
    objective = obj_const + sum obj[j] * nonbasic[j]."""

    def __init__(self, basic, nonbasic, rhs, coef, obj, obj_const):
        self.basic, self.nonbasic = basic, nonbasic
        self.rhs, self.coef = rhs, coef
        self.obj, self.obj_const = obj, obj_const

    def pivot(self, row, col, budget=None):
        a = self.coef[row][col]
        # solve row for the entering variable
        new_row = [-x / a for x in self.coef[row]]
        new_row[col] = 1 / a
        new_rhs = -self.rhs[row] / a
        for i in range(len(self.basic)):
            if i == row:
                continue
            f = self.coef[i][col]
            if f:
                self.rhs[i] += f * new_rhs
                self.coef[i] = [x + f * y for x, y in zip(self.coef[i], new_row)]
                self.coef[i][col] = f * new_row[col]
        f = self.obj[col]
        if f:
            self.obj_const += f * new_rhs
            self.obj = [x + f * y for x, y in zip(self.obj, new_row)]
            self.obj[col] = f * new_row[col]
        self.rhs[row], self.coef[row] = new_rhs, new_row
        self.basic[row], self.nonbasic[col] = self.nonbasic[col], self.basic[row]
        if budget is not None and budget.bits is not None:
            budget.check(self.obj_const)
            for v in self.obj:
                budget.check(v)
            for v in self.rhs:
                budget.check(v)
            for r in self.coef:
                for v in r:
                    budget.check(v)

    def run(self, budget):
        """Bland's rule. Returns None at optimum, or the entering column of
        an unbounded direction."""
        while True:
            budget.spend()
            cands = [j for j, c in enumerate(self.obj) if c > 0]
            if not cands:
                return None
            col = min(cands, key=lambda j: self.nonbasic[j])
            best, row = None, None
            for i in range(len(self.basic)):
                a = self.coef[i][col]
                if a < 0:
                    ratio = self.rhs[i] / -a
                    if best is None or ratio < best or (ratio == best and self.basic[i] < self.basic[row]):
                        best, row = ratio, i
            if row is None:
                return col
            self.pivot(row, col, budget)

    def value_of(self, var):
        return self.rhs[self.basic.index(var)] if var in self.basic else Fraction(0)


def solve_lp(c, a, b, budget=None):
    """Solve the standard-form problem exactly.

    Returns LpOptimal, LpInfeasible, LpUnbounded or ResourceLimit.
    """
    budget = budget_or_default(budget)
    c = [Q(x) for x in c]
    a = [[Q(x) for x in row] for row in a]
    b = [Q(x) for x in b]
    n, m = len(c), len(a)
    if len(b) != m or any(len(row) != n for row in a):
        raise DimensionError("LP dimensions do not match")
    if n == 0:
        raise DimensionError("LP needs at least one variable")
    if budget.bits is not None:
        try:
            for v in c + b + [x for row in a for x in row]:
                budget.check(v)
        except BudgetExceeded as exc:
            return ResourceLimit(str(exc))
    # variables: 0 = auxiliary, 1..n = x, n+1..n+m = slacks
    try:
        return _two_phase(c, a, b, n, m, budget)
    except BudgetExceeded as exc:
        return ResourceLimit(str(exc))


def _two_phase(c, a, b, n, m, budget):
    slack = lambda i: n + 1 + i  # noqa: E731
    if m == 0:
        if any(x > 0 for x in c):
            j = next(j for j, x in enumerate(c) if x > 0)
            return LpUnbounded(tuple([Fraction(0)] * n),
                               tuple(Fraction(int(k == j)) for k in range(n)))
        return LpOptimal(tuple([Fraction(0)] * n), Fraction(0), ())
    if min(b) < 0:
        # Phase one: maximise -x0 subject to A x - x0 <= b.
        d = _Dictionary([slack(i) for i in range(m)], [0] + list(range(1, n + 1)),
                        list(b), [[Fraction(1)] + [-x for x in row] for row in a],
                        [Fraction(-1)] + [Fraction(0)] * n, Fraction(0))
        worst = min(range(m), key=lambda i: (b[i], i))
        d.pivot(worst, 0, budget)
        d.run(budget)
        if d.obj_const < 0:
            # Dual of phase one: weights on the constraints, read off the slacks.
            y = [Fraction(0)] * m
            for j, var in enumerate(d.nonbasic):
                if var > n:
                    y[var - n - 1] = -d.obj[j]
            return LpInfeasible(tuple(y))
        if 0 in d.basic:
            row = d.basic.index(0)
            col = next((j for j, x in enumerate(d.coef[row]) if x != 0), None)
            if col is not None:
                d.pivot(row, col, budget)
        if 0 in d.basic:
            # x0 is basic at zero in a row with no other variable: drop the row.
            row = d.basic.index(0)
            for part in (d.basic, d.rhs, d.coef):
                del part[row]
        else:
            col = d.nonbasic.index(0)
            del d.nonbasic[col]
            for r in d.coef:
                del r[col]
        # Rebuild the real objective in terms of the current nonbasic variables.
        obj, const = [Fraction(0)] * len(d.nonbasic), Fraction(0)
        for var in range(1, n + 1):
            cj = c[var - 1]
            if not cj:
                continue
            if var in d.nonbasic:
                obj[d.nonbasic.index(var)] += cj
            else:
                i = d.basic.index(var)
                const += cj * d.rhs[i]
                obj = [x + cj * y for x, y in zip(obj, d.coef[i])]
        d.obj, d.obj_const = obj, const
        for v in obj + [const]:
            budget.check(v)
    else:
        d = _Dictionary([slack(i) for i in range(m)], list(range(1, n + 1)), list(b),
                        [[-x for x in row] for row in a], list(c), Fraction(0))
    col = d.run(budget)
    x = tuple(d.value_of(v) for v in range(1, n + 1))
    if col is not None:
        ray = [Fraction(0)] * n
        entering = d.nonbasic[col]
        if 1 <= entering <= n:
            ray[entering - 1] = Fraction(1)
        for i, var in enumerate(d.basic):
            if 1 <= var <= n:
                ray[var - 1] = d.coef[i][col]
        return LpUnbounded(x, tuple(ray))
    y = [Fraction(0)] * m
    for j, var in enumerate(d.nonbasic):
        if var > n:
            y[var - n - 1] = -d.obj[j]
    return LpOptimal(x, d.obj_const, tuple(y))


@dataclass(frozen=True)
class GeneralSolution:
    """Solution of a problem stated with mixed constraints, together with
    the standard-form problem and result that certify it."""

    status: str                 # "optimal", "infeasible" or "unbounded"
    x: tuple
    value: object
    standard: tuple             # (c, A, b) in standard form
    result: object              # LpOptimal / LpInfeasible / LpUnbounded


def solve_general(c, constraints, free=(), sense="max", budget=None):
    """constraints is a list of (coefficients, relation, rhs) with relation
    one of "<=", ">=", "==". Variables are non-negative unless listed in
    ``free``. ``sense`` is "max" or "min"."""
    if sense not in ("max", "min"):
        raise DomainError("sense must be 'max' or 'min'")
    c = [Q(x) for x in c]
    n = len(c)
    free = sorted(set(free))
    if any(not 0 <= j < n for j in free):
        raise DomainError("free variable index out of range")
    sign = 1 if sense == "max" else -1

    def widen(row):
        row = [Q(x) for x in row]
        if len(row) != n:
            raise DimensionError("constraint has the wrong number of coefficients")
        return row + [-row[j] for j in free]   # x_j = x_j+ - x_j-

    a, b = [], []
    for coeffs, rel, rhs in constraints:
        row, rhs = widen(coeffs), Q(rhs)
        if rel in ("<=", "=="):
            a.append(row)
            b.append(rhs)
        if rel in (">=", "=="):
            a.append([-x for x in row])
            b.append(-rhs)
        if rel not in ("<=", ">=", "=="):
            raise DomainError(f"unknown relation {rel!r}")
    cc = [sign * x for x in c] + [-sign * c[j] for j in free]
    res = solve_lp(cc, a, b, budget)
    if isinstance(res, ResourceLimit):
        return res
    std = (tuple(cc), tuple(tuple(r) for r in a), tuple(b))
    if isinstance(res, LpInfeasible):
        return GeneralSolution("infeasible", (), None, std, res)

    def narrow(v):
        out = list(v[:n])
        for k, j in enumerate(free):
            out[j] -= v[n + k]
        return tuple(out)

    if isinstance(res, LpUnbounded):
        return GeneralSolution("unbounded", narrow(res.x), None, std, res)
    return GeneralSolution("optimal", narrow(res.x), sign * res.value, std, res)
