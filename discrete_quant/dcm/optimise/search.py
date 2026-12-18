"""Discrete optimisation and search with explicit optimality claims.

A search that finishes returns ``Proven``: the candidate is optimal and the
bound equals its value. A search stopped by its budget returns ``Bounded``:
the best candidate found and certified lower and upper bounds on the
optimum, never a bare "best so far" presented as the answer.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor

from ..core import Budget, BudgetExceeded, DimensionError, DomainError, Q, ResourceLimit, budget_or_default, require_int
from .lp import LpInfeasible, LpOptimal, LpUnbounded, solve_lp


@dataclass(frozen=True)
class Proven:
    x: tuple
    value: object


@dataclass(frozen=True)
class Bounded:
    """Search stopped early. ``x`` may be None when no candidate was found.
    The optimum lies in [lower, upper]."""

    x: object
    lower: object
    upper: object


@dataclass(frozen=True)
class Infeasible:
    pass


@dataclass(frozen=True)
class RelaxationUnbounded:
    """The LP relaxation is unbounded, so branch and bound has no finite
    bound to work with. Bound the variables and solve again."""


def integer_program(c, a, b, budget=None):
    """maximise c.x subject to A x <= b, x >= 0 and integer, by branch and
    bound on exact LP relaxations.

    The search is depth-first with best-bound pruning. With a step budget it
    may return ``Bounded``.
    """
    budget = budget_or_default(budget)
    c = [Q(x) for x in c]
    n = len(c)
    base_a = [[Q(x) for x in row] for row in a]
    base_b = [Q(x) for x in b]
    best_x, best_val = None, None
    stack = [((), None)]   # (extra constraints, parent bound)
    open_bounds = []
    try:
        while stack:
            budget.spend()   # before the pop, so an interrupted node keeps its bound
            extra, parent = stack.pop()
            if best_val is not None and parent is not None and parent <= best_val:
                continue
            rows = base_a + [list(r) for r, _ in extra]
            rhs = base_b + [v for _, v in extra]
            res = solve_lp(c, rows, rhs, Budget(bits=budget.bits))
            if isinstance(res, ResourceLimit):
                return res      # a relaxation needed numbers beyond the bit limit
            if isinstance(res, LpInfeasible):
                continue
            if isinstance(res, LpUnbounded):
                return RelaxationUnbounded()
            assert isinstance(res, LpOptimal)
            if best_val is not None and res.value <= best_val:
                continue
            frac = next((j for j, v in enumerate(res.x) if v.denominator != 1), None)
            if frac is None:
                best_x, best_val = res.x, res.value
                continue
            v = res.x[frac]
            unit = [Fraction(int(j == frac)) for j in range(n)]
            down = extra + ((tuple(unit), Fraction(floor(v))),)
            up = extra + ((tuple(-u for u in unit), Fraction(-ceil(v))),)
            stack.append((down, res.value))
            stack.append((up, res.value))
    except BudgetExceeded:
        if any(p is None for _, p in stack):
            return ResourceLimit("budget exhausted before any bound was established")
        open_bounds = [p for _, p in stack]
        upper = max(open_bounds + ([best_val] if best_val is not None else []))
        return Bounded(best_x, best_val, upper)
    if best_x is None:
        return Infeasible()
    return Proven(tuple(int(v) for v in best_x), best_val)


def knapsack(values, weights, capacity):
    """0/1 knapsack by dynamic programming over integer weights.
    Returns Proven(chosen indices, value). An item is taken only when taking
    it is strictly better than leaving it, given the items after it."""
    require_int(capacity, "capacity")
    if len(values) != len(weights):
        raise DimensionError("values and weights differ in length")
    if capacity < 0 or any(not isinstance(w, int) or w < 0 for w in weights):
        raise DomainError("weights and capacity must be non-negative ints")
    values = [Q(v) for v in values]
    n = len(values)
    best = [[Fraction(0)] * (capacity + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for cap in range(capacity + 1):
            skip = best[i + 1][cap]
            take = values[i] + best[i + 1][cap - weights[i]] if weights[i] <= cap else None
            best[i][cap] = take if take is not None and take > skip else skip
    chosen, cap = [], capacity
    for i in range(n):
        # an item is taken only when taking it is strictly better than skipping
        if best[i][cap] > best[i + 1][cap]:
            chosen.append(i)
            cap -= weights[i]
    return Proven(tuple(chosen), best[0][capacity])


def branch_and_bound(root, branch, bound, value, budget=None):
    """Generic maximising branch and bound.

    root      the initial node
    branch    node -> list of child nodes (empty for a leaf)
    bound     node -> an upper bound on the value of any leaf below it
    value     node -> the value of a complete candidate, or None if the
              node is not a complete candidate
    """
    budget = budget_or_default(budget)
    best, best_val = None, None
    active = None          # bound of the node being expanded, until it is fully processed
    stack = []
    try:
        stack.append((bound(root), root))
        while stack:
            budget.spend()
            ub, node = stack.pop()
            if best_val is not None and ub <= best_val:
                continue
            active = ub
            v = value(node)
            if v is not None and (best_val is None or v > best_val):
                best, best_val = node, v
            children = [(bound(ch), ch) for ch in branch(node)]
            children.sort(key=lambda t: t[0])
            stack.extend(children)   # the most promising child is popped first
            active = None
    except BudgetExceeded:
        # The callbacks may share the budget: a node interrupted mid-way
        # still counts toward the upper bound.
        open_bounds = [ub for ub, _ in stack]
        if active is not None:
            open_bounds.append(active)
        upper = max(open_bounds + ([best_val] if best_val is not None else []), default=None)
        if upper is None:
            return ResourceLimit("budget exhausted before any bound was established")
        return Bounded(best, best_val, upper)
    if best is None:
        return Infeasible()
    return Proven(best, best_val)


class ConstraintProblem:
    """A finite constraint satisfaction problem with binary constraints.

    Constraints are predicates on pairs of variables. ``solve`` enforces
    arc consistency (AC-3) and then backtracks with propagation, choosing
    the variable with the smallest domain (ties by insertion order) and
    values in their given order, so the first solution is deterministic.
    """

    def __init__(self):
        self.domains = {}
        self.constraints = {}   # (x, y) -> list of predicates on (vx, vy)

    def variable(self, name, domain):
        if name in self.domains:
            raise DomainError(f"duplicate variable {name!r}")
        self.domains[name] = list(domain)

    def constrain(self, x, y, predicate):
        for v in (x, y):
            if v not in self.domains:
                raise DomainError(f"unknown variable {v!r}")
        if x == y:
            raise DomainError("a binary constraint needs two different variables")
        self.constraints.setdefault((x, y), []).append(predicate)
        self.constraints.setdefault((y, x), []).append(lambda b, a, p=predicate: p(a, b))

    def all_different(self, names):
        names = list(names)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                self.constrain(x, y, lambda a, b: a != b)

    def _revise(self, domains, x, y):
        preds = self.constraints[(x, y)]
        keep = [a for a in domains[x] if any(all(p(a, b) for p in preds) for b in domains[y])]
        changed = len(keep) != len(domains[x])
        domains[x] = keep
        return changed

    def propagate(self, domains=None):
        """AC-3. Returns pruned domains, or None when a domain empties."""
        domains = {k: list(v) for k, v in (domains or self.domains).items()}
        if any(not d for d in domains.values()):
            return None
        queue = list(self.constraints)
        while queue:
            x, y = queue.pop()
            if self._revise(domains, x, y):
                if not domains[x]:
                    return None
                queue.extend((z, w) for (z, w) in self.constraints if w == x and z != y)
        return domains

    def solutions(self, budget=None):
        """Generate every solution as a dict."""
        budget = budget_or_default(budget)
        start = self.propagate()
        if start is None:
            return

        def rec(domains):
            budget.spend()
            open_vars = [v for v in domains if len(domains[v]) > 1]
            if not open_vars:
                yield {v: d[0] for v, d in domains.items()}
                return
            var = min(open_vars, key=lambda v: len(domains[v]))
            for val in domains[var]:
                trial = dict(domains)
                trial[var] = [val]
                pruned = self.propagate(trial)
                if pruned is not None:
                    yield from rec(pruned)

        yield from rec(start)

    def solve(self, budget=None):
        """The first solution, None when there is none, or ResourceLimit."""
        try:
            return next(self.solutions(budget), None)
        except BudgetExceeded as exc:
            return ResourceLimit(str(exc))

    def count(self, budget=None):
        try:
            return sum(1 for _ in self.solutions(budget))
        except BudgetExceeded as exc:
            return ResourceLimit(str(exc))
