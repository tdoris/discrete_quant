"""Finite-state Markov kernels in integer form.

A ``Kernel`` is an integer matrix M whose rows all sum to the same positive
denominator D; the transition probability is M[i][j] / D. The distribution
after t steps from weights v is v M^t over D^t, so a whole evolution runs in
integer arithmetic with a single known denominator.
"""

from fractions import Fraction
from math import lcm

from ..core import DimensionError, DomainError, Q, require_int
from ..operators import linalg
from ..scalar import semiring as sr_mod
from ..structure.weighted import Distribution


class Kernel:
    __slots__ = ("states", "matrix", "denominator")

    def __init__(self, matrix, states=None):
        """``matrix``: rows of non-negative rationals summing to one, or of
        non-negative integers with a common positive row sum."""
        rows = [[Q(x) for x in row] for row in matrix]
        n = len(rows)
        if n == 0 or any(len(r) != n for r in rows):
            raise DimensionError("a kernel needs a square matrix")
        if any(x < 0 for r in rows for x in r):
            raise DomainError("transition weights must be non-negative")
        sums = [sum(r) for r in rows]
        if any(s == 0 for s in sums):
            raise DomainError("a row has no outgoing weight")
        probs = [[x / s for x in r] for r, s in zip(rows, sums)]
        if len(set(sums)) != 1 and any(s != 1 for s in sums):
            raise DomainError("rows must share a common sum (or each sum to one)")
        d = lcm(*[x.denominator for r in probs for x in r])
        self.matrix = [[int(x * d) for x in r] for r in probs]
        self.denominator = d
        self.states = list(states) if states is not None else list(range(n))
        if len(self.states) != n or len(set(self.states)) != n:
            raise DimensionError("one distinct label per state is required")

    @property
    def n(self):
        return len(self.matrix)

    def p(self, i, j):
        """Transition probability between two state labels."""
        return Fraction(self.matrix[self.states.index(i)][self.states.index(j)], self.denominator)

    def _weights(self, start):
        if isinstance(start, Distribution):
            outside = [o for o in start.support if o not in self.states]
            if outside:
                raise DomainError(f"the start has mass on {outside!r}, which are not states")
            return [start.weight(s) for s in self.states]
        if start in self.states:
            return [int(s == start) for s in self.states]
        raise DomainError("start must be a state or a Distribution over the states")

    def evolve(self, start, steps):
        """Integer weights and denominator after ``steps`` steps:
        probabilities are weights / denominator."""
        require_int(steps, "steps")
        if steps < 0:
            raise DomainError("steps must be non-negative")
        v = self._weights(start)
        base = sum(v)
        power = linalg.matpow(self.matrix, steps, sr_mod.INTEGER)
        out = [sum(v[i] * power[i][j] for i in range(self.n)) for j in range(self.n)]
        return out, base * self.denominator ** steps

    def after(self, start, steps):
        weights, _ = self.evolve(start, steps)
        return Distribution(dict(zip(self.states, weights)))

    def stationary(self):
        """The stationary distribution when it is unique; otherwise the
        basis of stationary vectors is reported in a DomainError."""
        n = self.n
        d = self.denominator
        # pi (M - D I) = 0  and  sum(pi) = 1
        rows = [[self.matrix[i][j] - (d if i == j else 0) for i in range(n)] for j in range(n)]
        rows.append([1] * n)
        res = linalg.solve(rows, [0] * n + [1])
        if isinstance(res, linalg.Unique):
            return Distribution(dict(zip(self.states, res.solution)))
        raise DomainError(f"the stationary distribution is not unique "
                          f"({len(res.basis) + 1} independent stationary vectors)")

    def is_irreducible(self):
        adj = [[x > 0 for x in row] for row in self.matrix]
        reach = linalg.closure(adj, sr_mod.BOOLEAN)
        return all(all(row) for row in reach)

    def absorbing_states(self):
        return [s for i, s in enumerate(self.states) if self.matrix[i][i] == self.denominator]

    def absorption(self, target):
        """Probability, from each state, of ever reaching ``target`` (a set
        of states), as exact rationals."""
        target = set(target)
        idx = [i for i, s in enumerate(self.states) if s not in target]
        adj = [[x > 0 for x in row] for row in self.matrix]
        reach = linalg.closure(adj, sr_mod.BOOLEAN)
        t_idx = [i for i, s in enumerate(self.states) if s in target]
        can = [i for i in idx if any(reach[i][t] for t in t_idx)]
        out = {s: Fraction(int(s in target)) for s in self.states}
        if not can:
            return out
        d = self.denominator
        a = [[(d if i == j else 0) - self.matrix[i][j] for j in can] for i in can]
        b = [sum(self.matrix[i][t] for t in t_idx) for i in can]
        res = linalg.solve(a, b)
        if not isinstance(res, linalg.Unique):
            raise DomainError("absorption system is singular")  # excluded by the reachability cut
        for i, v in zip(can, res.solution):
            out[self.states[i]] = v
        return out
