"""Finite deterministic dynamical systems.

A system is a state space and an update rule. On a finite space every orbit
is eventually periodic, so fixed points, cycles, transients, basins and
reachability are questions with exact finite answers.
"""

from dataclasses import dataclass

from ..core import BudgetExceeded, DomainError, ResourceLimit, budget_or_default, require_int


@dataclass(frozen=True)
class Orbit:
    """An eventually periodic orbit: ``transient`` states, then ``cycle``
    repeated for ever."""

    transient: tuple
    cycle: tuple

    @property
    def period(self):
        return len(self.cycle)

    def at(self, t):
        """State after t steps."""
        require_int(t, "t")
        if t < 0:
            raise DomainError("time must be non-negative")
        if t < len(self.transient):
            return self.transient[t]
        return self.cycle[(t - len(self.transient)) % len(self.cycle)]


def orbit(step, start, budget=None):
    """The orbit of ``start`` under ``step`` (states must be hashable).
    Returns ResourceLimit if no repeat is found within the step budget;
    that says nothing about whether the orbit is periodic."""
    budget = budget_or_default(budget)
    seen, path, x = {}, [], start
    try:
        while x not in seen:
            budget.spend()
            seen[x] = len(path)
            path.append(x)
            x = step(x)
    except BudgetExceeded as exc:
        return ResourceLimit(str(exc))
    k = seen[x]
    return Orbit(tuple(path[:k]), tuple(path[k:]))


def cycle_brent(step, start, budget=None):
    """(transient length, period) by Brent's algorithm, in constant memory."""
    budget = budget_or_default(budget)
    def advance(x):     # every transition is charged
        budget.spend()
        return step(x)

    try:
        power = lam = 1
        tortoise, hare = start, advance(start)
        while tortoise != hare:
            if power == lam:
                tortoise, power, lam = hare, power * 2, 0
            hare = advance(hare)
            lam += 1
        tortoise = hare = start
        for _ in range(lam):
            hare = advance(hare)
        mu = 0
        while tortoise != hare:
            tortoise, hare = advance(tortoise), advance(hare)
            mu += 1
    except BudgetExceeded as exc:
        return ResourceLimit(str(exc))
    return mu, lam


class FiniteSystem:
    """A map on an explicitly listed finite state space."""

    def __init__(self, states, step):
        self.states = list(states)
        if len(set(self.states)) != len(self.states):
            raise DomainError("duplicate state")
        self._set = set(self.states)
        self.step = step
        self.image = {}
        for s in self.states:
            t = step(s)
            if t not in self._set:
                raise DomainError(f"the map sends {s!r} outside the state space")
            self.image[s] = t

    def fixed_points(self):
        return [s for s in self.states if self.image[s] == s]

    def orbit(self, start):
        if start not in self._set:
            raise DomainError("unknown state")
        return orbit(self.image.__getitem__, start)

    def cycles(self):
        """Every periodic cycle, each starting from its first state in the
        listed order."""
        found, seen = [], set()
        for s in self.states:
            if s in seen:
                continue
            o = self.orbit(s)
            if o.cycle[0] not in seen:
                rank = {x: i for i, x in enumerate(self.states)}
                k = min(range(len(o.cycle)), key=lambda i: rank[o.cycle[i]])
                found.append(o.cycle[k:] + o.cycle[:k])
            seen.update(o.transient)
            seen.update(o.cycle)
        return found

    def basins(self):
        """{cycle: [states that end on it]}."""
        cyc = self.cycles()
        member = {x: c for c in cyc for x in c}
        out = {c: [] for c in cyc}
        for s in self.states:
            o = self.orbit(s)
            out[member[o.cycle[0]]].append(s)
        return out

    def reachable(self, start):
        o = self.orbit(start)
        return set(o.transient) | set(o.cycle)

    def is_bijection(self):
        return len(set(self.image.values())) == len(self.states)

    def conserves(self, quantity):
        """True when ``quantity`` is unchanged by every step."""
        return all(quantity(s) == quantity(self.image[s]) for s in self.states)

    def is_monotone(self, potential):
        """True when ``potential`` never increases along a step (a Lyapunov
        function): then every cycle lies on a level set of the potential."""
        return all(potential(self.image[s]) <= potential(s) for s in self.states)

    def garden_of_eden(self):
        """States with no predecessor."""
        hit = set(self.image.values())
        return [s for s in self.states if s not in hit]


def elementary_automaton(rule, width):
    """The step function of an elementary cellular automaton on a ring,
    with states as tuples of 0/1."""
    require_int(rule, "rule")
    require_int(width, "width")
    if not 0 <= rule < 256 or width < 3:
        raise DomainError("rule must be in 0..255 and width at least 3")

    def step(state):
        if len(state) != width:
            raise DomainError("state has the wrong width")
        return tuple((rule >> (state[i - 1] * 4 + state[i] * 2 + state[(i + 1) % width])) & 1
                     for i in range(width))

    return step
