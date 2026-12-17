"""Finite-horizon decision problems with rational rewards.

A ``DecisionProcess`` has states, actions, a transition kernel with integer
or rational weights and rational rewards. Backward induction gives the
exact optimal value and a policy. Ties between actions are never broken by
rounding: the policy takes the first maximising action in the listed order,
and the full set of maximisers is reported alongside.
"""

from fractions import Fraction

from ..core import DomainError, Q, require_int


class DecisionProcess:
    def __init__(self, states, actions):
        self.states = list(states)
        self.actions = list(actions)
        if len(set(self.states)) != len(self.states) or len(set(self.actions)) != len(self.actions):
            raise DomainError("duplicate state or action")
        self._moves = {}

    def add(self, state, action, outcomes):
        """``outcomes``: list of (next_state, weight, reward). Weights are
        normalised exactly; rewards are rationals."""
        if state not in self.states or action not in self.actions:
            raise DomainError("unknown state or action")
        rows = [(nxt, Q(w), Q(r)) for nxt, w, r in outcomes]
        if not rows or any(w < 0 for _, w, _ in rows) or any(n not in self.states for n, _, _ in rows):
            raise DomainError("bad outcome list")
        total = sum(w for _, w, _ in rows)
        if total == 0:
            raise DomainError("outcome weights sum to zero")
        self._moves[(state, action)] = [(n, w / total, r) for n, w, r in rows]
        return self

    def available(self, state):
        return [a for a in self.actions if (state, a) in self._moves]

    def q_value(self, state, action, future, discount=Fraction(1)):
        return sum((p * (r + discount * future[n]) for n, p, r in self._moves[(state, action)]),
                   Fraction(0))

    def solve(self, horizon, terminal=None, discount=1):
        """Backward induction over ``horizon`` steps.

        Returns (values, policy, ties): ``values[t][s]`` is the optimal
        expected total reward from state s with ``horizon - t`` steps left;
        ``policy[t][s]`` the chosen action (None if no action is available,
        in which case the state keeps its terminal value); ``ties[t][s]``
        every optimal action.
        """
        require_int(horizon, "horizon")
        if horizon < 0:
            raise DomainError("horizon must be non-negative")
        discount = Q(discount)
        future = {s: Q((terminal or {}).get(s, 0)) for s in self.states}
        values, policy, ties = [dict(future)], [], []
        for _ in range(horizon):
            now, pol, tie = {}, {}, {}
            for s in self.states:
                acts = self.available(s)
                if not acts:
                    now[s], pol[s], tie[s] = future[s], None, []
                    continue
                qs = [self.q_value(s, a, future, discount) for a in acts]
                best = max(qs)
                tie[s] = [a for a, q in zip(acts, qs) if q == best]
                now[s], pol[s] = best, tie[s][0]
            values.insert(0, now)
            policy.insert(0, pol)
            ties.insert(0, tie)
            future = now
        return values, policy, ties

    def evaluate(self, policy, horizon, terminal=None, discount=1):
        """Expected total reward of a given (time-dependent) policy."""
        discount = Q(discount)
        future = {s: Q((terminal or {}).get(s, 0)) for s in self.states}
        for t in range(horizon - 1, -1, -1):
            now = {}
            for s in self.states:
                a = policy[t].get(s)
                now[s] = future[s] if a is None else self.q_value(s, a, future, discount)
            future = now
        return future
