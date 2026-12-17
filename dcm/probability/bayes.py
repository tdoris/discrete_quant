"""Bayesian updating with deferred normalisation, and urn predictives.

``Belief`` keeps unnormalised integer weights over hypotheses. An update
multiplies each weight by a likelihood weight; no division happens until a
posterior probability is asked for. It also counts the observations folded
in, because the weights alone cannot say how much data produced them, and
it makes no claim that the observations were independent: that assumption
belongs to the caller who supplies the likelihoods.

``Urn`` is the Polya-urn form of the beta-Bernoulli model with positive
integer prior parameters: the predictive probability is a ratio of counts
and no continuous latent probability is stored.
"""

from fractions import Fraction
from math import gcd, lcm

from ..core import DomainError, Q, require_int
from ..structure.weighted import Distribution, Evidence


class Belief:
    __slots__ = ("weights", "observations")

    def __init__(self, prior, observations=0):
        """``prior``: mapping hypothesis -> non-negative weight, or a
        Distribution."""
        if isinstance(prior, Distribution):
            prior = prior.weights
        raw = {h: Q(w) for h, w in dict(prior).items()}
        if any(w < 0 for w in raw.values()) or all(w == 0 for w in raw.values()):
            raise DomainError("a prior needs non-negative weights with positive total")
        scale = lcm(*[w.denominator for w in raw.values()])
        self.weights = {h: int(w * scale) for h, w in raw.items()}
        self.observations = observations

    def update(self, likelihood, count=1):
        """Multiply by likelihood weights {hypothesis: weight}. The weights
        need only be proportional to the likelihoods, on a common scale
        across hypotheses. Returns a new Belief."""
        require_int(count, "count")
        if count < 0:
            raise DomainError("an observation count is non-negative")
        missing = [h for h in self.weights if h not in likelihood]
        if missing:
            raise DomainError(f"no likelihood for hypotheses {missing!r}")
        lik = {h: Q(likelihood[h]) for h in self.weights}
        if any(v < 0 for v in lik.values()):
            raise DomainError("likelihood weights must be non-negative")
        scale = lcm(*[v.denominator for v in lik.values()])
        new = {h: w * int(lik[h] * scale) for h, w in self.weights.items()}
        if all(v == 0 for v in new.values()):
            raise DomainError("the observation has probability zero under every hypothesis")
        return Belief(new, self.observations + count)

    def reduced(self):
        """The same belief with the common factor removed from the weights."""
        g = gcd(*self.weights.values())
        return Belief({h: w // g for h, w in self.weights.items()}, self.observations)

    def posterior(self):
        return Distribution(self.weights)

    def p(self, hypothesis):
        return Fraction(self.weights[hypothesis], sum(self.weights.values()))

    def odds(self, a, b):
        if self.weights[b] == 0:
            raise DomainError("odds against a hypothesis of weight zero are undefined")
        return Fraction(self.weights[a], self.weights[b])

    def __repr__(self):
        return f"Belief({self.weights}, observations={self.observations})"


class Urn:
    """Polya urn: ``success`` and ``failure`` are positive integer counts."""

    __slots__ = ("success", "failure", "start")

    def __init__(self, success, failure, _start=None):
        require_int(success, "success")
        require_int(failure, "failure")
        if success < 1 or failure < 1:
            raise DomainError("urn counts must be positive")
        self.success, self.failure = success, failure
        self.start = _start or (success, failure)

    def predictive(self):
        """Probability that the next observation is a success."""
        return Fraction(self.success, self.success + self.failure)

    def observe(self, outcome):
        """Return the urn after seeing a success (True/1) or failure."""
        if not isinstance(outcome, (int, bool)) or outcome not in (0, 1):
            raise DomainError("an outcome is 0 or 1 (or a bool)")
        if outcome:
            return Urn(self.success + 1, self.failure, self.start)
        return Urn(self.success, self.failure + 1, self.start)

    def observe_all(self, outcomes):
        urn = self
        for o in outcomes:
            urn = urn.observe(o)
        return urn

    def sequence_probability(self, outcomes):
        """Probability of an exact sequence of outcomes. It depends only on
        the numbers of successes and failures (exchangeability)."""
        urn, p = self, Fraction(1)
        for o in outcomes:
            q = urn.predictive()
            p *= q if o else 1 - q
            urn = urn.observe(o)
        return p

    def evidence(self):
        """Observations folded in since the urn was created."""
        return Evidence({1: self.success - self.start[0], 0: self.failure - self.start[1]})
