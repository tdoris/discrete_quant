"""Typed weights: distributions, evidence and costs are different objects.

All three can be stored as a vector of numbers over a finite support, and
confusing them loses information or invents it:

* a ``Distribution`` is projective: scaling every weight by the same
  positive number denotes the same distribution, so it is stored in a
  canonical form and ``Distribution(7, 3) == Distribution(7000, 3000)``;
* ``Evidence`` records observed counts: ``Evidence(7, 3)`` and
  ``Evidence(7000, 3000)`` are different amounts of data and are never
  normalised;
* a ``Cost`` is an additive quantity attached to outcomes, with no notion
  of mass or normalisation.

Conversions between them are explicit methods; arithmetic across the types
raises.
"""

from fractions import Fraction
from math import gcd, lcm

from ..core import DimensionError, DomainError, Q, StrictTypeError, is_int, require_int


def _as_mapping(args, kwargs_support):
    if len(args) == 1 and isinstance(args[0], dict):
        return dict(args[0])
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = tuple(args[0])
    support = kwargs_support if kwargs_support is not None else range(len(args))
    support = list(support)
    if len(support) != len(args):
        raise DimensionError("support and weights differ in length")
    if len(set(support)) != len(support):
        raise DomainError("duplicate outcome in the support")
    return dict(zip(support, args))


class Distribution:
    """A probability distribution on a finite support, as canonical
    non-negative integer weights with greatest common divisor one."""

    __slots__ = ("weights", "total")

    def __init__(self, *weights, support=None):
        raw = {k: Q(v) for k, v in _as_mapping(weights, support).items()}
        if any(v < 0 for v in raw.values()):
            raise DomainError("weights must be non-negative")
        if not raw or all(v == 0 for v in raw.values()):
            raise DomainError("a distribution needs positive total weight")
        scale = lcm(*[v.denominator for v in raw.values()])
        ints = {k: int(v * scale) for k, v in raw.items()}
        g = gcd(*ints.values())
        self.weights = {k: v // g for k, v in ints.items()}
        self.total = sum(self.weights.values())

    @property
    def support(self):
        """Outcomes with positive probability."""
        return [k for k, v in self.weights.items() if v]

    @property
    def outcomes(self):
        """All outcomes of the space, including those of probability zero."""
        return list(self.weights)

    def weight(self, outcome):
        return self.weights.get(outcome, 0)

    def p(self, outcome):
        return Fraction(self.weights.get(outcome, 0), self.total)

    def prob(self, event):
        """Probability of an event: a predicate or a collection of outcomes."""
        if callable(event):
            mass = sum(w for k, w in self.weights.items() if event(k))
        else:
            chosen = set(event)
            mass = sum(w for k, w in self.weights.items() if k in chosen)
        return Fraction(mass, self.total)

    def __eq__(self, other):
        if not isinstance(other, Distribution):
            return NotImplemented
        mine = {k: v for k, v in self.weights.items() if v}
        theirs = {k: v for k, v in other.weights.items() if v}
        return mine == theirs

    def __hash__(self):
        return hash(frozenset((k, v) for k, v in self.weights.items() if v))

    def __repr__(self):
        return f"Distribution({self.weights})"

    def _refuse(self, other):
        raise StrictTypeError("distributions do not add or scale; use mixture() or update()")

    __add__ = __radd__ = __mul__ = __rmul__ = __sub__ = _refuse


def mixture(parts):
    """Mixture of distributions: parts is [(distribution, weight)]."""
    out, total_w = {}, Fraction(0)
    for dist, w in parts:
        w = Q(w)
        if w < 0:
            raise DomainError("mixture weights must be non-negative")
        total_w += w
        for k, v in dist.weights.items():
            out[k] = out.get(k, Fraction(0)) + w * Fraction(v, dist.total)
    if total_w == 0:
        raise DomainError("mixture weights sum to zero")
    return Distribution(out)


class Evidence:
    """Observed counts. Merging adds; retracting subtracts a known part."""

    __slots__ = ("counts",)

    def __init__(self, *counts, support=None):
        raw = _as_mapping(counts, support)
        for v in raw.values():
            require_int(v, "count")
            if v < 0:
                raise DomainError("counts must be non-negative")
        self.counts = raw

    @property
    def n(self):
        return sum(self.counts.values())

    def count(self, outcome):
        return self.counts.get(outcome, 0)

    def observe(self, outcome, times=1):
        require_int(times, "times")
        if times < 0:
            raise DomainError("times must be non-negative")
        out = dict(self.counts)
        out[outcome] = out.get(outcome, 0) + times
        return Evidence(out)

    def __add__(self, other):
        if not isinstance(other, Evidence):
            raise StrictTypeError("evidence merges only with evidence")
        out = dict(self.counts)
        for k, v in other.counts.items():
            out[k] = out.get(k, 0) + v
        return Evidence(out)

    def __sub__(self, other):
        if not isinstance(other, Evidence):
            raise StrictTypeError("evidence retracts only evidence")
        out = dict(self.counts)
        for k, v in other.counts.items():
            if out.get(k, 0) < v:
                raise DomainError(f"cannot retract {v} observations of {k!r}: only {out.get(k, 0)} held")
            out[k] = out.get(k, 0) - v
        return Evidence(out)

    def empirical(self):
        """The empirical distribution. This forgets the sample size."""
        if self.n == 0:
            raise DomainError("no observations: the empirical distribution is undefined")
        return Distribution(self.counts)

    def __eq__(self, other):
        if not isinstance(other, Evidence):
            return NotImplemented
        mine = {k: v for k, v in self.counts.items() if v}
        return mine == {k: v for k, v in other.counts.items() if v}

    def __hash__(self):
        return hash(frozenset((k, v) for k, v in self.counts.items() if v))

    def __repr__(self):
        return f"Evidence({self.counts})"


class Cost:
    """An additive rational quantity per outcome."""

    __slots__ = ("values",)

    def __init__(self, *values, support=None):
        self.values = {k: Q(v) for k, v in _as_mapping(values, support).items()}

    def __add__(self, other):
        if not isinstance(other, Cost):
            raise StrictTypeError("costs add only to costs")
        if set(other.values) != set(self.values):
            raise DimensionError("costs are defined on different outcomes")
        return Cost({k: v + other.values[k] for k, v in self.values.items()})

    def scale(self, c):
        return Cost({k: v * Q(c) for k, v in self.values.items()})

    def expected(self, dist):
        """Expected cost under a distribution."""
        if not isinstance(dist, Distribution):
            raise StrictTypeError("expected() takes a Distribution")
        missing = [k for k in dist.support if k not in self.values]
        if missing:
            raise DimensionError(f"no cost for outcomes {missing!r}")
        return sum((self.values[k] * dist.p(k) for k in dist.support), Fraction(0))

    def argmin(self):
        best = min(self.values.values())
        return [k for k, v in self.values.items() if v == best]

    def __eq__(self, other):
        return isinstance(other, Cost) and self.values == other.values

    def __hash__(self):
        return hash(frozenset(self.values.items()))

    def __repr__(self):
        return f"Cost({self.values})"


__all__ = ["Cost", "Distribution", "Evidence", "is_int", "mixture"]
