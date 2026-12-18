"""Finite probability spaces with rational probabilities.

A ``Space`` is a finite outcome set with non-negative integer weights w and
total W > 0; P(A) = W(A) / W. Conditioning restricts the weights,
independent composition is the tensor product, and a random variable is a
function on outcomes whose distribution is the push-forward.

This also holds the exact discrete families (binomial, hypergeometric,
multinomial, geometric, negative binomial) as rational probability mass
functions.
"""

from fractions import Fraction
from math import comb

from ..core import DomainError, Q, require_int
from ..structure.weighted import Distribution


class Space:
    __slots__ = ("dist",)

    def __init__(self, weights):
        """``weights``: a Distribution, or a mapping outcome -> weight."""
        self.dist = weights if isinstance(weights, Distribution) else Distribution(dict(weights))

    @classmethod
    def uniform(cls, outcomes):
        outcomes = list(outcomes)
        if not outcomes:
            raise DomainError("a space needs at least one outcome")
        return cls({o: 1 for o in outcomes})

    @property
    def outcomes(self):
        return self.dist.outcomes

    @property
    def total(self):
        return self.dist.total

    def mass(self, event):
        """Integer weight W(A) of an event (predicate or collection)."""
        if callable(event):
            return sum(w for o, w in self.dist.weights.items() if event(o))
        chosen = set(event)
        return sum(w for o, w in self.dist.weights.items() if o in chosen)

    def prob(self, event):
        return Fraction(self.mass(event), self.total)

    def p(self, outcome):
        return self.dist.p(outcome)

    def given(self, event):
        """The space conditioned on an event of positive probability."""
        pred = event if callable(event) else (lambda o, s=set(event): o in s)
        kept = {o: w for o, w in self.dist.weights.items() if pred(o) and w}
        if not kept:
            raise DomainError("conditioning on an event of probability zero")
        return Space(kept)

    def independent(self, a, b):
        """Exact test: W(A and B) * W == W(A) * W(B)."""
        pa = a if callable(a) else (lambda o, s=set(a): o in s)
        pb = b if callable(b) else (lambda o, s=set(b): o in s)
        both = self.mass(lambda o: pa(o) and pb(o))
        return both * self.total == self.mass(pa) * self.mass(pb)

    def product(self, other):
        """Independent composition: outcomes are pairs."""
        return Space({(a, b): wa * wb for a, wa in self.dist.weights.items()
                      for b, wb in other.dist.weights.items()})

    def power(self, n):
        """n independent copies: outcomes are n-tuples."""
        require_int(n, "n")
        if n < 1:
            raise DomainError("n must be positive")
        out = {(o,): w for o, w in self.dist.weights.items()}
        for _ in range(n - 1):
            out = {t + (o,): wt * w for t, wt in out.items() for o, w in self.dist.weights.items()}
        return Space(out)

    def map(self, f):
        """Distribution of the random variable f (push-forward)."""
        out = {}
        for o, w in self.dist.weights.items():
            k = f(o)
            out[k] = out.get(k, 0) + w
        return Space(out)

    def expectation(self, f=lambda o: o):
        return sum((Q(f(o)) * w for o, w in self.dist.weights.items()), Fraction(0)) / self.total

    def variance(self, f=lambda o: o):
        mean = self.expectation(f)
        return self.expectation(lambda o: (Q(f(o)) - mean) ** 2)

    def covariance(self, f, g):
        mf, mg = self.expectation(f), self.expectation(g)
        return self.expectation(lambda o: (Q(f(o)) - mf) * (Q(g(o)) - mg))

    def cdf(self, x, f=lambda o: o):
        return self.prob(lambda o: f(o) <= x)

    def quantile(self, q, f=lambda o: o):
        """Smallest value v of f with P(f <= v) >= q, for 0 < q <= 1."""
        q = Q(q)
        if not 0 < q <= 1:
            raise DomainError("quantile level must be in (0, 1]")
        mapped = self.map(f)   # its weights are reduced, so use its own total
        acc = 0
        for v, w in sorted(mapped.dist.weights.items()):
            acc += w
            if acc >= q * mapped.total:
                return v
        raise DomainError("unreachable")

    def __eq__(self, other):
        return isinstance(other, Space) and self.dist == other.dist

    def __hash__(self):
        return hash(self.dist)

    def __repr__(self):
        return f"Space({self.dist.weights})"


def _prob(p):
    p = Q(p)
    if not 0 <= p <= 1:
        raise DomainError("a probability must lie in [0, 1]")
    return p


def binomial_pmf(n, k, p):
    require_int(n, "n")
    require_int(k, "k")
    p = _prob(p)
    if n < 0:
        raise DomainError("n must be non-negative")
    if not 0 <= k <= n:
        return Fraction(0)
    return comb(n, k) * p ** k * (1 - p) ** (n - k)


def binomial_cdf(n, k, p):
    return sum((binomial_pmf(n, j, p) for j in range(0, min(k, n) + 1)), Fraction(0))


def hypergeometric_pmf(population, successes, draws, k):
    """P(k successes in ``draws`` draws without replacement)."""
    for name, v in (("population", population), ("successes", successes), ("draws", draws)):
        require_int(v, name)
    if not (0 <= successes <= population and 0 <= draws <= population):
        raise DomainError("need 0 <= successes, draws <= population")
    if k < max(0, draws - (population - successes)) or k > min(draws, successes):
        return Fraction(0)
    return Fraction(comb(successes, k) * comb(population - successes, draws - k),
                    comb(population, draws))


def multinomial_pmf(counts, probs):
    probs = [_prob(p) for p in probs]
    if len(counts) != len(probs) or sum(probs) != 1:
        raise DomainError("need one probability per count, summing to one")
    out, used = Fraction(1), 0
    for c, p in zip(counts, probs):
        require_int(c, "count")
        if c < 0:
            return Fraction(0)
        used += c
        out *= comb(used, c) * p ** c
    return out


def geometric_pmf(k, p):
    """P(first success on trial k), k >= 1."""
    p = _prob(p)
    return (1 - p) ** (k - 1) * p if k >= 1 else Fraction(0)


def negative_binomial_pmf(k, r, p):
    """P(k failures before the r-th success)."""
    p = _prob(p)
    if r < 1:
        raise DomainError("r must be positive")
    return comb(k + r - 1, k) * p ** r * (1 - p) ** k if k >= 0 else Fraction(0)
