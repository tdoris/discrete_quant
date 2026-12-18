"""Information measures on finite distributions.

Shannon entropy of integer weights w with total W is

    H = log W - (1/W) sum w_i log w_i  =  (1/W) log( W^W / prod w_i^w_i ).

The value is irrational in general. Three exact things are available:

* the *exact form*: the rational R = W^W / prod w_i^w_i with H = log(R) / W;
* an exact *comparison* of two entropies, by comparing integer powers of
  their exact forms, with no logarithm evaluated;
* a computable real that can be enclosed to any precision.

The exact form can be a very large integer; building it is not efficient
and it exists for comparison, not for storage. Collision probability and
the effective number of states are rational alternatives with different
meanings.
"""

from fractions import Fraction

from ..scalar.algebraic import Algebraic
from ..core import DomainError, Ordering, Q, StrictTypeError, ordering_of
from ..scalar import computable
from ..scalar.computable import Real
from ..structure.weighted import Distribution


def _dist(d):
    if not isinstance(d, Distribution):
        raise StrictTypeError("expected a Distribution")
    return d


def entropy_form(dist):
    """(R, W) with entropy = log(R) / W in nats, R a positive rational >= 1."""
    d = _dist(dist)
    den = 1
    for w in d.weights.values():
        if w:
            den *= w ** w
    return Fraction(d.total ** d.total, den), d.total


def _base(base):
    """A logarithm base: positive and not 1 (log 1 = 0 would divide by zero)."""
    if isinstance(base, Real):
        return base
    if isinstance(base, Algebraic):
        bad = base.sign() <= 0 or base.compare(1) is Ordering.EQUAL
    else:
        base = Q(base)
        bad = base <= 0 or base == 1
    if bad:
        raise DomainError("a logarithm base is positive and different from 1")
    return base


def entropy(dist, base=None):
    """Entropy as a computable real, in nats or in the given log base."""
    d = _dist(dist)
    total = Real.of(0)
    for w in d.weights.values():
        if w > 1:
            total = total + computable.log(w) * w
    h = computable.log(d.total) - total / d.total if d.total > 1 else Real.of(0)
    return h / computable.log(_base(base)) if base is not None else h


def compare_entropy(p, q):
    """Exact Ordering of H(p) against H(q)."""
    (rp, wp), (rq, wq) = entropy_form(p), entropy_form(q)
    # log(rp)/wp vs log(rq)/wq  <=>  rp**wq vs rq**wp
    lhs, rhs = rp ** wq, rq ** wp
    return ordering_of((lhs > rhs) - (lhs < rhs))


def collision_probability(dist):
    """Probability that two independent draws coincide."""
    d = _dist(dist)
    return Fraction(sum(w * w for w in d.weights.values()), d.total ** 2)


def effective_states(dist):
    """Inverse collision probability: W^2 / sum w_i^2."""
    return 1 / collision_probability(dist)


def _aligned(p, q):
    p, q = _dist(p), _dist(q)
    keys = list(dict.fromkeys(list(p.weights) + list(q.weights)))
    return keys, p, q


def kl_form(p, q):
    """(R, W) with KL(p || q) = log(R) / W, where W is the total weight of p.
    Raises when p puts mass where q has none (the divergence is infinite)."""
    keys, p, q = _aligned(p, q)
    r = Fraction(1)
    for k in keys:
        wp, wq = p.weight(k), q.weight(k)
        if wp == 0:
            continue
        if wq == 0:
            raise DomainError("KL divergence is infinite: p has mass outside the support of q")
        r *= (Fraction(wp, p.total) / Fraction(wq, q.total)) ** wp
    return r, p.total


def kl_divergence(p, q, base=None):
    r, w = kl_form(p, q)
    out = computable.log(r) / w if r != 1 else Real.of(0)
    return out / computable.log(_base(base)) if base is not None else out


def cross_entropy(p, q, base=None):
    keys, p, q = _aligned(p, q)
    total = Real.of(0)
    for k in keys:
        wp, wq = p.weight(k), q.weight(k)
        if wp == 0:
            continue
        if wq == 0:
            raise DomainError("cross entropy is infinite: p has mass outside the support of q")
        if wq != q.total:
            total = total + computable.log(Fraction(q.total, wq)) * Fraction(wp, p.total)
    return total / computable.log(_base(base)) if base is not None else total


def mutual_information_form(joint):
    """For a Distribution on pairs (x, y): (R, W) with I(X; Y) = log(R) / W."""
    d = _dist(joint)
    wx, wy = {}, {}
    for (x, y), w in d.weights.items():
        wx[x] = wx.get(x, 0) + w
        wy[y] = wy.get(y, 0) + w
    r = Fraction(1)
    for (x, y), w in d.weights.items():
        if w:
            r *= Fraction(w * d.total, wx[x] * wy[y]) ** w
    return r, d.total


def mutual_information(joint, base=None):
    r, w = mutual_information_form(joint)
    out = computable.log(r) / w if r != 1 else Real.of(0)
    return out / computable.log(_base(base)) if base is not None else out


def is_independent(joint):
    """Exact: the mutual information is zero iff R == 1."""
    return mutual_information_form(joint)[0] == 1


def compare_mutual_information(a, b):
    """Exact Ordering of I(a) against I(b) for two joint distributions."""
    (ra, wa), (rb, wb) = mutual_information_form(a), mutual_information_form(b)
    lhs, rhs = ra ** wb, rb ** wa
    return ordering_of((lhs > rhs) - (lhs < rhs))


__all__ = ["Ordering", "collision_probability", "compare_entropy", "compare_mutual_information",
           "cross_entropy", "effective_states", "entropy", "entropy_form", "is_independent",
           "kl_divergence", "kl_form", "mutual_information", "mutual_information_form"]
