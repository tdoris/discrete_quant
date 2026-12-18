"""Exact random sampling from unbiased bits.

No floating-point uniform variate is used anywhere. Every sampler consumes
bits from a ``BitSource`` and returns a value whose distribution is exactly
the stated one; a run is reproducible from the seed or from the recorded
bits.

* ``uniform_int``: rejection from the next power of two.
* ``sample``: uniform integer below the total weight, located in the
  cumulative weights.
* ``Fldr``: the Fast Loaded Dice Roller (Saad et al., 2020), which uses
  close to the entropy-optimal number of bits per draw.
* ``bernoulli``: lazy comparison of a uniform binary expansion with p.
"""

from fractions import Fraction

from ..core import BitSource, DomainError, Q, StrictTypeError, require_int
from ..structure.weighted import Distribution


def _source(bits):
    if not isinstance(bits, BitSource):
        raise StrictTypeError("a BitSource is required")
    return bits


def uniform_int(n, bits):
    """A uniform integer in [0, n)."""
    require_int(n, "n")
    if n < 1:
        raise DomainError("n must be positive")
    _source(bits)
    k = (n - 1).bit_length()
    while True:
        x = bits.bits(k)
        if x < n:
            return x


def bernoulli(p, bits):
    """True with probability exactly p (a rational in [0, 1])."""
    p = Q(p)
    if not 0 <= p <= 1:
        raise DomainError("a probability must lie in [0, 1]")
    _source(bits)
    if p == 1:
        return True
    while p:
        p *= 2
        digit = 1 if p >= 1 else 0
        u = bits.bit()
        if u < digit:
            return True
        if u > digit:
            return False
        p -= digit
    return False


def sample(dist, bits):
    """One outcome from a Distribution."""
    if not isinstance(dist, Distribution):
        raise StrictTypeError("sample takes a Distribution")
    x = uniform_int(dist.total, bits)
    for outcome, w in dist.weights.items():
        if x < w:
            return outcome
        x -= w
    raise AssertionError("cumulative weights do not cover the total")


class Fldr:
    """Fast Loaded Dice Roller: preprocess integer weights once, then draw."""

    def __init__(self, dist):
        if not isinstance(dist, Distribution):
            raise StrictTypeError("Fldr takes a Distribution")
        self.outcomes = [o for o in dist.weights if dist.weights[o]]
        weights = [dist.weights[o] for o in self.outcomes]
        m = sum(weights)
        self.k = max((m - 1).bit_length(), 1)
        weights.append((1 << self.k) - m)   # the rejection outcome
        self._reject = len(weights) - 1
        self._h = [0] * self.k
        self._table = [[] for _ in range(self.k)]
        for level in range(self.k):
            for i, w in enumerate(weights):
                if (w >> (self.k - 1 - level)) & 1:
                    self._table[level].append(i)
            self._h[level] = len(self._table[level])

    def draw(self, bits):
        _source(bits)
        d, level = 0, 0
        while True:
            d = 2 * d + (1 - bits.bit())
            if d < self._h[level]:
                i = self._table[level][d]
                if i == self._reject:
                    d, level = 0, 0
                    continue
                return self.outcomes[i]
            d -= self._h[level]
            level += 1


def shuffle(items, bits):
    """A uniformly random permutation (Fisher-Yates)."""
    out = list(items)
    for i in range(len(out) - 1, 0, -1):
        j = uniform_int(i + 1, bits)
        out[i], out[j] = out[j], out[i]
    return out


def choose(items, k, bits):
    """k distinct items, uniformly among subsets, in their original order."""
    items = list(items)
    require_int(k, "k")
    if not 0 <= k <= len(items):
        raise DomainError("k out of range")
    out, need = [], k
    for i, x in enumerate(items):
        left = len(items) - i
        if need and uniform_int(left, bits) < need:
            out.append(x)
            need -= 1
    return out


def bootstrap_indices(n, bits):
    """n draws with replacement from range(n)."""
    return [uniform_int(n, bits) for _ in range(n)]


def expected_bits(dist):
    """Exact expected number of bits ``sample`` consumes per draw."""
    k = (dist.total - 1).bit_length()
    if k == 0:
        return Fraction(0)
    return Fraction(k * (1 << k), dist.total)
