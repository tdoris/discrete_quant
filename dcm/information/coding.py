"""Codes and description length.

Code lengths are integers and expected lengths are rationals. The functions
here give the exact cost, in bits, of describing a choice from a finite
class, which is what a claim about numerical resolution has to be weighed
against: a model with m coefficients on a K-level grid is one of K^m
candidates and costs about m log2 K bits to name, before the cost of
describing the grid, the model structure and the data given the model.
"""

import heapq
from fractions import Fraction

from ..core import DomainError, Q, StrictTypeError, require_int
from ..structure.weighted import Distribution


def huffman(dist):
    """An optimal prefix code for a Distribution: {outcome: bit string}.
    Ties are broken by insertion order, so the code is deterministic."""
    if not isinstance(dist, Distribution):
        raise StrictTypeError("expected a Distribution")
    kept = [(o, w) for o, w in dist.weights.items() if w]
    items = [(w, i, o) for i, (o, w) in enumerate(kept)]   # consecutive, unique tie-breakers
    if len(items) == 1:
        return {items[0][2]: "0"}
    heap = [(w, i, (o,)) for w, i, o in items]
    heapq.heapify(heap)
    code = {o: "" for _, _, o in items}
    counter = len(items)
    while len(heap) > 1:
        w0, _, g0 = heapq.heappop(heap)
        w1, _, g1 = heapq.heappop(heap)
        for o in g0:
            code[o] = "0" + code[o]
        for o in g1:
            code[o] = "1" + code[o]
        heapq.heappush(heap, (w0 + w1, counter, g0 + g1))
        counter += 1
    return code


def expected_length(code, dist):
    """Exact expected code length under a distribution."""
    missing = [o for o in dist.support if o not in code]
    if missing:
        raise DomainError(f"no codeword for {missing!r}")
    return sum((len(code[o]) * dist.p(o) for o in dist.support), Fraction(0))


def kraft_sum(lengths):
    """Sum of 2**-length. At most one iff a prefix code with these lengths exists."""
    return sum((Fraction(1, 1 << require_int(n, "length")) for n in lengths), Fraction(0))


def is_prefix_free(code):
    words = sorted(code.values())
    return all(not b.startswith(a) for a, b in zip(words, words[1:]))


def shannon_lengths(dist):
    """ceil(log2(1 / p)) for each outcome, computed in integers."""
    out = {}
    for o in dist.support:
        w, length = dist.weight(o), 0
        while (w << length) < dist.total:
            length += 1
        out[o] = length
    return out


def ceil_log2(n):
    """Smallest b with 2**b >= n, for a positive integer n."""
    require_int(n, "n")
    if n < 1:
        raise DomainError("n must be positive")
    return (n - 1).bit_length()


def index_bits(class_size):
    """Bits to name one member of a finite class with a fixed-length code."""
    return ceil_log2(class_size)


def lattice_model_bits(coefficients, levels):
    """Bits to name one model with ``coefficients`` coefficients, each on a
    grid of ``levels`` values: ceil(log2(levels ** coefficients))."""
    require_int(coefficients, "coefficients")
    require_int(levels, "levels")
    if coefficients < 0 or levels < 1:
        raise DomainError("need coefficients >= 0 and levels >= 1")
    return ceil_log2(levels ** coefficients)


def elias_gamma_bits(n):
    """Length of the Elias gamma code of a positive integer: a universal
    code for integers of unknown size."""
    require_int(n, "n")
    if n < 1:
        raise DomainError("n must be positive")
    return 2 * n.bit_length() - 1


def integer_bits(n):
    """Bits to encode any integer (sign plus Elias gamma of |n| + 1)."""
    require_int(n, "n")
    return 1 + elias_gamma_bits(abs(n) + 1)


def description_length(model_bits, data_bits):
    """Two-part code length. Both parts must be supplied: a model cost with
    no data cost, or the reverse, is not a description length."""
    return Q(model_bits) + Q(data_bits)


def select_by_description_length(candidates):
    """Index of the candidate with the shortest two-part code.

    ``candidates`` is a list of (model_bits, data_bits) with rational
    entries. Ties are reported: the result is the list of all minimisers.
    """
    if not candidates:
        raise DomainError("no candidates")
    totals = [description_length(m, d) for m, d in candidates]
    best = min(totals)
    return [i for i, t in enumerate(totals) if t == best], best
