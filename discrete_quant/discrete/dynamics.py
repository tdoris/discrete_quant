"""Finite-state dynamics, graph operators and path words (section 8).

Everything starts from counts over a declared, finite alphabet of hashable
symbols (direction, jump class, band, regime, ...).

  TransitionCounts   contexts of ``order`` previous states -> next state.
                     Probabilities are exact rationals M_ij / sum_j M_ij.
  TransitionMatrix   a row-stochastic rational matrix: exact powers for small
                     chains, certified fixed-point bounds for long horizons,
                     exact stationary distribution.
  HoldingTimes       run lengths per state, for when events are not equal
                     calendar durations, and the jump chain of a semi-Markov
                     description.
  Graph operators    integer ladder Laplacian L = B'WB, gradient, polynomial
                     filters in L, walk counts. No eigendecomposition.
  Path words         consecutive word counts and ordered-subsequence counts.

A first-order chain is a baseline, not a finding. ``likelihood`` scores any
fitted model on a held-out stream as an exact rational so that orders can be
compared without rounding; whether a richer model earns its keep is an
out-of-sample question.
"""

from collections import Counter
from itertools import product

from ..dcm.operators import calculus as _calculus
from ..dcm.operators import linalg
from ..dcm.scalar import semiring as _semiring
from ..dcm.structure import graph as _graph
from .errors import StrictTypeError, UndefinedError
from .rational import Rational, semiring_for
from .risk import solve_exact
from .strict import require_int


def _rational_rows(rows):
    return [[Rational._coerce(x) for x in row] for row in rows]


def _alphabet(alphabet):
    alphabet = tuple(alphabet)
    if not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("alphabet must be non-empty with distinct symbols")
    return alphabet


def _hashable(x):
    try:
        hash(x)
    except TypeError:
        return False
    return True


def _positive(x, name):
    require_int(x, name)
    if x <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return x


# -- transition counts --------------------------------------------------------

class TransitionCounts:
    """Counts of (previous ``order`` states) -> next state.

    ``update`` consumes one stream in order; ``reset`` breaks it (session
    boundary, halt, missing observation) so that no transition is counted
    across the break. ``merge`` adds counts from separately counted streams.
    """

    def __init__(self, alphabet, order=1):
        self.alphabet = _alphabet(alphabet)
        self.order = _positive(order, "order")
        self._index = {s: i for i, s in enumerate(self.alphabet)}
        self.counts = Counter()      # (context tuple, next symbol) -> count
        self.context_totals = Counter()
        self._context = ()

    @classmethod
    def from_sequence(cls, symbols, alphabet, order=1):
        out = cls(alphabet, order)
        for s in symbols:
            out.update(s)
        return out

    def _check(self, symbol):
        if symbol not in self._index:
            raise ValueError(f"symbol {symbol!r} is not in the declared alphabet")

    def update(self, symbol):
        self._check(symbol)
        if len(self._context) == self.order:
            self.counts[(self._context, symbol)] += 1
            self.context_totals[self._context] += 1
        self._context = (self._context + (symbol,))[-self.order:]

    def reset(self):
        self._context = ()

    def merge(self, other):
        if not isinstance(other, TransitionCounts):
            raise StrictTypeError("merge expects TransitionCounts")
        if (other.alphabet, other.order) != (self.alphabet, self.order):
            raise ValueError("cannot merge counts with a different alphabet or order")
        out = TransitionCounts(self.alphabet, self.order)
        out.counts = self.counts + other.counts
        out.context_totals = self.context_totals + other.context_totals
        return out

    @property
    def total(self):
        return sum(self.context_totals.values())

    def _context_of(self, context):
        if self.order == 1 and _hashable(context) and context in self._index:
            context = (context,)              # a single state, which may itself be a tuple
        else:
            context = tuple(context) if isinstance(context, (tuple, list)) else (context,)
        if len(context) != self.order:
            raise ValueError(f"context must have {self.order} states")
        for s in context:
            self._check(s)
        return context

    def count(self, context, symbol):
        self._check(symbol)
        return self.counts[(self._context_of(context), symbol)]

    def probability(self, context, symbol, alpha=None):
        """P(next = symbol | context), exact.

        Without ``alpha`` this is the raw frequency and is undefined for a
        context never seen. With a positive Rational ``alpha`` it is the
        additively smoothed (count + alpha) / (total + alpha * |alphabet|),
        defined everywhere and never zero: the form to use out of sample.
        """
        self._check(symbol)
        return self._probability(self._context_of(context), symbol, alpha)

    def _probability(self, context, symbol, alpha):
        n, total = self.counts[(context, symbol)], self.context_totals[context]
        if alpha is None:
            if total == 0:
                raise UndefinedError(f"context {context!r} was never observed")
            return Rational(n, total)
        if not isinstance(alpha, Rational) or alpha <= 0:
            raise StrictTypeError("alpha must be a positive Rational")
        return (alpha + n) / (alpha * len(self.alphabet) + total)

    def contexts(self):
        return list(product(self.alphabet, repeat=self.order))

    def matrix(self, alpha=None):
        """First-order transition matrix over the alphabet."""
        if self.order != 1:
            raise UndefinedError("matrix() is for first-order counts; use lifted_matrix()")
        return TransitionMatrix(
            [[self._probability((a,), b, alpha) for b in self.alphabet] for a in self.alphabet],
            self.alphabet)

    def lifted_matrix(self, alpha=None):
        """The order-m chain as a first-order chain on contexts."""
        ctxs = self.contexts()
        pos = {c: i for i, c in enumerate(ctxs)}
        rows = [[Rational(0)] * len(ctxs) for _ in ctxs]
        for c in ctxs:
            for s in self.alphabet:
                rows[pos[c]][pos[(c + (s,))[1:]]] = self._probability(c, s, alpha)
        return TransitionMatrix(rows, ctxs)

    def likelihood(self, symbols, alpha):
        """Exact probability this model assigns to a held-out stream, given
        its first ``order`` states. A product of smoothed rationals. To
        compare models of different order, score them from the same position
        with ``likelihood_from`` (``compare_orders`` does this)."""
        return self.likelihood_from(symbols, alpha, self.order)

    def likelihood_from(self, symbols, alpha, start):
        symbols = list(symbols)
        if start < self.order:
            raise ValueError("start must be at least the model order")
        value = Rational(1)
        for t in range(start, len(symbols)):
            self._check(symbols[t])
            context = tuple(symbols[t - self.order:t])
            for c in context:
                self._check(c)
            value = value * self._probability(context, symbols[t], alpha)
        return value


def compare_orders(train, test, alphabet, orders, alpha):
    """Out-of-sample exact likelihoods for several Markov orders.

    Every model is fitted on ``train`` and scored on the same positions of
    ``test`` (from max(orders) on), so the rationals are directly comparable.
    Returns {order: likelihood}; the larger is the better predictor.
    """
    train, test = list(train), list(test)
    start = max(orders)
    return {m: TransitionCounts.from_sequence(train, alphabet, m).likelihood_from(test, alpha, start)
            for m in orders}


# -- transition matrices ------------------------------------------------------

class TransitionMatrix:
    """A row-stochastic matrix of Rationals over labelled states."""

    def __init__(self, rows, states=None):
        rows = [list(r) for r in rows]
        n = len(rows)
        if n == 0 or any(len(r) != n for r in rows):
            raise ValueError("transition matrix must be square and non-empty")
        for r in rows:
            for x in r:
                if not isinstance(x, Rational):
                    raise StrictTypeError("transition probabilities must be Rational")
                if x < 0:
                    raise ValueError("transition probabilities must be non-negative")
            if sum(r, Rational(0)) != 1:
                raise ValueError("each row must sum to exactly 1")
        self.rows = rows
        self.states = tuple(states) if states is not None else tuple(range(n))
        if len(self.states) != n:
            raise ValueError("one label per state")

    def __len__(self):
        return len(self.rows)

    def __eq__(self, other):
        if not isinstance(other, TransitionMatrix):
            return NotImplemented
        return self.rows == other.rows and self.states == other.states

    __hash__ = None

    def __matmul__(self, other):
        n = len(self)
        if not isinstance(other, TransitionMatrix) or len(other) != n:
            raise StrictTypeError("can only multiply transition matrices of the same size")
        if other.states != self.states:
            raise ValueError("transition matrices must list the same states in the same order")
        return TransitionMatrix(_rational_rows(linalg.matmul(self.rows, other.rows)), self.states)

    def power(self, horizon):
        """T^h exactly, by repeated squaring. Denominators grow roughly
        linearly in h in bit length: fine for small chains and short horizons."""
        require_int(horizon, "horizon")
        if horizon < 0:
            raise ValueError("horizon must be non-negative")
        return TransitionMatrix(_rational_rows(linalg.matpow(self.rows, horizon)), self.states)

    def step(self, distribution):
        """One step of a row distribution: p -> p T."""
        if len(distribution) != len(self) or not all(isinstance(p, Rational) for p in distribution):
            raise StrictTypeError("distribution must be Rationals, one per state")
        return _rational_rows([linalg.matvec(linalg.transpose(self.rows), list(distribution))])[0]

    def power_bounds(self, horizon, scale):
        """Certified fixed-point bounds on T^h.

        Returns integer matrices (lo, hi) with lo/scale <= T^h <= hi/scale
        entrywise. All entries are non-negative, so rounding every product
        down for ``lo`` and up for ``hi`` keeps the bounds valid at each
        squaring. Every entry of a power of a stochastic matrix is at most 1,
        so upper bounds are capped at ``scale``: stored integers never exceed
        ``scale`` and intermediates never exceed n * scale^2, whatever h.
        The width hi - lo is returned for inspection, not assumed small; a
        coarse scale and a long horizon give wide (still valid) bounds.
        """
        require_int(horizon, "horizon")
        _positive(scale, "scale")
        if horizon < 0:
            raise ValueError("horizon must be non-negative")
        n = len(self)
        lo = [[(x.num * scale) // x.den for x in row] for row in self.rows]
        hi = [[-((-x.num * scale) // x.den) for x in row] for row in self.rows]
        eye = [[scale * int(i == j) for j in range(n)] for i in range(n)]

        def mul(a, b, up):
            cols = list(zip(*b))
            out = []
            for row in a:
                line = []
                for col in cols:
                    s = sum(x * y for x, y in zip(row, col))
                    line.append(min(-((-s) // scale), scale) if up else s // scale)
                out.append(line)
            return out

        rlo, rhi = eye, eye
        while horizon:
            if horizon & 1:
                rlo, rhi = mul(rlo, lo, False), mul(rhi, hi, True)
            lo, hi = mul(lo, lo, False), mul(hi, hi, True)
            horizon >>= 1
        return rlo, rhi

    def stationary(self):
        """The exact stationary distribution pi = pi T, sum(pi) = 1.

        Raises ``UndefinedError`` when it is not unique (more than one closed
        class). Periodic chains still have a unique stationary distribution.
        """
        n = len(self)
        # columns of (T' - I) pi = 0, with one equation replaced by sum(pi) = 1
        a = [[self.rows[j][i] - int(i == j) for j in range(n)] for i in range(n)]
        a[-1] = [Rational(1)] * n
        b = [Rational(0)] * (n - 1) + [Rational(1)]
        try:
            pi = solve_exact(a, b)
        except UndefinedError:
            raise UndefinedError("stationary distribution is not unique") from None
        return pi


# -- holding times ------------------------------------------------------------

_NO_STATE = object()

class HoldingTimes:
    """Completed runs of each state, and the jump chain between runs.

    A run ends when the state changes. The run still open at the end of the
    stream (or at a ``reset``) is censored: its length so far is a lower bound,
    and it is recorded separately rather than mixed into the histogram.
    Durations are counted in observations, or in time units when integer
    timestamps are supplied (time from entering a state to leaving it).
    """

    def __init__(self, alphabet):
        self.alphabet = _alphabet(alphabet)
        self.histogram = {s: Counter() for s in self.alphabet}   # state -> duration -> runs
        self.censored = []                                       # (state, duration so far)
        self.jumps = TransitionCounts(self.alphabet, 1)          # between distinct runs
        self._state = _NO_STATE                                   # None is a legal symbol
        self._length = self._entered = self._last_time = None
        self._timed = None

    @classmethod
    def from_sequence(cls, symbols, alphabet, times=None):
        out = cls(alphabet)
        if times is None:
            for s in symbols:
                out.update(s)
        else:
            symbols, times = list(symbols), list(times)
            if len(symbols) != len(times):
                raise ValueError("symbols and times must have the same length")
            for s, t in zip(symbols, times):
                out.update(s, t)
        out.close()
        return out

    def update(self, symbol, time=None):
        if symbol not in self.histogram:
            raise ValueError(f"symbol {symbol!r} is not in the declared alphabet")
        if time is not None:
            require_int(time, "time")
            if self._last_time is not None and time < self._last_time:
                raise ValueError("times must be non-decreasing")
        if self._timed is not None and (time is not None) != self._timed:
            raise ValueError("give a time for every observation or for none")
        self._timed = time is not None
        if self._state is _NO_STATE:
            self._state, self._length, self._entered = symbol, 1, time
            self.jumps.update(symbol)
        elif symbol == self._state:
            self._length += 1
        else:
            duration = self._length if time is None else time - self._entered
            self.histogram[self._state][duration] += 1
            self.jumps.update(symbol)
            self._state, self._length, self._entered = symbol, 1, time
        self._last_time = time

    def close(self):
        """End the stream: the open run is censored. Also use at a break."""
        if self._state is not _NO_STATE:
            duration = (self._length if self._entered is None
                        else self._last_time - self._entered)
            self.censored.append((self._state, duration))
        self._state = _NO_STATE
        self._length = self._entered = self._last_time = None
        self.jumps.reset()

    reset = close

    def runs(self, state):
        return sum(self.histogram[state].values())

    def mean(self, state):
        """Exact mean completed holding time of a state."""
        n = self.runs(state)
        if n == 0:
            raise UndefinedError(f"no completed run of {state!r}")
        return Rational(sum(d * c for d, c in self.histogram[state].items()), n)

    def survival(self, state, duration):
        """Fraction of completed runs lasting at least ``duration``."""
        require_int(duration, "duration")
        n = self.runs(state)
        if n == 0:
            raise UndefinedError(f"no completed run of {state!r}")
        return Rational(sum(c for d, c in self.histogram[state].items() if d >= duration), n)


# -- graph operators ----------------------------------------------------------

def gradient(f):
    """Oriented edge differences f(k+1) - f(k) on a path graph."""
    for x in f:
        if not isinstance(x, Rational):
            require_int(x, "vertex value")
    return _calculus.difference(f)


def ladder_laplacian(n, weights=None):
    """L = B'WB for the path graph on n price states, as an integer (or
    Rational) matrix. ``weights`` are the n-1 edge weights, default 1. With
    unit weights an interior row is (-1, 2, -1); the two ends have degree 1
    (free boundary)."""
    _positive(n, "n")
    weights = [1] * (n - 1) if weights is None else list(weights)
    if len(weights) != n - 1:
        raise ValueError("one weight per edge: n - 1 of them")
    return weighted_laplacian(n, {(k, k + 1): w for k, w in enumerate(weights)})


def weighted_laplacian(n, edges):
    """Laplacian of an undirected graph from {(i, j): weight}."""
    _positive(n, "n")
    for (i, j), w in edges.items():
        require_int(i, "vertex")
        require_int(j, "vertex")
        if not isinstance(w, Rational):
            require_int(w, "edge weight")
        if not (0 <= i < n and 0 <= j < n) or i == j:
            raise ValueError("edges join two distinct vertices in range")
        if w < 0:
            raise ValueError("edge weights must be non-negative")
    if all(type(w) is int for w in edges.values()):
        g = _graph.Graph(range(n), [(i, j, w) for (i, j), w in edges.items() if w], directed=False)
        return [[x.numerator for x in row] for row in _graph.laplacian(g)]
    # Rational weights: accumulate entry by entry, so an entry no Rational
    # edge touches stays an int
    lap = [[0] * n for _ in range(n)]
    for (i, j), w in edges.items():
        lap[i][i] += w
        lap[j][j] += w
        lap[i][j] -= w
        lap[j][i] -= w
    return lap


def transition_graph(counts):
    """The learned graph: undirected weights M_ij + M_ji between distinct
    states of first-order counts. Distinct from the rule-given ladder graph."""
    if not isinstance(counts, TransitionCounts) or counts.order != 1:
        raise StrictTypeError("transition_graph expects first-order TransitionCounts")
    states = counts.alphabet
    edges = {}
    for i, a in enumerate(states):
        for j in range(i + 1, len(states)):
            w = counts.count(a, states[j]) + counts.count(states[j], a)
            if w:
                edges[(i, j)] = w
    return weighted_laplacian(len(states), edges)


def apply_matrix(matrix, f):
    if any(len(row) != len(f) for row in matrix):
        raise ValueError("matrix and vector sizes differ")
    f = list(f)
    if semiring_for(f, *matrix) is _semiring.INTEGER:
        return linalg.matvec(matrix, f, _semiring.INTEGER)
    # mixed int / Rational entries: each output keeps the type of its own terms
    return [sum(a * x for a, x in zip(row, f) if a) for row in matrix]


def dirichlet_energy(lap, f):
    """f'Lf = sum over edges of w (f_i - f_j)^2: exact roughness of f."""
    return sum(a * b for a, b in zip(f, apply_matrix(lap, f)))


def polynomial_filter(lap, coefficients, f):
    """(c0 I + c1 L + c2 L^2 + ...) f by Horner's rule: multiscale graph
    features with no eigendecomposition. Integer in, integer out."""
    coefficients = list(coefficients)
    if not coefficients:
        raise ValueError("need at least one coefficient")
    out = [coefficients[-1] * x for x in f]
    for c in reversed(coefficients[:-1]):
        out = [c * x + y for x, y in zip(f, apply_matrix(lap, out))]
    return out


def walk_counts(adjacency, length):
    """A^length: entry (i, j) counts walks of that length from i to j. The
    power is taken in the foundation's counting semiring."""
    require_int(length, "length")
    if length < 0:
        raise ValueError("length must be non-negative")
    adjacency = [list(row) for row in adjacency]
    n = len(adjacency)
    for row in adjacency:
        if len(row) != n:
            raise ValueError("adjacency matrix must be square")
        for x in row:
            require_int(x, "adjacency entry")
    return linalg.matpow(adjacency, length, _semiring.COUNTING)


# -- path words ---------------------------------------------------------------

def word_counts(symbols, length):
    """Counts of CONSECUTIVE words of the given length."""
    _positive(length, "length")
    symbols = list(symbols)
    return Counter(tuple(symbols[i:i + length]) for i in range(len(symbols) - length + 1))


class SubsequenceCounter:
    """Counts of ORDERED, not necessarily consecutive, motifs up to ``depth``.

    ``counts[w]`` is the number of index tuples i1 < i2 < ... with the stream
    spelling w. On a new symbol s, C(prefix + s) += C(prefix), longest
    prefixes first so that a symbol is never used twice in one motif.
    Storage is sparse: only motifs that occur are held.
    """

    def __init__(self, alphabet, depth):
        self.alphabet = _alphabet(alphabet)
        self.depth = _positive(depth, "depth")
        self.counts = Counter()
        self.length = 0

    @classmethod
    def from_sequence(cls, symbols, alphabet, depth):
        out = cls(alphabet, depth)
        for s in symbols:
            out.update(s)
        return out

    def update(self, symbol):
        if symbol not in self.alphabet:
            raise ValueError(f"symbol {symbol!r} is not in the declared alphabet")
        for prefix in sorted((w for w in self.counts if len(w) < self.depth), key=len, reverse=True):
            self.counts[prefix + (symbol,)] += self.counts[prefix]
        self.counts[(symbol,)] += 1
        self.length += 1

    def count(self, word):
        word = tuple(word)
        if not word or len(word) > self.depth:
            raise ValueError(f"motif length must be between 1 and {self.depth}")
        return self.counts[word]
