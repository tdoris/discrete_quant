"""Path statistics on integer price-state coordinates.

A path is a sequence of integer coordinates k_0, ..., k_n observed on one
coordinate system: tick indices on one ladder version, money in quantum units,
or anchored discrete-log states. With moves d_t = k_t - k_{t-1}:

    total variation       V1 = sum |d_t|
    quadratic variation   V2 = sum d_t^2
    efficiency            E  = |k_n - k_0| / V1            (undefined if V1 = 0)
    reversal rate         R  = reversals among successive non-zero signs
                               / (non-zero moves - 1)       (undefined below 2)

An observed jump is one move of its full size. A path that crosses eight ticks
in one print is not eight one-tick moves, and nothing here interpolates.

These depend on the observation clock and on the coordinate. Quadratic
variation in tick space is not annualised volatility.

``PathStats`` is a sufficient-statistic accumulator: it can be updated one
observation at a time, and two accumulators for consecutive stretches of the
same path can be joined exactly with ``concat``.
"""

from collections import Counter
from math import floor, gcd, log, log1p

from .errors import LadderVersionError, StrictTypeError, UndefinedError
from .ladder import TickState
from .rational import Rational
from .returns import log_bin
from .strict import require_int


def _sign(x):
    return (x > 0) - (x < 0)


class PathStats:
    __slots__ = ("observations", "first", "last", "v1", "v2", "up_moves", "down_moves",
                 "zero_moves", "reversals", "first_sign", "last_sign", "max_jump",
                 "jumps", "peak", "trough", "max_drawdown", "max_runup",
                 "visits", "dwell", "first_time", "last_time")

    def __init__(self):
        self.observations = 0
        self.first = self.last = None
        self.v1 = self.v2 = 0
        self.up_moves = self.down_moves = self.zero_moves = 0
        self.reversals = 0
        self.first_sign = self.last_sign = 0     # of the first / last non-zero move
        self.max_jump = 0
        self.jumps = Counter()                   # signed move -> count (zero moves included)
        self.peak = self.trough = None
        self.max_drawdown = self.max_runup = 0
        self.visits = Counter()                  # coordinate -> observations there
        self.dwell = Counter()                   # coordinate -> time spent there
        self.first_time = self.last_time = None

    @classmethod
    def from_path(cls, coordinates, times=None):
        stats = cls()
        if times is None:
            for k in coordinates:
                stats.update(k)
        else:
            coordinates, times = list(coordinates), list(times)
            if len(coordinates) != len(times):
                raise ValueError("coordinates and times must have the same length")
            for k, t in zip(coordinates, times):
                stats.update(k, t)
        return stats

    def update(self, k, time=None):
        """Add the next observation. ``time`` is an optional integer timestamp
        (non-decreasing); give it for every observation or for none."""
        require_int(k, "coordinate")
        if time is not None:
            require_int(time, "time")
        if self.observations and (time is None) != (self.last_time is None):
            raise ValueError("give a time for every observation or for none")
        if self.observations == 0:
            self.first = self.peak = self.trough = k
            self.first_time = time
        else:
            if time is not None:
                if time < self.last_time:
                    raise ValueError("times must be non-decreasing")
                self.dwell[self.last] += time - self.last_time
            self._move(k - self.last)
            # drawdown / run-up against the extremes seen before this point
            self.max_drawdown = max(self.max_drawdown, self.peak - k)
            self.max_runup = max(self.max_runup, k - self.trough)
            self.peak = max(self.peak, k)
            self.trough = min(self.trough, k)
        self.observations += 1
        self.visits[k] += 1
        self.last = k
        self.last_time = time

    def _move(self, d):
        self.jumps[d] += 1
        s = _sign(d)
        if s == 0:
            self.zero_moves += 1
            return
        self.v1 += abs(d)
        self.v2 += d * d
        self.max_jump = max(self.max_jump, abs(d))
        if s > 0:
            self.up_moves += 1
        else:
            self.down_moves += 1
        if self.last_sign and s != self.last_sign:
            self.reversals += 1
        if not self.first_sign:
            self.first_sign = s
        self.last_sign = s

    def concat(self, later):
        """Join with the statistics of the stretch that immediately follows.

        ``later`` must start at the observation right after this one ends; the
        move across the join is counted here. Exactly equal to having updated
        one accumulator with the whole path.
        """
        if not isinstance(later, PathStats):
            raise StrictTypeError("concat expects PathStats")
        if later.observations == 0:
            return self.copy()
        if self.observations == 0:
            return later.copy()
        if (self.last_time is None) != (later.first_time is None):
            raise ValueError("both stretches must carry times, or neither")
        out = self.copy()
        if later.first_time is not None:
            if later.first_time < out.last_time:
                raise ValueError("the later stretch starts before this one ends")
            out.dwell[out.last] += later.first_time - out.last_time
        out._move(later.first - out.last)
        # reversal between the last non-zero move so far and later's first one
        if later.first_sign:
            if out.last_sign and later.first_sign != out.last_sign:
                out.reversals += 1
            if not out.first_sign:
                out.first_sign = later.first_sign
            out.last_sign = later.last_sign
        out.reversals += later.reversals
        out.v1 += later.v1
        out.v2 += later.v2
        out.up_moves += later.up_moves
        out.down_moves += later.down_moves
        out.zero_moves += later.zero_moves
        out.max_jump = max(out.max_jump, later.max_jump)
        out.jumps.update(later.jumps)
        out.max_drawdown = max(out.max_drawdown, later.max_drawdown, out.peak - later.trough)
        out.max_runup = max(out.max_runup, later.max_runup, later.peak - out.trough)
        out.peak = max(out.peak, later.peak)
        out.trough = min(out.trough, later.trough)
        out.visits.update(later.visits)
        out.dwell.update(later.dwell)
        out.observations += later.observations
        out.last = later.last
        out.last_time = later.last_time
        return out

    def copy(self):
        out = PathStats()
        for name in self.__slots__:
            value = getattr(self, name)
            setattr(out, name, Counter(value) if isinstance(value, Counter) else value)
        return out

    def _key(self):
        return tuple(dict(v) if isinstance(v, Counter) else v
                     for v in (getattr(self, n) for n in self.__slots__))

    def __eq__(self, other):
        if not isinstance(other, PathStats):
            return NotImplemented
        clean = lambda key: tuple({k: c for k, c in v.items() if c} if isinstance(v, dict) else v
                                  for v in key)
        return clean(self._key()) == clean(other._key())

    __hash__ = None

    # -- read-outs ------------------------------------------------------------

    @property
    def moves(self):
        return max(self.observations - 1, 0)

    @property
    def nonzero_moves(self):
        return self.up_moves + self.down_moves

    @property
    def net_displacement(self):
        """Signed k_n - k_0."""
        if self.observations == 0:
            raise UndefinedError("empty path")
        return self.last - self.first

    def efficiency(self):
        """|k_n - k_0| / V1, in [0, 1]. Undefined for a path that never moves."""
        if self.v1 == 0:
            raise UndefinedError("directional efficiency is undefined when V1 = 0")
        return Rational(abs(self.last - self.first), self.v1)

    def reversal_rate(self):
        """Reversals / (non-zero moves - 1), in [0, 1]. Zero moves are skipped:
        up, unchanged, down is one reversal."""
        if self.nonzero_moves < 2:
            raise UndefinedError("reversal rate needs at least two non-zero moves")
        return Rational(self.reversals, self.nonzero_moves - 1)

    def jump_histogram(self):
        """|move| -> count, for non-zero moves."""
        out = Counter()
        for d, c in self.jumps.items():
            if d and c:
                out[abs(d)] += c
        return dict(sorted(out.items()))

    def mean_square_jump(self):
        """V2 / V1: the size-weighted average jump. 1 for a pure one-step path."""
        if self.v1 == 0:
            raise UndefinedError("no non-zero moves")
        return Rational(self.v2, self.v1)


# -- coordinate systems -------------------------------------------------------

def tick_coordinates(states):
    """Tick indices of ``TickState`` observations on ONE ladder version.
    A change of version is a rule event, not a move: split the path there."""
    states = list(states)
    for s in states:
        if not isinstance(s, TickState):
            raise StrictTypeError("tick_coordinates expects TickState observations")
    if states and any(s.ladder != states[0].ladder for s in states):
        raise LadderVersionError("path spans more than one ladder version; split it")
    return [s.index for s in states]


def money_coordinates(states):
    """The same path in money quantum units (edge weights of the ladder)."""
    states = list(states)     # an iterator must survive the validation pass
    tick_coordinates(states)  # same validation
    return [s.price.units for s in states]


def log_coordinates(prices, q):
    """Anchored discrete-log states of positive Rational prices: the state of
    each price relative to the first one on the grid q^k. Differences of these
    telescope exactly (see ``returns.log_state``)."""
    prices = list(prices)
    if not prices:
        return []
    for p in prices:
        if not isinstance(p, Rational) or p <= 0:
            raise StrictTypeError("log_coordinates expects positive Rational prices")
    anchor = prices[0]
    return [log_bin(p / anchor, q) for p in prices]


_POWERS = {}       # (base, exponent) -> base ** exponent, shared between paths


def _power(base, exponent):
    key = (base, exponent)
    value = _POWERS.get(key)
    if value is None:
        if len(_POWERS) > 200000:
            _POWERS.clear()
        value = _POWERS[key] = base ** exponent
    return value


def _at_least(num, den, a, b, k):
    """num / den >= (a / b)^k, in integers."""
    if k >= 0:
        return num * _power(b, k) >= den * _power(a, k)
    return num * _power(a, -k) >= den * _power(b, -k)


def log_coordinates_from_returns(gross, q):
    """Anchored discrete-log states of the path whose successive gross returns
    are ``gross``: ``[0, k_1, k_2, ...]`` with q^k_t <= prod(gross[:t]) < q^(k_t + 1).

    The same values as ``log_coordinates`` of the cumulative products. The
    level is carried as a reduced fraction; a float logarithm proposes the
    state, and exact integer comparisons against cached powers of q accept it
    or move it. The float is only a starting guess: the answer returned is
    the one the integer comparisons certify.
    """
    if not isinstance(q, Rational):
        raise StrictTypeError("the grid ratio must be a Rational")
    if q <= 1:
        raise ValueError("grid ratio q must exceed 1")
    a, b = q.num, q.den
    try:
        log_q = log1p((a - b) / b)  # log(a) - log(b) cancels to zero for q close to 1
    except OverflowError:
        log_q = 0.0
    if not (0.0 < log_q < float("inf")):
        # no usable float proposal for this grid: decide every state directly
        level, levels = Rational(1), [Rational(1)]
        for g in gross:
            if not isinstance(g, Rational) or g <= 0:
                raise StrictTypeError("log_coordinates_from_returns expects positive Rational returns")
            level = level * g
            levels.append(level)
        return log_coordinates(levels, q)
    num, den = 1, 1                 # the level, in lowest terms
    out = [0]
    for g in gross:
        if not isinstance(g, Rational) or g <= 0:
            raise StrictTypeError("log_coordinates_from_returns expects positive Rational returns")
        num, den = num * g.num, den * g.den
        common = gcd(num, den)
        num, den = num // common, den // common
        guess = (log(num) - log(den)) / log_q
        k = floor(guess) if abs(guess) < 2.0 ** 52 else log_bin(Rational(num, den), q)
        while not _at_least(num, den, a, b, k):          # guess too high
            k -= 1
        while _at_least(num, den, a, b, k + 1):          # guess too low
            k += 1
        out.append(k)
    return out
