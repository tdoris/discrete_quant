"""Price ladders: the rule-defined set of valid order prices.

A ladder version is an ordered table of bands ``(start, step)`` in integer
quantum units. Band ``i`` holds the states ``start_i + j*step_i`` that are
below ``start_{i+1}``; the last band runs to ``max_units`` (or is unbounded).
A boundary price belongs to the upper band. It need not lie on the lower
band's grid: bands ``[(1, 2), (6, 3)]`` give 1, 3, 5, 6, 9, ..., where the
edge from 5 to 6 is simply shorter than its neighbours.

Encode/decode use bisection over the band table and prefix tick counts, so the
ladder is never materialised. A tick index is a coordinate local to one ladder
version: combining states from different versions raises. A ``Ladder`` is
immutable; a rule change is a new version.

Effective-dating and the rules registry are not modelled here; a ``Ladder`` is
one already-resolved version.
"""

from bisect import bisect_right

from .errors import LadderVersionError, OffLadderError, StrictTypeError, UnitMismatchError
from .money import Money
from .rational import Rational
from .strict import require_int


class Ladder:
    __slots__ = ("_version", "_quantum", "_currency", "_bands", "_base_index",
                 "_max_units", "_starts", "_steps", "_prefix")

    def __init__(self, version, quantum, currency, bands, base_index=0, max_units=None):
        if not isinstance(version, str) or not version:
            raise ValueError("version must be a non-empty str")
        if not isinstance(quantum, Rational) or quantum <= 0:
            raise ValueError("quantum must be a positive Rational")
        if not isinstance(currency, str) or not currency:
            raise ValueError("currency must be a non-empty str")
        require_int(base_index, "base_index")
        bands = tuple((require_int(s, "band start"), require_int(w, "band step")) for s, w in bands)
        if not bands:
            raise ValueError("a ladder needs at least one band")
        prefix = [0]
        for i, (start, step) in enumerate(bands):
            if step <= 0:
                raise ValueError(f"band {i}: step must be positive")
            if i + 1 < len(bands):
                span = bands[i + 1][0] - start
                if span <= 0:
                    raise ValueError(f"band {i + 1}: starts must be strictly increasing")
                prefix.append(prefix[-1] + -(-span // step))  # states below the next start
        if max_units is not None:
            require_int(max_units, "max_units")
            last_start, last_step = bands[-1]
            if max_units < last_start or (max_units - last_start) % last_step:
                raise ValueError("max_units must be a valid state of the last band")
        self._version = version
        self._quantum = quantum
        self._currency = currency
        self._bands = bands
        self._base_index = base_index
        self._max_units = max_units
        self._starts = tuple(s for s, _ in bands)
        self._steps = tuple(w for _, w in bands)
        self._prefix = tuple(prefix)

    version = property(lambda self: self._version)
    quantum = property(lambda self: self._quantum)
    currency = property(lambda self: self._currency)
    bands = property(lambda self: self._bands)
    base_index = property(lambda self: self._base_index)
    max_units = property(lambda self: self._max_units)

    def _key(self):
        return (self._version, self._quantum, self._currency, self._bands,
                self._base_index, self._max_units)

    def __eq__(self, other):
        if not isinstance(other, Ladder):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        return f"Ladder({self._version!r}, {len(self._bands)} bands)"

    @property
    def min_index(self):
        return self._base_index

    @property
    def max_index(self):
        return None if self._max_units is None else self.encode_units(self._max_units)

    def encode_units(self, units):
        """Tick index of a price in quantum units; raises if off the ladder."""
        require_int(units, "units")
        if units < self._starts[0] or (self._max_units is not None and units > self._max_units):
            raise OffLadderError(f"{units} is outside ladder {self._version}")
        i = bisect_right(self._starts, units) - 1
        offset, rem = divmod(units - self._starts[i], self._steps[i])
        if rem:
            raise OffLadderError(f"{units} is not a valid price on ladder {self._version}")
        return self._base_index + self._prefix[i] + offset

    def decode_index(self, index):
        """Price in quantum units of a tick index; raises if out of range."""
        require_int(index, "index")
        j = index - self._base_index
        if j < 0:
            raise OffLadderError(f"tick {index} is below ladder {self._version}")
        i = bisect_right(self._prefix, j) - 1
        units = self._starts[i] + (j - self._prefix[i]) * self._steps[i]
        if self._max_units is not None and units > self._max_units:
            raise OffLadderError(f"tick {index} is above ladder {self._version}")
        return units

    def encode(self, price):
        if not isinstance(price, Money):
            raise StrictTypeError("encode expects Money")
        if price.currency != self._currency or price.quantum != self._quantum:
            raise UnitMismatchError(
                f"price {price!r} does not match ladder {self._currency}@{self._quantum}"
            )
        return TickState(self, self.encode_units(price.units))

    def decode(self, state):
        if not isinstance(state, TickState):
            raise StrictTypeError("decode expects a TickState")
        if state.ladder != self:
            raise LadderVersionError("state belongs to a different ladder version")
        return Money(self.decode_index(state.index), self._quantum, self._currency)


class TickState:
    """A valid price state: a tick index on one specific ladder version."""

    __slots__ = ("_ladder", "_index")

    def __init__(self, ladder, index):
        if not isinstance(ladder, Ladder):
            raise StrictTypeError("ladder must be a Ladder")
        ladder.decode_index(index)  # validates type and range
        self._ladder = ladder
        self._index = index

    @property
    def ladder(self):
        return self._ladder

    @property
    def index(self):
        return self._index

    @property
    def price(self):
        return self._ladder.decode(self)

    def shift(self, ticks):
        require_int(ticks, "ticks")
        return TickState(self._ladder, self._index + ticks)

    def _check(self, other):
        if not isinstance(other, TickState):
            raise StrictTypeError(f"expected TickState, got {type(other).__name__}")
        if other._ladder != self._ladder:
            raise LadderVersionError(
                f"tick states on {self._ladder.version!r} and {other._ladder.version!r} "
                "are not comparable"
            )

    def __sub__(self, other):
        """Signed tick displacement (an int). Same ladder version only."""
        self._check(other)
        return self._index - other._index

    def __eq__(self, other):
        if not isinstance(other, TickState):
            return NotImplemented
        return self._ladder == other._ladder and self._index == other._index

    def __hash__(self):
        return hash((self._ladder, self._index))

    def __lt__(self, other):
        self._check(other)
        return self._index < other._index

    def __le__(self, other):
        self._check(other)
        return self._index <= other._index

    def __gt__(self, other):
        self._check(other)
        return self._index > other._index

    def __ge__(self, other):
        self._check(other)
        return self._index >= other._index

    def __repr__(self):
        return f"TickState({self._ladder.version!r}, {self._index})"


def _tick_state(x):
    if not isinstance(x, TickState):
        raise StrictTypeError(f"expected TickState, got {type(x).__name__}")
    return x


def encode_price(price, rules):
    if not isinstance(rules, Ladder):
        raise StrictTypeError("rules must be a Ladder")
    return rules.encode(price)


def decode_price(state):
    return _tick_state(state).price


def tick_distance(a, b):
    """d_t = |j - i|."""
    return abs(_tick_state(b) - _tick_state(a))


def monetary_distance(a, b):
    """d_m = |P(j) - P(i)| as Money."""
    _tick_state(a)._check(_tick_state(b))
    return abs(b.price - a.price)
