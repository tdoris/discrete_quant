"""Multisets and event streams.

A ``Multiset`` distinguishes membership from multiplicity and can carry an
explicit universe, so that "absent" and "outside the universe" differ.

An ``EventStream`` is an ordered sequence of identified events on an integer
time basis. It keeps the things a plain list loses: the unit of time, event
identity, the difference between "no event" and "observation missing", and
a deterministic replay order for events that share a timestamp.
"""

from dataclasses import dataclass

from ..core import DomainError, StrictTypeError, is_int, require_int


class Multiset:
    __slots__ = ("counts", "universe")

    def __init__(self, items=(), universe=None):
        self.universe = None if universe is None else frozenset(universe)
        self.counts = {}
        pairs = items.items() if isinstance(items, dict) else ((x, 1) for x in items)
        for x, n in pairs:
            require_int(n, "multiplicity")
            if n < 0:
                raise DomainError("multiplicity must be non-negative")
            self._check(x)
            if n:
                self.counts[x] = self.counts.get(x, 0) + n

    def _check(self, x):
        if self.universe is not None and x not in self.universe:
            raise DomainError(f"{x!r} is outside the universe")

    def multiplicity(self, x):
        self._check(x)
        return self.counts.get(x, 0)

    def __contains__(self, x):
        return self.counts.get(x, 0) > 0

    def __len__(self):
        return sum(self.counts.values())

    @property
    def support(self):
        return frozenset(self.counts)

    def _pair(self, other):
        if not isinstance(other, Multiset):
            raise StrictTypeError("expected a Multiset")
        if self.universe != other.universe:
            raise DomainError("multisets over different universes")
        return other

    def __add__(self, other):
        o = self._pair(other)
        keys = set(self.counts) | set(o.counts)
        return Multiset({k: self.counts.get(k, 0) + o.counts.get(k, 0) for k in keys}, self.universe)

    def __sub__(self, other):
        """Truncated difference: multiplicities never go below zero."""
        o = self._pair(other)
        return Multiset({k: max(v - o.counts.get(k, 0), 0) for k, v in self.counts.items()},
                        self.universe)

    def union(self, other):
        o = self._pair(other)
        keys = set(self.counts) | set(o.counts)
        return Multiset({k: max(self.counts.get(k, 0), o.counts.get(k, 0)) for k in keys},
                        self.universe)

    def intersection(self, other):
        o = self._pair(other)
        return Multiset({k: min(v, o.counts.get(k, 0)) for k, v in self.counts.items()},
                        self.universe)

    def issubset(self, other):
        o = self._pair(other)
        return all(v <= o.counts.get(k, 0) for k, v in self.counts.items())

    def __eq__(self, other):
        return (isinstance(other, Multiset) and self.counts == other.counts
                and self.universe == other.universe)

    def __hash__(self):
        return hash((frozenset(self.counts.items()), self.universe))

    def __repr__(self):
        return f"Multiset({self.counts})"


MISSING = type("Missing", (), {"__repr__": lambda self: "MISSING", "__slots__": ()})()


@dataclass(frozen=True)
class Event:
    time: int
    sequence: int
    key: object
    value: object

    @property
    def is_missing(self):
        return self.value is MISSING


class EventStream:
    """Events ordered by (time, sequence). ``unit`` names the time basis,
    for example "ns" or "trading day"; streams with different units do not
    merge."""

    def __init__(self, unit, events=()):
        if not isinstance(unit, str) or not unit:
            raise StrictTypeError("a time unit name is required")
        self.unit = unit
        self._events = []
        self._keys = set()
        for e in events:
            self.append(*e)

    def append(self, time, key, value):
        """Add an event. Times must not go backwards; events at the same
        time keep their arrival order."""
        require_int(time, "time")
        if self._events and time < self._events[-1].time:
            raise DomainError("event time goes backwards")
        if key in self._keys:
            raise DomainError(f"duplicate event key {key!r}")
        self._keys.add(key)
        self._events.append(Event(time, len(self._events), key, value))

    def __len__(self):
        return len(self._events)

    def __iter__(self):
        return iter(self._events)

    def replay(self):
        """Events in their defined order, missing observations included."""
        return list(self._events)

    def observed(self):
        return [e for e in self._events if not e.is_missing]

    def missing(self):
        return [e for e in self._events if e.is_missing]

    def window(self, start, end):
        """Events with start <= time < end."""
        return [e for e in self._events if start <= e.time < end]

    def merge(self, other):
        """Interleave two streams on the same time basis. At equal times the
        events of ``self`` come first."""
        if not isinstance(other, EventStream):
            raise StrictTypeError("expected an EventStream")
        if other.unit != self.unit:
            raise DomainError(f"time bases differ: {self.unit!r} and {other.unit!r}")
        tagged = [(e.time, 0, e.sequence, e) for e in self._events]
        tagged += [(e.time, 1, e.sequence, e) for e in other._events]
        tagged.sort(key=lambda t: t[:3])
        out = EventStream(self.unit)
        for _, _, _, e in tagged:
            out.append(e.time, e.key, e.value)
        return out

    def last_value(self, time):
        """Most recent observed value at or before ``time``, or MISSING."""
        best = MISSING
        for e in self._events:
            if e.time > time:
                break
            if not e.is_missing:
                best = e.value
        return best


__all__ = ["Event", "EventStream", "MISSING", "Multiset", "is_int"]
