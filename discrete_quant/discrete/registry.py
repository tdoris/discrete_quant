"""Effective-dated rules registry.

A ``Ladder`` is one resolved version of the price rules. The registry says
which version applied to a key (an instrument, or a venue and price-rule
class) on a given date, together with the lot size and rounding convention,
and keeps the corporate actions that restate prices. It is the only place a
date is turned into a ladder.

A tick index is local to one ladder version, so a path must never run across
a rule change. ``segments`` cuts a dated price stream at every change of
version; each piece can then be handed to the path and clock operators.

Dates are ISO strings (YYYY-MM-DD). A rule set applies from its
``effective_from`` date inclusive until the next one for the same key starts.
``version`` is a digest of the whole content, for run manifests.
"""

import hashlib
from bisect import bisect_right
from datetime import date as _date
from typing import NamedTuple

from .errors import StrictTypeError, UndefinedError, UnitMismatchError
from .ladder import Ladder
from .money import Money
from .rational import Rational
from .strict import require_int

ROUNDING = ("half_even", "down", "up", "reject")


def _iso(day, name="date"):
    if not isinstance(day, str):
        raise StrictTypeError(f"{name} must be an ISO date string")
    try:
        if _date.fromisoformat(day).isoformat() != day:
            raise ValueError
    except ValueError:
        raise ValueError(f"{name} must be YYYY-MM-DD, got {day!r}") from None
    return day


class RuleSet(NamedTuple):
    key: object
    effective_from: str
    effective_to: object     # first date the NEXT rule set applies, or None if open-ended
    ladder: Ladder
    lot_size: int
    rounding: str            # what to do with a price that is not on the ladder


class CorporateAction(NamedTuple):
    instrument: object
    ex_date: str
    kind: str                # e.g. "split", "cash_dividend", "vendor_factor"
    value: Rational


class RulesRegistry:
    def __init__(self):
        self._rules = {}      # key -> sorted list of (effective_from, ladder, lot_size, rounding)
        self._actions = {}    # instrument -> sorted list of CorporateAction

    # -- rules ----------------------------------------------------------------

    def add(self, key, effective_from, ladder, lot_size=1, rounding="reject"):
        _iso(effective_from, "effective_from")
        if not isinstance(ladder, Ladder):
            raise StrictTypeError("ladder must be a Ladder")
        require_int(lot_size, "lot_size")
        if lot_size <= 0:
            raise ValueError("lot_size must be positive")
        if rounding not in ROUNDING:
            raise ValueError(f"rounding must be one of {ROUNDING}")
        entries = self._rules.setdefault(key, [])
        if any(e[0] == effective_from for e in entries):
            raise ValueError(f"{key!r} already has rules effective {effective_from}")
        if any(e[1].version == ladder.version and e[1] != ladder for e in entries):
            raise ValueError(f"ladder version {ladder.version!r} is already used for different rules")
        entries.append((effective_from, ladder, lot_size, rounding))
        entries.sort(key=lambda e: e[0])
        for a, b in zip(entries, entries[1:]):
            if a[1].currency != b[1].currency:
                entries.remove((effective_from, ladder, lot_size, rounding))
                raise ValueError("a change of currency is a new key, not a new rule version")

    def keys(self):
        return list(self._rules)

    def lookup(self, key, day):
        """The rule set in force for ``key`` on ``day``."""
        _iso(day)
        entries = self._rules.get(key)
        if not entries:
            raise UndefinedError(f"no rules registered for {key!r}")
        i = bisect_right([e[0] for e in entries], day) - 1
        if i < 0:
            raise UndefinedError(f"{key!r} has no rules before {entries[0][0]}; asked for {day}")
        start, ladder, lot, rounding = entries[i]
        end = entries[i + 1][0] if i + 1 < len(entries) else None
        return RuleSet(key, start, end, ladder, lot, rounding)

    def history(self, key):
        entries = self._rules.get(key, [])
        return [self.lookup(key, e[0]) for e in entries]

    def encode(self, key, day, price):
        """A dated ``Money`` price as a ``TickState`` under the rules of that day.

        A price off the ladder is handled by the rule set's rounding
        convention; "reject" (the default) raises ``OffLadderError``.
        """
        rules = self.lookup(key, day)
        if not isinstance(price, Money):
            raise StrictTypeError("price must be Money")
        ladder = rules.ladder
        if rules.rounding == "reject":
            return ladder.encode(price)
        if price.currency != ladder.currency:
            raise UnitMismatchError(
                f"price is in {price.currency}, the ladder for {key!r} in {ladder.currency}")
        # the price in ladder quanta, exactly: it need not be a whole number of them
        target = price.value / ladder.quantum
        return ladder.encode(Money(_snap(ladder, target, rules.rounding), ladder.quantum,
                                   ladder.currency))

    def segments(self, key, observations):
        """Cut dated observations ``(day, price)`` into runs under one rule
        set. Yields ``(RuleSet, [(day, TickState), ...])``; days must be
        non-decreasing. No run spans a rule change of any kind: a new ladder,
        lot size or rounding convention each start a new run, so the RuleSet
        yielded describes every observation in its run."""
        current, run, last_day = None, [], None
        for day, price in observations:
            if last_day is not None and day < last_day:
                raise ValueError("observations must be in date order")
            last_day = day
            rules = self.lookup(key, day)
            if current is not None and rules != current:
                yield current, run
                run = []
            current = rules
            run.append((day, self.encode(key, day, price)))
        if run:
            yield current, run

    # -- corporate actions ----------------------------------------------------

    def add_action(self, instrument, ex_date, kind, value):
        _iso(ex_date, "ex_date")
        if not isinstance(kind, str) or not kind:
            raise ValueError("kind must be a non-empty str")
        if not isinstance(value, Rational):
            raise StrictTypeError("action value must be a Rational")
        entries = self._actions.setdefault(instrument, [])
        entries.append(CorporateAction(instrument, ex_date, kind, value))
        entries.sort(key=lambda a: (a.ex_date, a.kind, a.value.num, a.value.den))

    def actions(self, instrument, start=None, end=None):
        """Actions with start <= ex_date <= end (either bound may be None)."""
        return [a for a in self._actions.get(instrument, [])
                if (start is None or a.ex_date >= start) and (end is None or a.ex_date <= end)]

    # -- identity -------------------------------------------------------------

    @property
    def version(self):
        """A digest of every rule and action: two registries with the same
        content have the same version whatever order they were filled in."""
        lines = []
        for key in sorted(self._rules, key=repr):
            for start, ladder, lot, rounding in self._rules[key]:
                lines.append(f"rule|{key!r}|{start}|{ladder._key()!r}|{lot}|{rounding}")
        for inst in sorted(self._actions, key=repr):
            for a in self._actions[inst]:
                lines.append(f"action|{inst!r}|{a.ex_date}|{a.kind}|{a.value.num}/{a.value.den}")
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def snap_units(ladder, units, rounding):
    """The ladder state nearest ``units`` under a rounding convention."""
    require_int(units, "units")
    return _snap(ladder, Rational(units), rounding)


def _snap(ladder, value, rounding):
    """The ladder state for an exact price ``value`` (a Rational number of
    ladder quanta). Only the neighbours the convention needs are looked up,
    so rounding down works at the top of a bounded ladder."""
    if rounding not in ("down", "up", "half_even"):
        raise ValueError(f"unknown rounding {rounding!r}")
    top = ladder.max_units
    if top is not None and value > top:
        if rounding == "down":
            return top
        raise UndefinedError("price is above the last ladder state")
    index = _floor_index(ladder, value.floor())
    below = ladder.decode_index(index)
    if value == below:
        return below
    if rounding == "down":
        return below
    if top is not None and below == top:
        raise UndefinedError("price is above the last ladder state")
    above = ladder.decode_index(index + 1)
    if rounding == "up":
        return above
    lo, hi = value - below, above - value
    if lo != hi:
        return below if lo < hi else above
    return below if index % 2 == 0 else above


def _floor_index(ladder, units):
    """Index of the greatest ladder state at or below ``units``."""
    starts = [s for s, _ in ladder.bands]
    if units < starts[0]:
        raise UndefinedError("price is below the first ladder state")
    i = bisect_right(starts, units) - 1
    start, step = ladder.bands[i]
    state = start + ((units - start) // step) * step
    if i + 1 < len(starts) and state >= starts[i + 1]:
        state = starts[i + 1]
    return ladder.encode_units(state)


def decimal_ladder(version, currency, quantum, bands):
    """A ladder from human-readable bands ``[(from_price, tick_size), ...]`` of
    decimal strings, e.g. ``[("0", "0.0001"), ("1", "0.01")]`` on a 1/10000
    quantum: sub-dollar prices in hundredths of a cent, a cent from one dollar."""
    def units(text):
        value = Rational.from_decimal_str(text) / quantum
        if value.den != 1:
            raise ValueError(f"{text} is not a whole number of quanta")
        return value.num
    table = [(units(start), units(step)) for start, step in bands]
    first = table[0][0] if table[0][0] > 0 else table[0][1]
    table[0] = (first, table[0][1])
    return Ladder(version, quantum, currency, table, base_index=first // table[0][1])
