"""Intraday trade ticks as exact integer paths (research adapter; needs numpy).

Prices are read from their decimal strings straight into integers in units of
1/10000 of a dollar, so nothing passes through a float. Three coordinates are
kept for every session:

  money   the print price in 1/10000 dollars: defined for every print
  tick    the index on the quoting ladder (one cent from one dollar, 1/10000
          below), resolved through the rules registry: defined only for
          prints that sit on the ladder. Sub-penny prints (price improvement,
          midpoint executions) are not ladder states and are counted, not
          rounded
  time    whole seconds, as Bloomberg reports them; the order of prints
          within a second is the order of the tape

A print is eligible to form the path if none of its condition codes marks it
as not setting the last sale (odd lots, average-price, derivatively priced,
contingent, extended-hours and cash-settled prints): the same list the
intraday app uses for arrival prices.
"""

import glob
import os
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from .rational import Rational
from .registry import RulesRegistry, decimal_ladder

QUANTUM = Rational(1, 10000)
NOT_LAST_SALE = frozenset({"OL", "AP", "4", "7", "V", "FT", "CS"})
US_EQUITY = "US equity, sub-penny rule"
REGULAR_CLOSE = "16:00"
# Sessions that close early (New York time). Extend this with the exchange
# calendar when the sample is extended: a day missing from it is treated as a
# full session.
EARLY_CLOSES = {"2026-11-27": "13:00", "2026-12-24": "13:00"}


def session_bounds(day):
    """(open, close) of the regular session as epoch seconds; the close is exclusive."""
    stamp = lambda clock: int(pd.Timestamp(f"{day} {clock}", tz="America/New_York").timestamp())
    return stamp("09:30"), stamp(EARLY_CLOSES.get(day, REGULAR_CLOSE))


def us_equity_registry(effective_from):
    """The quoting ladder used for the sample: one cent at and above one
    dollar, 1/10000 below. Registered from ``effective_from`` (the start of
    the data being analysed); it is not a statement about earlier history."""
    registry = RulesRegistry()
    registry.add(US_EQUITY, effective_from,
                 decimal_ladder("us-cent-1", "USD", QUANTUM, [("0", "0.0001"), ("1", "0.01")]),
                 lot_size=100)
    return registry


class Session(NamedTuple):
    ticker: str
    day: str
    time: np.ndarray        # int64 seconds since the epoch (UTC), eligible prints
    units: np.ndarray       # int64 price in 1/10000 dollars, eligible prints
    size: np.ndarray        # int64 shares
    on_ladder: np.ndarray   # bool: the print is a state of the quoting ladder
    prints: int             # all prints in the file inside the regular session
    eligible: int           # of those, prints eligible to set the last sale
    open_time: int          # 09:30 New York as epoch seconds
    close_time: int = 0     # end of the regular session (exclusive); earlier on half days


def _units(prices):
    """Decimal strings with exactly four places -> int64 units, no floats."""
    if not prices.str.fullmatch(r"\d+\.\d{4}").all():
        raise ValueError("prices must be decimal strings with four places")
    return prices.str.replace(".", "", regex=False).astype(np.int64).to_numpy()


def session_files(data_dir):
    """{(ticker, day): path} of the trade files in a directory."""
    out = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "trades_*.csv.gz"))):
        m = re.fullmatch(r"trades_(.+)_(\d{4}-\d{2}-\d{2})\.csv\.gz", os.path.basename(path))
        if m:
            out[m.group(1), m.group(2)] = path
    return out


def load_session(path, ticker, day, registry=None):
    df = pd.read_csv(path, dtype={"time": np.int64, "price": str, "size": np.int64, "cond": str},
                     keep_default_na=False)
    codes = df["cond"].str.split()
    eligible = ~codes.map(lambda c: bool(NOT_LAST_SALE.intersection(c))).to_numpy()
    units = _units(df["price"])
    time = df["time"].to_numpy()
    if (np.diff(time) < 0).any():
        raise ValueError(f"{path}: tick times go backwards")
    registry = registry or us_equity_registry(day)
    ladder = registry.lookup(US_EQUITY, day).ladder
    # ladder membership from the band table, vectorised: (units - start) % step == 0
    starts = np.array([s for s, _ in ladder.bands], dtype=np.int64)
    steps = np.array([w for _, w in ladder.bands], dtype=np.int64)
    band = np.searchsorted(starts, units, side="right") - 1
    on = (band >= 0) & ((units - starts[np.maximum(band, 0)]) % steps[np.maximum(band, 0)] == 0)
    open_time, close_time = session_bounds(day)
    inside = (time >= open_time) & (time < close_time)     # late reports after an early close are dropped
    keep = eligible & inside
    return Session(ticker, day, time[keep], units[keep], df["size"].to_numpy()[keep], on[keep],
                   int(inside.sum()), int(keep.sum()), open_time, close_time)


def tick_path(session, registry=None):
    """(time, tick index) of the on-ladder eligible prints. Indices come from
    the registry's ladder for that day, so they are comparable within the
    session only."""
    registry = registry or us_equity_registry(session.day)
    ladder = registry.lookup(US_EQUITY, session.day).ladder
    units = session.units[session.on_ladder]
    starts = np.array([s for s, _ in ladder.bands], dtype=np.int64)
    steps = np.array([w for _, w in ladder.bands], dtype=np.int64)
    prefix = np.array(ladder._prefix, dtype=np.int64)
    band = np.searchsorted(starts, units, side="right") - 1
    index = ladder.base_index + prefix[band] + (units - starts[band]) // steps[band]
    return session.time[session.on_ladder], index


def load_quotes(path, day=None):
    """One-minute closing bid and ask in 1/10000 dollars: (time, bid, ask).
    With ``day``, only bars inside that day's regular session."""
    df = pd.read_csv(path, dtype={"time": np.int64, "bid": str, "ask": str})
    time, bid, ask = df["time"].to_numpy(), _units(df["bid"]), _units(df["ask"])
    if day is not None:
        open_time, close_time = session_bounds(day)
        inside = (time >= open_time) & (time < close_time)
        time, bid, ask = time[inside], bid[inside], ask[inside]
    return time, bid, ask


def last_in_bars(time, values, start, seconds, count):
    """The last value at or before the end of each of ``count`` bars of
    ``seconds`` from ``start``; bars with no print so far repeat the previous
    value (the first is the first print). Returns ``count + 1`` values: the
    value at ``start`` (first print) and at each bar end."""
    edges = start + seconds * np.arange(count + 1)
    idx = np.searchsorted(time, edges, side="right") - 1
    idx[0] = max(idx[0], 0)
    idx = np.maximum(idx, 0)
    return values[idx]
