"""Exact corporate-action-adjusted daily returns from raw closes.

Inputs are the CSVs written by ``tools/fetch_daily.R``: unadjusted closes (as
decimal strings), the splits and cash dividends reported for each instrument,
and Bloomberg's own adjusted closes, used only to validate.

The adjusted gross return over day t is

    G_t = s_t * P_t / (P_{t-1} - D_t)

with P the unadjusted close, s_t the split factor effective on t (else 1) and
D_t the cash dividend going ex on t (else 0), per pre-split share. This is the
multiplicative convention Bloomberg uses for its adjusted series: prior prices
are scaled by (1 - D/P_{t-1}) / s. Every G_t is an exact rational.

Reported dividend amounts are restated for later splits, so the amount actually
paid is recovered by multiplying by every split factor after the ex-date.
"""

import csv
from collections import defaultdict
from typing import NamedTuple

from .rational import Rational

QUANTUM = Rational(1, 10000)
CASH_TYPES = {"Regular Cash", "Special Cash"}
SPLIT_TYPES = {"Stock Split"}
# announcements about the dividend policy, not price events
NON_EVENT_TYPES = {"Discontinued", "Omitted"}


class Series(NamedTuple):
    ticker: str
    dates: list           # ISO date strings, ascending
    units: list           # unadjusted close in QUANTUM units (int)
    gross: list           # exact adjusted gross return G_t for dates[1:]
    split: list           # split factor s_t for dates[1:] (Rational, usually 1)
    dividend: list        # cash dividend D_t for dates[1:] (Rational, usually 0)
    action_dates: list    # dates in the window carrying a split or dividend
    unhandled: list       # (date, type) actions in the window not modelled


def _read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_unadjusted(path):
    """ticker -> (dates, integer units), dates ascending."""
    out = defaultdict(list)
    for row in _read(path):
        units = Rational.from_decimal_str(row["close"]) / QUANTUM
        if not units.is_integer() or units <= 0:
            raise ValueError(f"bad close for {row['ticker']} {row['date']}: {row['close']}")
        out[row["ticker"]].append((row["date"], units.num))
    result = {}
    for ticker, rows in out.items():
        rows.sort()
        dates = [d for d, _ in rows]
        if len(set(dates)) != len(dates):
            raise ValueError(f"duplicate dates for {ticker}")
        result[ticker] = (dates, [u for _, u in rows])
    return result


def load_adjusted(path):
    """ticker -> {date: float adjusted close}. Validation only; never enters
    the exact pipeline."""
    out = defaultdict(dict)
    for row in _read(path):
        out[row["ticker"]][row["date"]] = float(row["close"])
    return out


def load_actions(path):
    """ticker -> list of (ex_date, type, Rational amount)."""
    out = defaultdict(list)
    for row in _read(path):
        typ = row["type"]
        if typ in SPLIT_TYPES or typ in CASH_TYPES:
            amount = Rational.from_decimal_str(row["amount"])
            if amount <= 0:
                raise ValueError(f"non-positive {typ} amount for {row['ticker']} {row['ex_date']}")
        else:
            amount = None  # not modelled; reported as unhandled if in the window
        out[row["ticker"]].append((row["ex_date"], typ, amount))
    return out


def build_series(ticker, dates, units, actions):
    """Exact adjusted gross returns for one instrument."""
    first, last = dates[0], dates[-1]
    all_splits = [(d, amt) for d, typ, amt in actions if typ in SPLIT_TYPES]
    splits, dividends, unhandled = {}, {}, []
    for ex_date, typ, amount in actions:
        if not (first < ex_date <= last):
            continue
        if typ in SPLIT_TYPES:
            splits[ex_date] = splits.get(ex_date, Rational(1)) * amount
        elif typ in CASH_TYPES:
            paid = amount
            for split_date, factor in all_splits:
                if split_date > ex_date:
                    paid = paid * factor
            dividends[ex_date] = dividends.get(ex_date, Rational(0)) + paid
        elif typ not in NON_EVENT_TYPES:
            unhandled.append((ex_date, typ))
    known = set(dates)
    for ex_date in list(splits) + list(dividends):
        if ex_date not in known:
            unhandled.append((ex_date, "ex-date is not a trading day in the series"))
    gross, split, dividend = [], [], []
    for i in range(1, len(dates)):
        prev = QUANTUM * units[i - 1]
        cur = QUANTUM * units[i]
        s = splits.get(dates[i], Rational(1))
        d = dividends.get(dates[i], Rational(0))
        gross.append(s * cur / (prev - d))
        split.append(s)
        dividend.append(d)
    action_dates = sorted(set(splits) | set(dividends))
    return Series(ticker, dates, units, gross, split, dividend, action_dates, sorted(unhandled))


def validate(series, adjusted, adj_resolution=0.0005):
    """Days on which the exact return disagrees with Bloomberg's adjusted
    series by more than that series' own rounding allows.

    Bloomberg's adjusted closes carry three decimals, so each is within
    ``adj_resolution`` of its true value; the tolerance on the ratio follows.
    Returns a list of (date, exact_return_as_float, bloomberg_ratio).
    """
    bad = []
    for i, g in enumerate(series.gross, start=1):
        a0 = adjusted.get(series.dates[i - 1])
        a1 = adjusted.get(series.dates[i])
        if a0 is None or a1 is None:
            bad.append((series.dates[i], g.to_float(), None))
            continue
        ratio = a1 / a0
        tol = adj_resolution * (1.0 + ratio) / a0 * 1.5 + 1e-9
        if abs(g.to_float() - ratio) > tol:
            bad.append((series.dates[i], g.to_float(), ratio))
    return bad


def load_universe(data_dir):
    """All instruments, plus validation failures per ticker."""
    unadjusted = load_unadjusted(f"{data_dir}/unadjusted.csv")
    adjusted = load_adjusted(f"{data_dir}/adjusted.csv")
    actions = load_actions(f"{data_dir}/actions.csv")
    universe, failures = {}, {}
    for ticker in sorted(unadjusted):
        dates, units = unadjusted[ticker]
        s = build_series(ticker, dates, units, actions.get(ticker, []))
        universe[ticker] = s
        bad = validate(s, adjusted.get(ticker, {}))
        if bad or s.unhandled:
            failures[ticker] = (bad, s.unhandled)
    return universe, failures
