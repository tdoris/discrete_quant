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
import hashlib
import subprocess
from collections import Counter, defaultdict
from math import isfinite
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


class AdjustedQuote(NamedTuple):
    value: Rational       # the adjusted close exactly as reported
    half_unit: Rational   # half a unit of its last reported decimal


def load_adjusted(path):
    """ticker -> {date: AdjustedQuote}.

    Used only to validate; never enters the return calculation. Bloomberg
    reports adjusted closes to between two and four decimals. Each CSV value
    is a binary float written to 17 significant digits; its shortest decimal
    form is the number Bloomberg reported, and is read exactly. A trailing
    zero is indistinguishable from lower precision, which only ever makes the
    rounding allowance wider.
    """
    out = defaultdict(dict)
    for row in _read(path):
        x = float(row["close"])
        where = f"{row['ticker']} {row['date']}"
        if not isfinite(x) or x <= 0:
            raise ValueError(f"adjusted close for {where} is not a positive number: {row['close']}")
        text = repr(x)
        if "e" in text or "E" in text:
            raise ValueError(f"adjusted close for {where} is out of range: {row['close']}")
        decimals = len(text.split(".")[1]) if not text.endswith(".0") else 0
        out[row["ticker"]][row["date"]] = AdjustedQuote(
            Rational.from_decimal_str(text), Rational(1, 2 * 10**decimals))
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
    for ex_date in set(splits) & set(dividends):
        # whether the dividend is quoted per pre- or post-split share on a
        # shared ex-date is not established; do not guess
        unhandled.append((ex_date, "split and cash dividend on the same ex-date"))
    gross, split, dividend = [], [], []
    for i in range(1, len(dates)):
        prev = QUANTUM * units[i - 1]
        cur = QUANTUM * units[i]
        s = splits.get(dates[i], Rational(1))
        d = dividends.get(dates[i], Rational(0))
        if prev - d <= 0:
            raise ValueError(
                f"{ticker} {dates[i]}: dividend {d} is not below the prior close {prev}; "
                "the multiplicative adjustment is undefined"
            )
        gross.append(s * cur / (prev - d))
        split.append(s)
        dividend.append(d)
    action_dates = sorted(set(splits) | set(dividends))
    return Series(ticker, dates, units, gross, split, dividend, action_dates, sorted(unhandled))


FACTOR_ALLOWANCE = Rational(1, 2 * 10**6)


def validate(series, adjusted, factor_allowance=FACTOR_ALLOWANCE):
    """Days on which the exact return cannot be reconciled with Bloomberg's
    adjusted closes. The comparison is exact (Rationals throughout).

    Each adjusted close a is taken to be correctly rounded at its own reported
    precision, so its unrounded value is within half a unit h of it and the
    adjusted gross return must satisfy

        (a1 - h1) / (a0 + h0)  <=  G  <=  (a1 + h1) / (a0 - h0).

    On the 2022-2026 sample every return on a day without a corporate action
    satisfies this. On 33 of 688 split/dividend dates G lies outside it, by at
    most 4.4e-7 relative: Bloomberg applies an adjustment factor that is
    itself rounded, at about the sixth decimal. So on action dates only, the
    interval is widened by the relative ``factor_allowance`` (default half a
    unit of the sixth decimal). Pass 0 to count those days. The smallest
    dividend in the sample moves the return by about 90 times this.

    Returns a list of (date, G, (low, high)); the bounds are None where an
    adjusted close is missing.
    """
    slack = Rational._coerce(factor_allowance)
    if slack is None or slack < 0:
        raise ValueError("factor_allowance must be a non-negative Rational")
    actions = set(series.action_dates)
    bad = []
    for i, g in enumerate(series.gross, start=1):
        q0 = adjusted.get(series.dates[i - 1])
        q1 = adjusted.get(series.dates[i])
        if q0 is None or q1 is None or q0.value <= q0.half_unit:
            bad.append((series.dates[i], g, None))
            continue
        low = (q1.value - q1.half_unit) / (q0.value + q0.half_unit)
        high = (q1.value + q1.half_unit) / (q0.value - q0.half_unit)
        if series.dates[i] in actions:
            low, high = low * (1 - slack), high * (1 + slack)
        if not (low <= g <= high):
            bad.append((series.dates[i], g, (low, high)))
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


def aligned_universe(data_dir):
    """Validated instruments on one common calendar: a balanced panel.

    Every statistic in the studies pairs observations by position, so the
    panel is restricted to instruments whose dates are exactly the reference
    calendar, which is the most common complete date list among validated
    instruments. Nothing is forward-filled or paired across different dates.

    Returns (series by ticker, shared date list, validation failures,
    tickers left out for a different calendar).
    """
    universe, failures = load_universe(data_dir)
    valid = {t: s for t, s in universe.items() if t not in failures}
    if not valid:
        raise ValueError("no instrument passed validation")
    calendars = Counter(tuple(s.dates) for s in valid.values())
    longest = max(len(c) for c in calendars)
    reference = max((c for c in calendars if len(c) == longest), key=lambda c: (calendars[c], c))
    series = {t: s for t, s in valid.items() if tuple(s.dates) == reference}
    partial = sorted(t for t in valid if t not in series)
    return series, list(reference), failures, partial


def factor_rounding_days(data_dir):
    """Count of returns that reconcile with Bloomberg only after allowing for
    its rounded adjustment factor (see ``validate``)."""
    universe, _ = load_universe(data_dir)
    adjusted = load_adjusted(f"{data_dir}/adjusted.csv")
    return sum(len(validate(s, adjusted.get(t, {}), Rational(0))) for t, s in universe.items())


def unconfirmed_actions(data_dir):
    """Corporate actions that validation cannot independently confirm.

    For each split/dividend date, the action is removed and the series
    revalidated; if that still passes, the adjusted quotes around the date are
    too coarse to tell (typically a quote reported as a whole number). Returns
    (number of actions, list of (ticker, date) not confirmed).
    """
    unadjusted = load_unadjusted(f"{data_dir}/unadjusted.csv")
    adjusted = load_adjusted(f"{data_dir}/adjusted.csv")
    actions = load_actions(f"{data_dir}/actions.csv")
    total, weak = 0, []
    for ticker in sorted(unadjusted):
        dates, units = unadjusted[ticker]
        mine = actions.get(ticker, [])
        for ex_date in build_series(ticker, dates, units, mine).action_dates:
            total += 1
            without = build_series(ticker, dates, units, [a for a in mine if a[0] != ex_date])
            flagged = {d for d, _, _ in validate(without, adjusted.get(ticker, {}))}
            if ex_date not in flagged:
                weak.append((ticker, ex_date))
    return total, weak


def manifest(data_dir):
    """What a run was computed from: input file hashes and the code commit."""
    lines = []
    for name in ("unadjusted.csv", "adjusted.csv", "actions.csv"):
        with open(f"{data_dir}/{name}", "rb") as fh:
            lines.append(f"{name} sha256 {hashlib.sha256(fh.read()).hexdigest()[:16]}")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "discrete"],
                               capture_output=True, text=True, check=True).stdout.strip()
        lines.append(f"code {commit}{' (uncommitted changes)' if dirty else ''}")
    except (OSError, subprocess.CalledProcessError):
        lines.append("code commit unknown")
    return "; ".join(lines)


def failure_summary(failures):
    """Counts of validation failures by reason, for reporting."""
    reasons = Counter()
    for bad, unhandled in failures.values():
        if unhandled:
            for _, why in unhandled:
                reasons[why if " " in why and not why[0].isupper() else f"unmodelled action: {why}"] += 1
        if bad:
            reasons["return does not reconcile with the adjusted series"] += 1
    return dict(reasons.most_common())
