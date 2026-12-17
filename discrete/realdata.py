"""Exact corporate-action-adjusted daily returns from raw closes.

Inputs are the CSVs written by ``tools/fetch_daily.R``: unadjusted closes (as
decimal strings), the splits and cash dividends reported for each instrument,
and Bloomberg's own adjusted closes. The adjusted closes never supply a
number to a return, but they are not only a check: every return is reconciled
against them, and where the inputs leave the formula open (several dividends
on one ex-date) the form that reconciles is the one used. Agreement with the
vendor series is therefore reconciliation, not independent validation.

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
import os
import subprocess
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import isfinite
from typing import NamedTuple

from .rational import Rational

QUANTUM = Rational(1, 10000)
CASH_TYPES = {"Regular Cash", "Special Cash", "Interim", "Final"}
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
    action_dates: list    # dates in the window carrying a split, dividend or vendor factor
    unhandled: list       # (date, type) actions in the window not modelled
    vendor: list = ()     # price multiplier v_t for dates[1:] from Bloomberg's own factor table
    compounded: tuple = ()  # dates whose several dividends are compounded rather than summed
    ambiguous: tuple = ()   # multi-dividend dates that reconcile under either form (sum is used)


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

    No adjusted close is used as a number in a return; they are what returns
    are reconciled against (see the module docstring). Bloomberg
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


class Factor(NamedTuple):
    date: str
    multiplier: Rational    # adjusted prior close = prior close * multiplier
    share_change: bool      # a change in share count (split, stock dividend), not a distribution


def load_factors(path):
    """ticker -> list of ``Factor`` from Bloomberg's adjustment-factor table
    (EQY_DVD_ADJUST_FACT). Operator 1 rows divide the prior close by the
    printed factor, operator 2 rows multiply it. Flag 3 marks a change in the
    number of shares; flag 1 a distribution such as a spin-off. A missing file
    gives an empty table."""
    out = defaultdict(list)
    if not os.path.exists(path):
        return out
    for row in _read(path):
        factor = Rational.from_decimal_str(row["factor"])
        if factor <= 0:
            raise ValueError(f"non-positive adjustment factor for {row['ticker']} {row['date']}")
        operator, flag = row["operator"], row["flag"]
        if operator not in ("1", "2"):
            raise ValueError(f"unknown adjustment operator {operator!r} for {row['ticker']}")
        multiplier = Rational(1) / factor if operator == "1" else factor
        out[row["ticker"]].append(Factor(row["date"], multiplier, flag == "3"))
    return out


def build_series(ticker, dates, units, actions, factors=(), compound=()):
    """Exact adjusted gross returns for one instrument, in Bloomberg's
    back-adjustment convention:

        G_t = s_t * P_t / ((P_{t-1} - D_t) * v_t)

    s_t is the split factor, D_t the cash dividend going ex on t and v_t a
    vendor multiplier.

    When several cash dividends share an ex-date, Bloomberg's adjusted series
    is sometimes consistent with their sum, D_t = sum D_i, and sometimes with
    one adjustment factor per payment, P - D_t = P * prod (1 - D_i / P). The
    data does not say which applies. The sum is the default; dates listed in
    ``compound`` use the product. ``load_universe`` picks, per such date, the
    form that reconciles with the adjusted series, and records the choice.

    Splits and cash dividends are rebuilt exactly from the split ratio and
    the cash amount. An action of any other kind (a spin-off, a split-off, a
    rights issue, a stock dividend) has no exact description in the data; on
    such a date the return uses Bloomberg's own printed adjustment factor from
    ``factors`` and the date is recorded in ``vendor``. That factor is a
    rounded decimal, so those returns are exact functions of a rounded input.

    A reported dividend is restated for every later change in share count:
    modelled splits, and vendor share-change factors on other dates.
    """
    first, last = dates[0], dates[-1]
    factors = [f if isinstance(f, Factor) else Factor(*f) for f in factors]
    split_dates = {d for d, typ, _ in actions if typ in SPLIT_TYPES}
    # (date, shares-per-old-share) for every change in share count
    share_changes = [(d, amt) for d, typ, amt in actions if typ in SPLIT_TYPES]
    share_changes += [(f.date, Rational(1) / f.multiplier) for f in factors
                      if f.share_change and f.date not in split_dates]
    splits, dividends, unhandled, other_types = {}, defaultdict(list), [], set()
    for ex_date, typ, amount in actions:
        if not (first < ex_date <= last):
            continue
        if typ in SPLIT_TYPES:
            splits[ex_date] = splits.get(ex_date, Rational(1)) * amount
        elif typ in CASH_TYPES:
            paid = amount
            for change_date, factor in share_changes:
                if change_date > ex_date:
                    paid = paid * factor
            dividends[ex_date].append(paid)
        elif typ not in NON_EVENT_TYPES:
            unhandled.append((ex_date, typ))
            other_types.add(typ)
    known = set(dates)
    for ex_date in list(splits) + list(dividends):
        if ex_date not in known:
            unhandled.append((ex_date, "ex-date is not a trading day in the series"))
    for ex_date in set(splits) & set(dividends):
        # whether the dividend is quoted per pre- or post-split share on a
        # shared ex-date is not established; do not guess
        unhandled.append((ex_date, "split and cash dividend on the same ex-date"))
    # Bloomberg's own factor: every distribution row, and share-change rows on
    # dates that are not already an exactly modelled split
    vendor = {}
    for f in factors:
        if first < f.date <= last and not (f.share_change and f.date in splits):
            vendor[f.date] = vendor.get(f.date, Rational(1)) * f.multiplier
    for day in vendor:
        if day not in known:
            unhandled.append((day, "vendor factor date is not a trading day in the series"))
        if day in dividends:
            unhandled.append((day, "vendor factor and cash dividend on the same date"))
    # an unmodelled action is covered if the vendor table has a factor for its date
    unhandled = [(d, why) for d, why in unhandled if not (d in vendor and why in other_types)]
    gross, split, dividend, multipliers, used = [], [], [], [], []
    for i in range(1, len(dates)):
        prev = QUANTUM * units[i - 1]
        cur = QUANTUM * units[i]
        s = splits.get(dates[i], Rational(1))
        paid = dividends.get(dates[i], ())
        if any(x >= prev for x in paid):
            raise ValueError(
                f"{ticker} {dates[i]}: a dividend is not below the prior close {prev}; "
                "the multiplicative adjustment is undefined"
            )
        total = sum(paid, Rational(0))
        # the sum can exceed the prior close when no single payment does; only
        # the per-payment form is defined then
        if len(paid) > 1 and (dates[i] in compound or total >= prev):
            keep = Rational(1)                   # prod (1 - D_i / prev)
            for x in paid:
                keep = keep * (prev - x) / prev
            d = prev * (1 - keep)                # the single dividend with the same effect
            used.append(dates[i])
        else:
            d = total
        v = vendor.get(dates[i], Rational(1))
        gross.append(s * cur / ((prev - d) * v))
        split.append(s)
        dividend.append(d)
        multipliers.append(v)
    action_dates = sorted(set(splits) | set(dividends) | (set(vendor) & known))
    used = tuple(used)
    return Series(ticker, dates, units, gross, split, dividend, action_dates, sorted(unhandled),
                  multipliers, used)


def multi_dividend_dates(actions, dates):
    """Dates in the series carrying more than one cash dividend."""
    count = Counter(d for d, typ, _ in actions if typ in CASH_TYPES)
    known = set(dates[1:])
    return {d for d, n in count.items() if n > 1 and d in known}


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
    factors = load_factors(f"{data_dir}/factors.csv")
    universe, failures = {}, {}
    for ticker in sorted(unadjusted):
        dates, units = unadjusted[ticker]
        mine, fac = actions.get(ticker, []), factors.get(ticker, ())
        s = build_series(ticker, dates, units, mine, fac)
        bad = validate(s, adjusted.get(ticker, {}))
        # several dividends on one ex-date: if the sum does not reconcile, try
        # one adjustment factor per payment on exactly those dates
        retry = {d for d, _, _ in bad} & multi_dividend_dates(mine, dates)
        multi = multi_dividend_dates(mine, dates)
        if retry:
            s = build_series(ticker, dates, units, mine, fac, compound=retry)
            bad = validate(s, adjusted.get(ticker, {}))
        # dates on which the adjusted series cannot tell the two forms apart
        open_dates = multi - set(s.compounded) - {d for d, _, _ in bad}
        if open_dates:
            other = build_series(ticker, dates, units, mine, fac,
                                 compound=set(s.compounded) | open_dates)
            fails = {d for d, _, _ in validate(other, adjusted.get(ticker, {}))}
            s = s._replace(ambiguous=tuple(sorted(open_dates - fails)))
        universe[ticker] = s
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


class Panel(NamedTuple):
    """An unbalanced, point-in-time panel on one reference calendar."""
    dates: list          # the reference calendar
    series: dict         # ticker -> Series; its dates are a contiguous slice of ``dates``
    start: dict          # ticker -> index in ``dates`` of the instrument's first close
    snapshots: list      # index-membership snapshot dates
    membership: frozenset  # (ticker, snapshot date) pairs
    excluded: dict       # ticker -> reason it is not in ``series``
    invalid: dict        # ticker -> calendar indices j whose return (date j to j + 1) is not usable

    def available(self, ticker, lo, hi):
        """True if the instrument has closes on every calendar date index in
        [lo, hi] and every return between them is usable. Nothing after ``hi``
        is consulted."""
        a = self.start[ticker]
        if not (a <= lo and hi <= a + len(self.series[ticker].dates) - 1):
            return False
        return not any(lo <= j < hi for j in self.invalid.get(ticker, ()))

    def member(self, ticker, day):
        """Index membership as known on ``day``: membership in the latest
        snapshot on or before it. False before the first snapshot."""
        i = bisect_right(self.snapshots, day) - 1
        return i >= 0 and (ticker, self.snapshots[i]) in self.membership


def _prefix(s, k):
    """The first k closes of a series."""
    last = s.dates[k - 1]
    keep = lambda items: [x for x in items if (x if isinstance(x, str) else x[0]) <= last]
    return Series(s.ticker, s.dates[:k], s.units[:k], s.gross[:k - 1], s.split[:k - 1],
                  s.dividend[:k - 1], keep(s.action_dates), keep(s.unhandled),
                  list(s.vendor[:k - 1]), tuple(keep(s.compounded)), tuple(keep(s.ambiguous)))


def point_in_time_panel(data_dir):
    """Every instrument with its own history, plus what was known about index
    membership at each date.

    Unlike ``aligned_universe`` this does not require a full history, and
    nothing that happens to an instrument later removes its earlier dates:

      * a gap in an instrument's dates (a halt) ends its series there; the
        closes before the gap are kept;
      * a return that does not reconcile with the adjusted series, or a date
        with an unmodelled action, makes that one return unusable
        (``invalid``); windows that do not contain it are unaffected.

    The reference calendar is the union of all instruments' dates.

    Membership comes from ``membership.csv``, one row per instrument and
    snapshot. Snapshots are annual, so a change in membership is seen with up
    to a year's delay. If only ``universe.csv`` is present (first and last
    snapshot per instrument), an instrument is taken to be a member at every
    snapshot between the two, which cannot show a gap in membership.
    """
    universe, failures = load_universe(data_dir)
    calendar = sorted({d for s in universe.values() for d in s.dates})
    position = {d: i for i, d in enumerate(calendar)}
    series, start, excluded, invalid = {}, {}, {}, {}
    for ticker, s in universe.items():
        a = position[s.dates[0]]
        k = 0
        while k < len(s.dates) and calendar[a + k] == s.dates[k]:
            k += 1
        if k < 2:
            excluded[ticker] = "fewer than two closes before a gap in its dates"
            continue
        if k < len(s.dates):
            s = _prefix(s, k)
        series[ticker], start[ticker] = s, a
        if ticker in failures:
            bad, unhandled = failures[ticker]
            marks = set()
            for day in [d for d, _, _ in bad] + [d for d, _ in unhandled]:
                e = bisect_left(s.dates, day)        # the first close on or after the date
                if 1 <= e < len(s.dates):
                    marks.add(a + e - 1)
            if marks:
                invalid[ticker] = tuple(sorted(marks))
    membership, snapshots = set(), set()
    path = f"{data_dir}/membership.csv"
    if os.path.exists(path):
        for row in _read(path):
            membership.add((row["ticker"], row["snapshot"]))
            snapshots.add(row["snapshot"])
    elif os.path.exists(f"{data_dir}/universe.csv"):
        rows = list(_read(f"{data_dir}/universe.csv"))
        for row in rows:
            snapshots.update((row["first_seen"], row["last_seen"]))
        for row in rows:
            membership.update((row["ticker"], d) for d in snapshots
                              if row["first_seen"] <= d <= row["last_seen"])
    return Panel(calendar, series, start, sorted(snapshots), frozenset(membership), excluded, invalid)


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
    factors = load_factors(f"{data_dir}/factors.csv")
    total, weak = 0, []
    for ticker in sorted(unadjusted):
        dates, units = unadjusted[ticker]
        mine, fac = actions.get(ticker, []), factors.get(ticker, [])
        for ex_date in build_series(ticker, dates, units, mine, fac).action_dates:
            total += 1
            without = build_series(ticker, dates, units, [a for a in mine if a[0] != ex_date],
                                   [f for f in fac if f.date != ex_date])
            flagged = {d for d, _, _ in validate(without, adjusted.get(ticker, {}))}
            if ex_date not in flagged:
                weak.append((ticker, ex_date))
    return total, weak


def manifest(data_dir):
    """What a run was computed from: input file hashes and the code commit."""
    lines = []
    for name in ("unadjusted.csv", "adjusted.csv", "actions.csv", "factors.csv", "membership.csv"):
        if not os.path.exists(f"{data_dir}/{name}"):
            continue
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
