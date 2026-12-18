"""A1 arithmetic parity on real daily data.

Truth is the exact rational moments of exact corporate-action-adjusted returns
(see ``realdata``). Against it:

    float64 b/a-1         the same prices and adjustment ratios in float64,
                          return formed as ratio minus one, corrected two-pass
    float64 (b-a)/a       as above with the subtraction done first, which
                          avoids a cancellation and is the fairer float form
    float64 numpy         the subtraction-first returns through numpy.corrcoef
    Bloomberg adjusted    pct_change of Bloomberg's adjusted closes through
                          pandas, i.e. the usual research pipeline
    quantised S           integer moments of returns rounded to 1/S

Pair rankings are certified: correlations are ordered by exact comparison
wherever their 1e-40 brackets do not already separate them. A pair whose
correlation is undefined in the truth or in a variant is counted and left out
of that variant's error and ranking figures.

Run from the repository root, after ``Rscript discrete_quant/discrete/tools/fetch_daily.R``:

    discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_parity
"""

import random
import sys
import time
from fractions import Fraction
from functools import cmp_to_key
from itertools import combinations
from statistics import median

from . import baselines
from .errors import UndefinedError
from .moments import correlation_above
from .native import auto
from .parity import BRACKET, THRESHOLDS
from .realdata import aligned_universe, factor_rounding_days, manifest, unconfirmed_actions
from .returns import common_denominator, quantise_return

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None
try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

SCALES = (10**4, 10**6, 10**8)
WINDOW = 60
TOP_N = 50


class ExactStats:
    """Exact pair moments with certified brackets for reporting."""

    def __init__(self, ints, scales, pairs):
        self.moments, self.radical, self.bracket, self.vol = {}, {}, {}, {}
        tickers = sorted({t for pair in pairs for t in pair})
        pos = {t: i for i, t in enumerate(tickers)}
        columns = [ints[t] for t in tickers]
        own = auto.pair_moments(columns, [(i, i) for i in range(len(tickers))])
        for t, m in zip(tickers, own):
            lo, _ = m.volatility_x(scales[t]).bracket(BRACKET)
            self.vol[t] = lo.as_fraction()
        joint = auto.pair_moments(columns, [(pos[a], pos[b]) for a, b in pairs])
        for (a, b), m in zip(pairs, joint):
            self.moments[a, b] = m
            if m.correlation_defined:
                rho = m.correlation()
                lo, hi = rho.bracket(BRACKET)
                self.radical[a, b] = rho
                self.bracket[a, b] = (lo.as_fraction(), hi.as_fraction())

    def value(self, pair):
        return self.bracket[pair][0]

    def order(self, pairs):
        """Pairs by descending correlation, exactly. Brackets that do not
        overlap certify the order; if any neighbours overlap, the whole list
        is sorted by exact comparison instead. Equal correlations are ordered
        by pair name."""
        ranked = sorted(pairs, key=lambda p: (self.bracket[p][0], p), reverse=True)
        overlap = any(self.bracket[lower][1] >= self.bracket[upper][0]
                      for upper, lower in zip(ranked, ranked[1:]))
        if overlap:
            def cmp(p, q):
                return self.radical[p].compare(self.radical[q]).value or ((p > q) - (p < q))
            ranked = sorted(pairs, key=cmp_to_key(cmp), reverse=True)
        return ranked


def all_pairs(tickers):
    return list(combinations(sorted(tickers), 2))


def sample_pairs(tickers, count, seed=20261217):
    """All pairs, or a seeded random sample of ``count`` of them."""
    pairs = all_pairs(tickers)
    if count is None or count >= len(pairs):
        return pairs
    return sorted(random.Random(seed).sample(pairs, count))


def exact_stats(series, lo, hi, pairs):
    ints, scales, bits = {}, {}, 0
    for t in sorted({t for pair in pairs for t in pair}):
        ints[t], scales[t] = common_denominator([g - 1 for g in series[t].gross[lo:hi]])
        bits = max(bits, scales[t].bit_length())
    return ExactStats(ints, scales, pairs), bits


def quantised_stats(series, lo, hi, scale, pairs):
    ints = {t: [quantise_return(g - 1, scale).value for g in series[t].gross[lo:hi]]
            for t in sorted({t for pair in pairs for t in pair})}
    return ExactStats(ints, {t: scale for t in ints}, pairs)


def float_returns(series, lo, hi, subtract_first=True):
    """Float64 returns from the same unadjusted prices and adjustment ratios.

    With G = s*cur/((prev - d)*v): ``subtract_first`` forms G - 1 as
    (s*cur - base) / base with base = (prev - d)*v; otherwise as the ratio
    minus one. v is the vendor factor, 1 on all but a few dates.
    """
    out = {}
    for t, s in series.items():
        r = []
        for i in range(lo, hi):
            prev, cur = s.units[i] / 10000.0, s.units[i + 1] / 10000.0
            base = prev - s.dividend[i].to_float()
            if s.vendor and s.vendor[i] != 1:
                base *= s.vendor[i].to_float()
            top = s.split[i].to_float() * cur
            r.append((top - base) / base if subtract_first else top / base - 1.0)
        out[t] = r
    return out


def float_stats(returns, algo, pairs):
    corr, vol = {}, {}
    for a, b in pairs:
        f = algo(returns[a], returns[b])
        corr[a, b] = f.corr
        vol.setdefault(a, f.var_x ** 0.5)
        vol.setdefault(b, f.var_y ** 0.5)
    return corr, vol


def numpy_stats(returns, pairs):
    tickers = sorted(returns)
    pos = {t: i for i, t in enumerate(tickers)}
    x = np.array([returns[t] for t in tickers])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(x)
    sd = x.std(axis=1, ddof=1)
    corr = {(a, b): float(c[pos[a], pos[b]]) for a, b in pairs}
    return corr, {t: float(sd[i]) for i, t in enumerate(tickers)}


_ADJUSTED = {}


def bloomberg_stats(data_dir, dates, tickers, pairs):
    """The usual pipeline: adjusted closes -> pct_change -> pandas corr."""
    if data_dir not in _ADJUSTED:
        _ADJUSTED[data_dir] = pd.read_csv(f"{data_dir}/adjusted.csv").pivot(
            index="date", columns="ticker", values="close")
    tickers = sorted(tickers)
    r = _ADJUSTED[data_dir].loc[dates, tickers].pct_change().iloc[1:]
    c, sd = r.corr().to_numpy(), r.std()
    pos = {t: i for i, t in enumerate(tickers)}
    corr = {(a, b): float(c[pos[a], pos[b]]) for a, b in pairs}
    return corr, {t: float(sd[t]) for t in tickers}


def summarise(truth, corr=None, vol=None, exact=None):
    """Errors against truth, threshold disagreements and ranking changes.

    Pass float results as ``corr``/``vol`` dicts, or an exact variant (the
    quantised case) as ``exact``.
    """
    all_pairs = sorted(truth.moments)
    if exact is not None:
        defined = [p for p in all_pairs if p in truth.bracket and p in exact.bracket]
        value = exact.value
        vol = exact.vol
    else:
        defined = [p for p in all_pairs if p in truth.bracket and corr[p] == corr[p]]
        value = lambda p: Fraction(corr[p])
    undefined = len(all_pairs) - len(defined)
    if not defined:
        return {"undefined": undefined, "pairs": 0}
    errs = [float(abs(value(p) - truth.value(p))) for p in defined]
    vol_errs = [float(abs(Fraction(vol[t]) - truth.vol[t]) / truth.vol[t])
                for t in truth.vol if truth.vol[t]]
    disagreements = 0
    for p in defined:
        for t in THRESHOLDS:
            want = correlation_above(truth.moments[p], t)
            got = (correlation_above(exact.moments[p], t) if exact is not None
                   else corr[p] > t.to_float())
            disagreements += want != got
    true_order = truth.order(defined)
    other_order = (exact.order(defined) if exact is not None
                   else sorted(defined, key=lambda p: (corr[p], p), reverse=True))
    position = {p: i for i, p in enumerate(other_order)}
    moved = [abs(position[p] - i) for i, p in enumerate(true_order)]
    return {
        "corr_max": max(errs), "corr_med": median(errs), "vol_max": max(vol_errs),
        "disagree": disagreements, "decisions": len(defined) * len(THRESHOLDS),
        "moved": sum(d > 0 for d in moved), "max_move": max(moved),
        "top_changed": len(set(true_order[:TOP_N]) - set(other_order[:TOP_N])),
        "pairs": len(defined), "undefined": undefined,
    }


def study(series, lo, hi, pairs, data_dir=None, dates=None):
    """All variants against truth on observations [lo, hi) for ``pairs``."""
    t0 = time.perf_counter()
    truth, bits = exact_stats(series, lo, hi, pairs)
    timing = {"exact rational": time.perf_counter() - t0}
    rows = {}
    ratio_first = float_returns(series, lo, hi, subtract_first=False)
    rows["float64 b/a-1"] = summarise(truth, *float_stats(ratio_first, baselines.two_pass, pairs))
    fr = float_returns(series, lo, hi)
    t0 = time.perf_counter()
    stats = float_stats(fr, baselines.two_pass, pairs)
    timing["float64 two-pass"] = time.perf_counter() - t0
    rows["float64 (b-a)/a"] = summarise(truth, *stats)
    if np is not None:
        t0 = time.perf_counter()
        stats = numpy_stats(fr, pairs)
        timing["float64 numpy"] = time.perf_counter() - t0
        rows["float64 numpy"] = summarise(truth, *stats)
    if pd is not None and data_dir is not None:
        rows["Bloomberg adjusted"] = summarise(
            truth, *bloomberg_stats(data_dir, dates, list(series), pairs))
    for s in SCALES:
        label = f"quantised S=1e{len(str(s)) - 1}"
        t0 = time.perf_counter()
        q = quantised_stats(series, lo, hi, s, pairs)
        timing[label] = time.perf_counter() - t0
        rows[label] = summarise(truth, exact=q)
    return rows, timing, bits


def _combine_windows(per_window):
    out = {}
    for rows in per_window:
        for name, r in rows.items():
            o = out.setdefault(name, {"corr_max": 0.0, "vol_max": 0.0, "max_move": 0,
                                      "corr_med": [], "moved": 0, "top_changed": 0,
                                      "disagree": 0, "decisions": 0, "pairs": 0,
                                      "undefined": 0})
            o["undefined"] += r["undefined"]
            if not r["pairs"]:
                continue
            for k in ("corr_max", "vol_max", "max_move"):
                o[k] = max(o[k], r[k])
            o["corr_med"].append(r["corr_med"])
            for k in ("moved", "top_changed", "disagree", "decisions", "pairs"):
                o[k] += r[k]
    for o in out.values():
        o["corr_med"] = median(o["corr_med"]) if o["corr_med"] else float("nan")
    return out


def _print(rows):
    print(f"   {'variant':<22}{'corr err max':>13}{'median':>9}{'vol rel max':>12}"
          f"{'threshold':>14}{'rank moved':>13}{'max move':>9}{'top-50 chg':>11}{'undefined':>10}")
    for name, r in rows.items():
        if not r["pairs"]:
            print(f"   {name:<22}{'correlation undefined for every pair':>40}{r['undefined']:>41}")
            continue
        print(f"   {name:<22}{r['corr_max']:>13.1e}{r['corr_med']:>9.1e}{r['vol_max']:>12.1e}"
              f"{r['disagree']:>6} /{r['decisions']:>6}{r['moved']:>6} /{r['pairs']:>5}"
              f"{r['max_move']:>9}{r['top_changed']:>11}{r['undefined']:>10}")


def describe_panel(data_dir, series, dates, failures, partial):
    """Header lines shared by the real-data studies."""
    from .realdata import failure_summary
    n = len(dates) - 1
    actions = sum(len(s.action_dates) for s in series.values())
    print(f"   panel: {len(series)} instruments on one calendar, {dates[0]} to {dates[-1]}, "
          f"{n} daily returns each, {actions} split/dividend dates")
    print(f"   inputs: {manifest(data_dir)}")
    print(f"   exact arithmetic backend: {auto.BACKEND}")
    print(f"   left out: {len(partial)} without the full calendar; {len(failures)} failing validation "
          f"{failure_summary(failures) if failures else ''}")


def main(data_dir="discrete_quant/discrete/data", full_pairs=None, window_pairs=None):
    full_pairs = int(full_pairs) if full_pairs else None
    window_pairs = int(window_pairs) if window_pairs else None
    try:
        series, dates, failures, partial = aligned_universe(data_dir)
    except (ValueError, UndefinedError) as exc:
        sys.exit(f"cannot run: {exc}")
    n = len(dates) - 1
    print("A1 ARITHMETIC PARITY ON REAL DAILY DATA")
    describe_panel(data_dir, series, dates, failures, partial)
    print(f"   {factor_rounding_days(data_dir)} returns, all on split/dividend dates, reconcile only "
          f"after allowing for Bloomberg's rounded adjustment factor")
    total, weak = unconfirmed_actions(data_dir)
    print(f"   removing any one of the {total} corporate actions is caught by validation, "
          f"except {len(weak)}: {weak[:5]}{' ...' if len(weak) > 5 else ''}")

    every = len(all_pairs(series))
    pairs = sample_pairs(series, full_pairs)
    rows, timing, bits = study(series, 0, n, pairs, data_dir, dates)
    print(f"\n1. Full sample ({n} days, {len(pairs)} of {every} pairs"
          f"{', seeded random sample' if len(pairs) < every else ''})", flush=True)
    _print(rows)
    print(f"   exact returns share a common denominator of up to {bits:,} bits per instrument")
    print("   time: " + ", ".join(f"{k} {v:.2f}s" for k, v in timing.items()), flush=True)
    del rows

    pairs = sample_pairs(series, window_pairs)
    windows = [(lo, lo + WINDOW) for lo in range(0, n - WINDOW + 1, WINDOW)]
    per_window, wbits = [], 0
    for lo, hi in windows:
        r, _, b = study(series, lo, hi, pairs, data_dir, dates[lo:hi + 1])
        per_window.append(r)
        wbits = max(wbits, b)
    print(f"\n2. {len(windows)} non-overlapping {WINDOW}-day windows, {len(pairs)} of {every} pairs "
          f"(totals across windows)")
    _print(_combine_windows(per_window))
    print(f"   common denominator of up to {wbits:,} bits per instrument")


if __name__ == "__main__":
    main(*sys.argv[1:])
