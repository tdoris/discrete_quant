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

Run from the repository root, after ``Rscript discrete/tools/fetch_daily.R``:

    discrete/.venv/bin/python -m discrete.real_parity
"""

import sys
import time
from fractions import Fraction
from functools import cmp_to_key
from itertools import combinations
from statistics import median

from . import baselines
from .errors import UndefinedError
from .moments import Moments, correlation_above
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

    def __init__(self, ints, scales):
        self.moments, self.radical, self.bracket, self.vol = {}, {}, {}, {}
        tickers = sorted(ints)
        for t in tickers:
            m = Moments.from_pairs(ints[t], ints[t])
            lo, _ = m.volatility_x(scales[t]).bracket(BRACKET)
            self.vol[t] = lo.as_fraction()
        for a, b in combinations(tickers, 2):
            m = Moments.from_pairs(ints[a], ints[b])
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
                return int(self.radical[p].compare(self.radical[q])) or ((p > q) - (p < q))
            ranked = sorted(pairs, key=cmp_to_key(cmp), reverse=True)
        return ranked


def exact_stats(series, lo, hi):
    ints, scales, bits = {}, {}, 0
    for t, s in series.items():
        ints[t], scales[t] = common_denominator([g - 1 for g in s.gross[lo:hi]])
        bits = max(bits, scales[t].bit_length())
    return ExactStats(ints, scales), bits


def quantised_stats(series, lo, hi, scale):
    ints = {t: [quantise_return(g - 1, scale).value for g in s.gross[lo:hi]]
            for t, s in series.items()}
    return ExactStats(ints, {t: scale for t in ints})


def float_returns(series, lo, hi, subtract_first=True):
    """Float64 returns from the same unadjusted prices and adjustment ratios.

    With G = s*cur/(prev - d): ``subtract_first`` forms G - 1 as
    (s*cur - (prev - d)) / (prev - d); otherwise as the ratio minus one.
    """
    out = {}
    for t, s in series.items():
        r = []
        for i in range(lo, hi):
            prev, cur = s.units[i] / 10000.0, s.units[i + 1] / 10000.0
            base = prev - s.dividend[i].to_float()
            top = s.split[i].to_float() * cur
            r.append((top - base) / base if subtract_first else top / base - 1.0)
        out[t] = r
    return out


def float_stats(returns, algo):
    corr, vol = {}, {}
    for a, b in combinations(sorted(returns), 2):
        f = algo(returns[a], returns[b])
        corr[a, b] = f.corr
        vol.setdefault(a, f.var_x ** 0.5)
        vol.setdefault(b, f.var_y ** 0.5)
    return corr, vol


def numpy_stats(returns):
    tickers = sorted(returns)
    x = np.array([returns[t] for t in tickers])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(x)
    sd = x.std(axis=1, ddof=1)
    corr = {(tickers[i], tickers[j]): float(c[i, j])
            for i in range(len(tickers)) for j in range(i + 1, len(tickers))}
    return corr, {t: float(sd[i]) for i, t in enumerate(tickers)}


def bloomberg_stats(data_dir, dates):
    """The usual pipeline: adjusted closes -> pct_change -> pandas corr."""
    px = pd.read_csv(f"{data_dir}/adjusted.csv").pivot(index="date", columns="ticker", values="close")
    r = px.loc[dates].pct_change().iloc[1:]
    c, sd = r.corr(), r.std()
    tickers = sorted(r.columns)
    corr = {(a, b): float(c.loc[a, b]) for a, b in combinations(tickers, 2)}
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


def study(series, lo, hi, data_dir=None, dates=None):
    """All variants against truth on observations [lo, hi)."""
    t0 = time.perf_counter()
    truth, bits = exact_stats(series, lo, hi)
    timing = {"exact rational": time.perf_counter() - t0}
    rows = {}
    ratio_first = float_returns(series, lo, hi, subtract_first=False)
    rows["float64 b/a-1"] = summarise(truth, *float_stats(ratio_first, baselines.two_pass))
    fr = float_returns(series, lo, hi)
    t0 = time.perf_counter()
    stats = float_stats(fr, baselines.two_pass)
    timing["float64 two-pass"] = time.perf_counter() - t0
    rows["float64 (b-a)/a"] = summarise(truth, *stats)
    if np is not None:
        t0 = time.perf_counter()
        stats = numpy_stats(fr)
        timing["float64 numpy"] = time.perf_counter() - t0
        rows["float64 numpy"] = summarise(truth, *stats)
    if pd is not None and data_dir is not None:
        rows["Bloomberg adjusted"] = summarise(truth, *bloomberg_stats(data_dir, dates))
    for s in SCALES:
        label = f"quantised S=1e{len(str(s)) - 1}"
        t0 = time.perf_counter()
        q = quantised_stats(series, lo, hi, s)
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


def main(data_dir="discrete/data"):
    try:
        series, dates, failures = aligned_universe(data_dir)
    except (ValueError, UndefinedError) as exc:
        sys.exit(f"cannot run: {exc}")
    n = len(dates) - 1
    actions = sum(len(s.action_dates) for s in series.values())
    print("A1 ARITHMETIC PARITY ON REAL DAILY DATA")
    print(f"   {len(series)} instruments, {dates[0]} to {dates[-1]}, {n} daily returns each, "
          f"{actions} split/dividend dates")
    print(f"   inputs: {manifest(data_dir)}")
    print(f"   excluded after validation against Bloomberg adjusted closes: "
          f"{sorted(failures) if failures else 'none'}")
    print(f"   {factor_rounding_days(data_dir)} returns, all on split/dividend dates, reconcile only "
          f"after allowing for Bloomberg's rounded adjustment factor")
    total, weak = unconfirmed_actions(data_dir)
    print(f"   removing any one of the {total} corporate actions is caught by validation, except: "
          f"{weak if weak else 'none'}")

    rows, timing, bits = study(series, 0, n, data_dir, dates)
    print(f"\n1. Full sample ({n} days, {len(series) * (len(series) - 1) // 2} pairs)")
    _print(rows)
    print(f"   exact returns share a common denominator of up to {bits:,} bits per instrument")
    print("   time for the full pair matrix: " +
          ", ".join(f"{k} {v:.2f}s" for k, v in timing.items()))

    windows = [(lo, lo + WINDOW) for lo in range(0, n - WINDOW + 1, WINDOW)]
    per_window, wbits = [], 0
    for lo, hi in windows:
        r, _, b = study(series, lo, hi, data_dir, dates[lo:hi + 1])
        per_window.append(r)
        wbits = max(wbits, b)
    print(f"\n2. {len(windows)} non-overlapping {WINDOW}-day windows (totals across windows)")
    _print(_combine_windows(per_window))
    print(f"   common denominator of up to {wbits:,} bits per instrument")


if __name__ == "__main__":
    main(*sys.argv[1:])
