"""A1 arithmetic parity on real daily data.

Truth is the exact rational moments of exact corporate-action-adjusted returns
(see ``realdata``). Against it:

    float64 same inputs   the same prices and adjustment ratios, in float64,
                          through the corrected two-pass algorithm
    float64 numpy         as above, through numpy.corrcoef (if installed)
    Bloomberg adjusted    pct_change of Bloomberg's adjusted closes through
                          pandas, i.e. the usual research pipeline
    quantised S           integer moments of returns rounded to 1/S

Run from the repository root, after ``Rscript discrete/tools/fetch_daily.R``:

    discrete/.venv/bin/python -m discrete.real_parity
"""

import sys
import time
from fractions import Fraction
from itertools import combinations
from statistics import median

from . import baselines
from .moments import Moments, correlation_above
from .parity import BRACKET, THRESHOLDS
from .realdata import load_universe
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


def _lo(radical):
    return radical.bracket(BRACKET)[0].as_fraction()


def exact_stats(series, lo, hi):
    """Exact correlation and volatility for every pair/ticker over
    observations [lo, hi). Returns (moments by pair, corr by pair, vol by
    ticker, widest common-denominator in bits); corr and vol are Fractions
    accurate to 1/BRACKET."""
    ints, scale, bits = {}, {}, 0
    for t, s in series.items():
        ints[t], scale[t] = common_denominator([g - 1 for g in s.gross[lo:hi]])
        bits = max(bits, scale[t].bit_length())
    moments, corr, vol = {}, {}, {}
    for a, b in combinations(sorted(series), 2):
        m = Moments.from_pairs(ints[a], ints[b])
        moments[a, b] = m
        corr[a, b] = _lo(m.correlation())
        if a not in vol:
            vol[a] = _lo(m.volatility_x(scale[a]))
        if b not in vol:
            vol[b] = _lo(m.volatility_y(scale[b]))
    return moments, corr, vol, bits


def float_returns(series, lo, hi):
    """Float64 returns from the same unadjusted prices and adjustment ratios."""
    out = {}
    for t, s in series.items():
        r = []
        for i in range(lo, hi):
            prev, cur = s.units[i] / 10000.0, s.units[i + 1] / 10000.0
            r.append(s.split[i].to_float() * cur / (prev - s.dividend[i].to_float()) - 1.0)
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


def quantised_stats(series, lo, hi, scale):
    ints = {t: [quantise_return(g - 1, scale).value for g in s.gross[lo:hi]]
            for t, s in series.items()}
    moments, corr, vol = {}, {}, {}
    for a, b in combinations(sorted(series), 2):
        m = Moments.from_pairs(ints[a], ints[b])
        moments[a, b] = m
        corr[a, b] = _lo(m.correlation())
        if a not in vol:
            vol[a] = _lo(m.volatility_x(scale))
        if b not in vol:
            vol[b] = _lo(m.volatility_y(scale))
    return moments, corr, vol


def _frac(v):
    return v if isinstance(v, Fraction) else Fraction(v)


def summarise(truth_corr, truth_vol, truth_moments, corr, vol, moments=None):
    """Errors against truth, threshold disagreements and ranking changes."""
    pairs = sorted(truth_corr)
    errs = [float(abs(_frac(corr[p]) - truth_corr[p])) for p in pairs]
    vol_errs = [float(abs(_frac(vol[t]) - truth_vol[t]) / truth_vol[t]) for t in truth_vol]
    disagreements = 0
    for p in pairs:
        for t in THRESHOLDS:
            exact = correlation_above(truth_moments[p], t)
            other = (correlation_above(moments[p], t) if moments is not None
                     else corr[p] > t.to_float())
            disagreements += exact != other
    true_order = sorted(pairs, key=lambda p: truth_corr[p], reverse=True)
    other_order = sorted(pairs, key=lambda p: corr[p], reverse=True)
    position = {p: i for i, p in enumerate(other_order)}
    moved = [abs(position[p] - i) for i, p in enumerate(true_order)]
    return {
        "corr_max": max(errs), "corr_med": median(errs), "vol_max": max(vol_errs),
        "disagree": disagreements, "decisions": len(pairs) * len(THRESHOLDS),
        "moved": sum(d > 0 for d in moved), "max_move": max(moved),
        "top_changed": len(set(true_order[:TOP_N]) - set(other_order[:TOP_N])),
        "pairs": len(pairs),
    }


def study(series, lo, hi, data_dir=None, dates=None):
    """All variants against truth on observations [lo, hi)."""
    t0 = time.perf_counter()
    truth_m, truth_corr, truth_vol, bits = exact_stats(series, lo, hi)
    timing = {"exact rational": time.perf_counter() - t0}
    rows = {}
    fr = float_returns(series, lo, hi)
    t0 = time.perf_counter()
    corr, vol = float_stats(fr, baselines.two_pass)
    timing["float64 two-pass"] = time.perf_counter() - t0
    rows["float64 same inputs"] = summarise(truth_corr, truth_vol, truth_m, corr, vol)
    if np is not None:
        t0 = time.perf_counter()
        corr, vol = numpy_stats(fr)
        timing["float64 numpy"] = time.perf_counter() - t0
        rows["float64 numpy"] = summarise(truth_corr, truth_vol, truth_m, corr, vol)
    if pd is not None and data_dir is not None:
        corr, vol = bloomberg_stats(data_dir, dates)
        rows["Bloomberg adjusted"] = summarise(truth_corr, truth_vol, truth_m, corr, vol)
    for s in SCALES:
        t0 = time.perf_counter()
        qm, corr, vol = quantised_stats(series, lo, hi, s)
        timing[f"quantised S=1e{len(str(s)) - 1}"] = time.perf_counter() - t0
        rows[f"quantised S=1e{len(str(s)) - 1}"] = summarise(
            truth_corr, truth_vol, truth_m, corr, vol, qm)
    return rows, timing, bits


def _combine_windows(per_window):
    out = {}
    for rows in per_window:
        for name, r in rows.items():
            o = out.setdefault(name, dict(r, corr_med=[], moved=0, top_changed=0,
                                          disagree=0, decisions=0, pairs=0))
            o["corr_max"] = max(o["corr_max"], r["corr_max"])
            o["vol_max"] = max(o["vol_max"], r["vol_max"])
            o["max_move"] = max(o["max_move"], r["max_move"])
            o["corr_med"].append(r["corr_med"])
            for k in ("moved", "top_changed", "disagree", "decisions", "pairs"):
                o[k] += r[k]
    for o in out.values():
        o["corr_med"] = median(o["corr_med"])
    return out


def _print(rows):
    print(f"   {'variant':<22}{'corr err max':>13}{'median':>9}{'vol rel max':>12}"
          f"{'threshold':>14}{'rank moved':>13}{'max move':>9}{'top-50 chg':>11}")
    for name, r in rows.items():
        print(f"   {name:<22}{r['corr_max']:>13.1e}{r['corr_med']:>9.1e}{r['vol_max']:>12.1e}"
              f"{r['disagree']:>6} /{r['decisions']:>6}{r['moved']:>6} /{r['pairs']:>5}"
              f"{r['max_move']:>9}{r['top_changed']:>11}")


def main(data_dir="discrete/data"):
    universe, failures = load_universe(data_dir)
    series = {t: s for t, s in universe.items() if t not in failures}
    n = min(len(s.gross) for s in series.values())
    dates = next(iter(series.values())).dates
    if any(s.dates != dates for s in series.values()):
        sys.exit("instruments are not on a common calendar")
    actions = sum(len(s.action_dates) for s in series.values())
    print("A1 ARITHMETIC PARITY ON REAL DAILY DATA")
    print(f"   {len(series)} instruments, {dates[0]} to {dates[-1]}, {n} daily returns each, "
          f"{actions} split/dividend dates")
    print(f"   excluded after validation against Bloomberg adjusted closes: "
          f"{sorted(failures) if failures else 'none'}")

    rows, timing, bits = study(series, 0, n, data_dir, dates)
    print(f"\n1. Full sample ({n} days, {next(iter(rows.values()))['pairs']} pairs)")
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
