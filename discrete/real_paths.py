"""Path statistics and event clocks on real daily data (sections 6 and 7).

Each instrument's corporate-action-adjusted price path is put on an anchored
discrete-log grid q^k with q = 1.001 (ten basis points per state), exactly:
the cumulative gross return is a rational and its state is decided by integer
power comparisons. Three questions:

  1. What do the path statistics look like across the panel?
  2. Does a float64 pipeline put prices in the same states, and do path
     statistics and event counts built on its states agree?
  3. How do event counts fall with the threshold (the multiscale spectrum)?

    discrete/.venv/bin/python -m discrete.real_paths [data_dir]
"""

import math
import sys
import time
from statistics import median

import pandas as pd

from .clocks import DIRECTIONAL, DISPLACEMENT, VIRTUAL, ClockSpec, event_stream
from .paths import PathStats, log_coordinates
from .rational import Rational
from .real_parity import describe_panel
from .realdata import aligned_universe
from .returns import log_bin

Q = Rational(1001, 1000)
THRESHOLDS = (1, 2, 4, 8, 16, 32, 64)


def exact_states(gross):
    level, levels = Rational(1), [Rational(1)]
    for g in gross:
        level = level * g
        levels.append(level)
    return log_coordinates(levels, Q)


def float_states(levels):
    """floor(log(P_t / P_0) / log q) in float64."""
    lq = math.log(Q.to_float())
    return [math.floor(math.log(p / levels[0]) / lq) for p in levels]


def _quantiles(values):
    v = sorted(values)
    pick = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return pick(0.05), median(v), pick(0.95)


def _counts(states, kind, h):
    return sum(1 for _ in event_stream(enumerate(states), ClockSpec(kind, h)))


def _compare(label, exact, other):
    """How a float pipeline's states differ from the exact ones."""
    obs = diff = instruments = stat = 0
    events = {h: 0 for h in THRESHOLDS}
    for t in exact:
        a, b = exact[t], other[t]
        d = sum(x != y for x, y in zip(a, b))
        obs += len(a)
        diff += d
        instruments += d > 0
        sa, sb = PathStats.from_path(a), PathStats.from_path(b)
        stat += (sa.v1, sa.v2, sa.reversals) != (sb.v1, sb.v2, sb.reversals)
        for h in THRESHOLDS:
            events[h] += _counts(a, DISPLACEMENT, h) != _counts(b, DISPLACEMENT, h)
    print(f"   {label:<34}{diff:>9,} of {obs:,}{instruments:>8}{stat:>10}   "
          + " ".join(f"{events[h]:>4}" for h in THRESHOLDS), flush=True)


def main(data_dir="discrete/data"):
    try:
        series, dates, failures, partial = aligned_universe(data_dir)
    except ValueError as exc:
        sys.exit(f"cannot run: {exc}")
    tickers = sorted(series)
    print("PATH STATISTICS AND EVENT CLOCKS ON REAL DAILY DATA")
    describe_panel(data_dir, series, dates, failures, partial)
    print(f"   coordinate: anchored discrete-log state, q = {Q.num}/{Q.den} "
          f"(ten basis points per state), anchored at each instrument's first close")

    t0 = time.perf_counter()
    exact = {t: exact_states(series[t].gross) for t in tickers}
    t_exact = time.perf_counter() - t0
    stats = {t: PathStats.from_path(exact[t]) for t in tickers}

    print(f"\n1. Path statistics across {len(tickers)} instruments (5th percentile, median, 95th)")
    rows = {
        "net displacement (states)": [s.net_displacement for s in stats.values()],
        "total variation V1": [s.v1 for s in stats.values()],
        "quadratic variation V2": [s.v2 for s in stats.values()],
        "efficiency |net| / V1": [s.efficiency().to_float() for s in stats.values()],
        "reversal rate": [s.reversal_rate().to_float() for s in stats.values()],
        "mean square jump V2 / V1": [s.mean_square_jump().to_float() for s in stats.values()],
        "largest one-day jump": [s.max_jump for s in stats.values()],
        "maximum drawdown (states)": [s.max_drawdown for s in stats.values()],
        "days unchanged": [s.zero_moves for s in stats.values()],
    }
    for label, values in rows.items():
        lo, mid, hi = _quantiles(values)
        fmt = (lambda x: f"{x:>12.4f}") if isinstance(values[0], float) else (lambda x: f"{x:>12,}")
        print(f"   {label:<28}{fmt(lo)}{fmt(mid)}{fmt(hi)}")
    biggest = max(tickers, key=lambda t: stats[t].max_jump)
    print(f"   largest single move: {stats[biggest].max_jump} states in one day ({biggest}); "
          f"counted as one move of that size, never as a run of one-state moves")
    drift = []
    for t in tickers:
        summed = sum(log_bin(g, Q) for g in series[t].gross)
        drift.append(summed - exact[t][-1])
    print(f"   summing independently binned daily returns instead of differencing anchored states "
          f"drifts by {min(drift)} to {max(drift)} states over the sample (median {median(drift)})")
    print(f"   time: exact states {t_exact:.1f}s for {sum(len(v) for v in exact.values()):,} observations")

    print("\n2. Float64 pipelines against the exact states")
    print(f"   {'pipeline':<34}{'states that differ':>22}{'instr.':>8}{'V1/V2/R':>10}   "
          f"event counts differ at h = {' '.join(str(h) for h in THRESHOLDS)}")
    same_inputs = {}
    for t in tickers:
        level, levels = 1.0, [1.0]
        for g in series[t].gross:
            level *= g.to_float()
            levels.append(level)
        same_inputs[t] = float_states(levels)
    _compare("float64, same exact inputs", exact, same_inputs)
    differing = [(t, i) for t in tickers
                 for i, (a, b) in enumerate(zip(exact[t], same_inputs[t])) if a != b]
    if differing:
        levels = {}
        for t in {t for t, _ in differing}:
            level, levels[t] = Rational(1), [Rational(1)]
            for g in series[t].gross:
                level = level * g
                levels[t].append(level)
        ties = sum(levels[t][i] == Q ** max(exact[t][i], same_inputs[t][i]) for t, i in differing)
        print(f"     of those {len(differing)}, {ties} are exact ties: the price sits exactly on a "
              f"state boundary and the float product lands just below it")
    px = pd.read_csv(f"{data_dir}/adjusted.csv").pivot(index="date", columns="ticker", values="close")
    px = px.loc[dates, tickers]
    _compare("float64, Bloomberg adjusted closes", exact,
             {t: float_states(list(px[t])) for t in tickers})
    print("   (instr. = instruments with any differing state; V1/V2/R = instruments whose total "
          "variation, quadratic variation or reversal count differs)")

    print("\n3. Multiscale event spectrum: events summed over the panel, by threshold (states)")
    print(f"   {'clock':<22}" + "".join(f"{h:>10}" for h in THRESHOLDS))
    for kind in (DISPLACEMENT, VIRTUAL, DIRECTIONAL):
        totals = [sum(_counts(exact[t], kind, h) for t in tickers) for h in THRESHOLDS]
        print(f"   {kind:<22}" + "".join(f"{c:>10,}" for c in totals))
        print(f"   {'  N(h) / N(2h)':<22}" + "".join(f"{a / b:>10.2f}" for a, b in zip(totals, totals[1:])))
    print("   a driftless diffusion observed continuously gives a ratio of 4; daily sampling, "
          "where one observation often crosses several thresholds, flattens the small-h end")


if __name__ == "__main__":
    main(*sys.argv[1:])
