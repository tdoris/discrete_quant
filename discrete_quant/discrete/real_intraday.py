"""Path geometry, event clocks and state dynamics on intraday trade ticks.

    discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_intraday [data_dir]

One regular session (09:30 to 16:00 New York) per instrument and day; every
statistic is computed per session and no path, clock or transition crosses a
session boundary. Tick coordinates come from the rules registry's quoting
ladder and use only prints that are ladder states.

  1. What the tape looks like on the ladder: eligible prints, sub-penny prints.
  2. Path statistics in ticks, by instrument.
  3. Event clocks: counts by threshold and seconds per event.
  4. Tick-direction dynamics: do Markov models of the trade path predict
     held-out days better than ignoring the past?
  5. Float64 against exact discrete-log states on tick prices.
"""

import math
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from .clocks import DIRECTIONAL, DISPLACEMENT, VIRTUAL
from .intraday import QUANTUM, load_session, session_files, tick_path, us_equity_registry
from .native import auto
from .rational import Rational
from .returns import log_bin
from .storage import file_digest

THRESHOLDS = (1, 2, 4, 8, 16, 32, 64)
Q_LOG = Rational(10001, 10000)       # one basis point per log state
ORDERS = (0, 1, 2, 3)


def _median(values):
    return float(np.median(values)) if len(values) else float("nan")


def direction_counts(moves, order):
    """Counts of (previous ``order`` non-zero tick directions) -> next, as an
    array [context code] -> [down count, up count]; directions coded 0/1.
    The first max(ORDERS) moves of a session are contexts only, for every
    order, so all orders are compared on the same target moves."""
    d = (moves[moves != 0] > 0).astype(np.int64)
    skip = max(ORDERS)                 # every order is scored on the same moves
    if len(d) <= skip:
        return {}
    n = len(d) - skip
    code = np.zeros(n, dtype=np.int64)
    for j in range(order):
        code = code * 2 + d[skip - order + j:skip - order + j + n]
    nxt = d[skip:]
    table = np.bincount(code * 2 + nxt, minlength=2 ** (order + 1)).reshape(-1, 2)
    return table


def loglik_bits(train, test):
    """Average bits per symbol of the test counts under add-one smoothed
    probabilities from the train counts (lower is better)."""
    p = (train + 1.0) / (train.sum(axis=1, keepdims=True) + 2.0)
    n = test.sum()
    return float(-(test * np.log2(p)).sum() / n) if n else float("nan")


def main(data_dir="discrete_quant/discrete/data_ticks"):
    files = session_files(data_dir)
    if not files:
        sys.exit(f"no trade files in {data_dir}")
    tickers = sorted({t for t, _ in files})
    days = sorted({d for _, d in files})
    registry = us_equity_registry(days[0])
    complete = [t for t in tickers if all((t, d) in files for d in days)]
    print("INTRADAY TICK PATHS: GEOMETRY, EVENT CLOCKS AND STATE DYNAMICS")
    print(f"   {len(tickers)} instruments, {len(days)} sessions {days[0]} to {days[-1]}, "
          f"{len(files)} instrument-sessions ({len(complete)} instruments have every session)")
    # every comparison across days needs the same days for every instrument
    files = {key: path for key, path in files.items() if key[0] in complete}
    tickers = complete
    if not tickers:
        sys.exit("no instrument has every session")
    print(f"   the study uses the {len(tickers)} instruments with every session")
    digest = file_digest(files[tickers[0], days[0]])[:16]
    print(f"   rules registry version {registry.version}; exact backend: {auto.BACKEND}; "
          f"first file sha256 {digest}")

    rows = defaultdict(lambda: defaultdict(list))
    spectrum = {k: defaultdict(lambda: np.zeros(len(THRESHOLDS), dtype=np.int64))
                for k in (DISPLACEMENT, VIRTUAL, DIRECTIONAL)}
    counts = {t: {} for t in tickers}             # (day, order) -> transition table
    float_diff = defaultdict(lambda: [0, 0, 0])   # ticker -> [prints, differing states, ties among them]
    t0 = time.perf_counter()
    exposure = 0                                  # session seconds, all instruments and days
    for (ticker, day), path in sorted(files.items()):
        s = load_session(path, ticker, day, registry)
        exposure += s.close_time - s.open_time
        _, k = tick_path(s, registry)
        r = rows[ticker]
        r["prints"].append(s.prints)
        r["eligible"].append(s.eligible)
        r["on_ladder"].append(len(k))
        r["price"].append(float(np.median(s.units)) / 10000)
        if len(k) < 3:
            continue
        ps = auto.path_summary(k)
        nonzero = ps["up_moves"] + ps["down_moves"]
        r["zero_share"].append(ps["zero_moves"] / (len(k) - 1))
        r["v1"].append(ps["v1"])
        r["v2"].append(ps["v2"])
        r["msj"].append(ps["v2"] / ps["v1"] if ps["v1"] else float("nan"))
        r["efficiency"].append(abs(int(k[-1]) - int(k[0])) / ps["v1"] if ps["v1"] else float("nan"))
        r["reversal"].append(ps["reversals"] / (nonzero - 1) if nonzero >= 2 else float("nan"))
        r["max_jump"].append(ps["max_jump"])
        for kind in spectrum:
            spectrum[kind][ticker] += np.array([auto.event_count(k, kind, h) for h in THRESHOLDS])
        moves = np.diff(k)
        for order in ORDERS:
            counts[ticker][day, order] = direction_counts(moves, order)
        # float64 against exact log states, on every eligible print (money coordinate)
        anchor = int(s.units[0])
        uniq = np.unique(s.units)
        exact = {int(u): log_bin(Rational(int(u), anchor), Q_LOG) for u in uniq}
        lq = math.log(Q_LOG.to_float())
        flt = {int(u): math.floor(math.log(int(u) / anchor) / lq) for u in uniq}
        wrong = [u for u in exact if exact[u] != flt[u]]
        fd = float_diff[ticker]
        fd[0] += len(s.units)
        if wrong:
            hit = np.isin(s.units, wrong)
            fd[1] += int(hit.sum())
            ties = [u for u in wrong if Rational(u, anchor) == Q_LOG ** max(exact[u], flt[u])]
            fd[2] += int(np.isin(s.units, ties).sum())
    elapsed = time.perf_counter() - t0
    total_prints = sum(sum(rows[t]["prints"]) for t in tickers)
    print(f"   {total_prints:,} prints read and processed in {elapsed:.0f}s")

    print("\n1. The tape on the ladder (per session medians; shares are of all prints)")
    print(f"   {'instrument':<8}{'price':>9}{'prints':>10}{'eligible':>10}{'on ladder':>11}{'sub-penny':>11}")
    for t in sorted(tickers, key=lambda t: _median(rows[t]["price"])):
        r = rows[t]
        prints, elig, on = sum(r["prints"]), sum(r["eligible"]), sum(r["on_ladder"])
        print(f"   {t:<8}{_median(r['price']):>9.2f}{_median(r['prints']):>10,.0f}"
              f"{elig / prints:>10.1%}{on / prints:>11.1%}{(elig - on) / elig:>11.1%}")
    print("   eligible = can set the last sale; on ladder = eligible and a state of the quoting "
          "ladder;\n   sub-penny = eligible prints that are NOT ladder states, as a share of eligible "
          "prints")

    print("\n2. Path statistics in ticks, on-ladder eligible prints (per session medians)")
    print(f"   {'instrument':<8}{'unchanged':>10}{'V1':>9}{'V2':>10}{'V2/V1':>8}{'efficiency':>11}"
          f"{'reversal':>9}{'max jump':>9}")
    for t in sorted(tickers, key=lambda t: _median(rows[t]["price"])):
        r = rows[t]
        print(f"   {t:<8}{_median(r['zero_share']):>10.1%}{_median(r['v1']):>9,.0f}"
              f"{_median(r['v2']):>10,.0f}{_median(r['msj']):>8.2f}{_median(r['efficiency']):>11.4f}"
              f"{_median(r['reversal']):>9.3f}{_median(r['max_jump']):>9.0f}")
    print("   unchanged = share of successive prints at the same tick; reversal = share of "
          "non-zero moves that reverse the previous one (0.5 for a random walk)")

    print("\n3. Event clocks: events per session, summed over instruments then averaged over "
          "sessions, by threshold in ticks")
    sessions = len(days)
    print(f"   {'clock':<22}" + "".join(f"{h:>11}" for h in THRESHOLDS))
    for kind in (DISPLACEMENT, VIRTUAL, DIRECTIONAL):
        total = sum(spectrum[kind].values())
        print(f"   {kind:<22}" + "".join(f"{c / sessions:>11,.0f}" for c in total))
        print(f"   {'  N(h) / N(2h)':<22}" + "".join(f"{a / b:>11.2f}" for a, b in zip(total, total[1:])))
    disp = sum(spectrum[DISPLACEMENT].values())
    per = exposure / np.maximum(disp, 1)
    print(f"   {'session s per event':<22}" + "".join(f"{x:>11.1f}" for x in per)
          + "   (displacement clock: pooled session seconds divided by pooled events; "
            "not the mean time between events)")
    print("   a driftless diffusion gives N(h)/N(2h) = 4; bid-ask bounce inflates the count at "
          "one tick")

    print("\n4. Tick-direction dynamics: bits per non-zero move on held-out sessions "
          "(lower is better; 1.000 is a coin flip)")
    half = len(days) // 2
    train_days, test_days = days[:half], days[half:]
    print(f"   fitted on {train_days[0]} to {train_days[-1]}, scored on {test_days[0]} to "
          f"{test_days[-1]}, per instrument")
    print(f"   {'instrument':<8}" + "".join(f"{'order ' + str(o):>10}" for o in ORDERS)
          + f"{'moves scored':>14}{'P(reverse)':>12}")
    wins = Counter()
    for t in sorted(tickers, key=lambda t: _median(rows[t]["price"])):
        bits, scored, prev = [], 0, float("nan")
        for order in ORDERS:
            tr = sum((counts[t][d, order] for d in train_days if (d, order) in counts[t]
                      and len(counts[t][d, order])), np.zeros((2 ** order, 2)))
            te = sum((counts[t][d, order] for d in test_days if (d, order) in counts[t]
                      and len(counts[t][d, order])), np.zeros((2 ** order, 2)))
            bits.append(loglik_bits(tr, te))
            if order == 1:
                scored = int(te.sum())
                prev = float((te[0, 1] + te[1, 0]) / te.sum()) if te.sum() else float("nan")
        if not any(b != b for b in bits):
            wins[int(np.argmin(bits))] += 1
        print(f"   {t:<8}" + "".join(f"{b:>10.4f}" for b in bits) + f"{scored:>14,}{prev:>12.3f}")
    print("   best model by instrument: "
          + ", ".join(f"order {o}: {wins[o]}" for o in ORDERS))
    print("   likelihoods here are float64 sums over 10^4 to 10^6 moves; the differences between "
          "orders are far larger than rounding")

    print("\n5. Float64 against exact discrete-log states (one basis point per state, anchored "
          "at the session's first print)")
    prints = sum(v[0] for v in float_diff.values())
    wrong = sum(v[1] for v in float_diff.values())
    ties = sum(v[2] for v in float_diff.values())
    names = sum(1 for v in float_diff.values() if v[1])
    print(f"   {wrong:,} of {prints:,} eligible prints get a different state from float64 "
          f"floor(log(p/p0)/log q), on {names} of {len(tickers)} instruments")
    print(f"   {ties:,} of those are exact ties (the price ratio is exactly a grid point)")
    worst = sorted(float_diff.items(), key=lambda kv: -kv[1][1])[:5]
    print("   most affected: " + ", ".join(f"{t} {v[1]:,} ({v[1] / v[0]:.2%})" for t, v in worst if v[1]))


if __name__ == "__main__":
    main(*sys.argv[1:])
