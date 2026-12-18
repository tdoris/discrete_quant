"""Finite-state dynamics on real daily data (section 8).

State: the direction of each day's exact adjusted return, U / F / D (F is an
exactly unchanged adjusted price, decided on the rational return, not on a
tolerance). For every instrument, Markov models of order 1 to 3 are fitted on
the first half of the sample and scored on the second half by the exact
probability they assign to what happened. The same comparison is made with
float64 log-likelihoods to see whether rounding ever changes which model wins.

This is a baseline for the walk-forward experiments, not evidence of
predictability: the benchmark to beat is the model that ignores the past.

    discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_dynamics [data_dir]
"""

import math
import sys
import time
from collections import Counter

from .dynamics import HoldingTimes, SubsequenceCounter, TransitionCounts, word_counts
from .rational import Rational
from .real_parity import describe_panel
from .realdata import aligned_universe

STATES = ("U", "F", "D")
ORDERS = (1, 2, 3)
ALPHA = Rational(1)
START = max(ORDERS)


def directions(gross):
    return ["U" if g > 1 else "D" if g < 1 else "F" for g in gross]


def marginal_likelihood(train, test):
    """The order-0 benchmark: smoothed state frequencies, ignoring the past."""
    freq = Counter(train)
    value = Rational(1)
    for s in test[START:]:
        value = value * (ALPHA + freq[s]) / (ALPHA * len(STATES) + len(train))
    return value


def float_loglik(model, test):
    total = 0.0
    for t in range(START, len(test)):
        n = model.counts[(tuple(test[t - model.order:t]), test[t])]
        total += math.log((1.0 + n) / (3.0 + model.context_totals[tuple(test[t - model.order:t])]))
    return total


def main(data_dir="discrete_quant/discrete/data"):
    try:
        series, dates, failures, partial = aligned_universe(data_dir)
    except ValueError as exc:
        sys.exit(f"cannot run: {exc}")
    tickers = sorted(series)
    print("FINITE-STATE DYNAMICS ON REAL DAILY DATA")
    describe_panel(data_dir, series, dates, failures, partial)
    seqs = {t: directions(series[t].gross) for t in tickers}
    n = len(dates) - 1
    half = n // 2

    pooled = TransitionCounts(STATES)
    holding = HoldingTimes(STATES)
    words, motifs = Counter(), Counter()
    for t in tickers:
        for s in seqs[t]:
            pooled.update(s)
            holding.update(s)
        pooled.reset()
        holding.reset()                     # no transition or run spans two instruments
        words.update(word_counts(seqs[t], 2))
        motifs.update(SubsequenceCounter.from_sequence(seqs[t], STATES, 2).counts)
    print(f"\n1. Pooled first-order transitions of daily direction ({pooled.total:,} transitions)")
    print(f"   {'from / to':<12}" + "".join(f"{s:>22}" for s in STATES))
    for a in STATES:
        cells = [f"{pooled.count(a, b):,} ({pooled.probability(a, b).to_float():.4f})" for b in STATES]
        print(f"   {a:<12}" + "".join(f"{c:>22}" for c in cells))
    matrix = pooled.matrix()
    pi = matrix.stationary()
    print("   exact stationary distribution: "
          + ", ".join(f"{s} {p.to_float():.6f}" for s, p in zip(STATES, pi))
          + f"  (rationals with {max(p.den.bit_length() for p in pi)}-bit denominators)")
    t0 = time.perf_counter()
    p20 = matrix.power(20)
    t_pow = time.perf_counter() - t0
    lo, hi = matrix.power_bounds(250, 10**30)
    width = max(h - l for rl, rh in zip(lo, hi) for l, h in zip(rl, rh))
    print(f"   exact 20-day matrix: denominators up to "
          f"{max(x.den.bit_length() for r in p20.rows for x in r):,} bits ({t_pow:.3f}s); "
          f"250-day matrix by certified fixed point at 30 digits: bounds differ by at most {width} units")
    gap = max(abs(p20.rows[i][j] - pi[j]).to_float() for i in range(3) for j in range(3))
    print(f"   after 20 days the starting state changes any probability by at most {gap:.1e}")

    print("\n2. Run lengths (consecutive days in one direction) and two-day patterns, pooled")
    for s in STATES:
        hist = holding.histogram[s]
        print(f"   {s}: {holding.runs(s):,} completed runs, mean {holding.mean(s).to_float():.4f} days, "
              f"longest {max(hist)}; runs of 5+ days: {holding.survival(s, 5).to_float():.4f}")
    print(f"   censored runs (open at the end of an instrument's sample): {len(holding.censored)}")
    ud, du = words[("U", "D")], words[("D", "U")]
    uu, dd = words[("U", "U")], words[("D", "D")]
    print(f"   consecutive pairs: UU {uu:,}  DD {dd:,}  UD {ud:,}  DU {du:,}; "
          f"ordered (not necessarily adjacent) pairs: UD {motifs[('U', 'D')]:,}  DU {motifs[('D', 'U')]:,}")

    print(f"\n3. Which model predicts the second half best? Fitted on days 1-{half}, scored on "
          f"days {half + START + 1}-{n}, per instrument")
    t0 = time.perf_counter()
    winners, float_winners, disagreements, closest = Counter(), Counter(), 0, None
    beats = Counter()
    for t in tickers:
        train, test = seqs[t][:half], seqs[t][half:]
        models = {m: TransitionCounts.from_sequence(train, STATES, m) for m in ORDERS}
        exact = {0: marginal_likelihood(train, test)}
        exact.update({m: models[m].likelihood_from(test, ALPHA, START) for m in ORDERS})
        best = max(exact, key=lambda m: exact[m])
        winners[best] += 1
        for m in ORDERS:
            beats[m] += exact[m] > exact[0]
        freq = Counter(train)
        fl = {0: sum(math.log((1.0 + freq[s]) / (3.0 + len(train))) for s in test[START:])}
        fl.update({m: float_loglik(models[m], test) for m in ORDERS})
        fbest = max(fl, key=lambda m: fl[m])
        float_winners[fbest] += 1
        disagreements += fbest != best
        ranked = sorted(exact.values(), reverse=True)
        ratio = (ranked[0] / ranked[1]).to_float()
        if closest is None or ratio < closest[0]:
            closest = (ratio, t)
    t_like = time.perf_counter() - t0
    print(f"   {'model':<34}{'wins (exact)':>14}{'wins (float64)':>16}{'beats order 0':>16}")
    for m in (0,) + ORDERS:
        label = "order 0 (ignores the past)" if m == 0 else f"order {m} Markov"
        print(f"   {label:<34}{winners[m]:>14}{float_winners[m]:>16}"
              + (f"{beats[m]:>16}" if m else f"{'-':>16}"))
    print(f"   float64 log-likelihood picks a different winner from the exact comparison in "
          f"{disagreements} of {len(tickers)} instruments")
    print(f"   closest exact call: likelihood ratio of best to second best {closest[0]:.6f} ({closest[1]})")
    print(f"   time: exact likelihoods {t_like:.1f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
