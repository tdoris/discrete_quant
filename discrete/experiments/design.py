"""Frozen design of the Track B walk-forward experiments.

Everything that could be tuned is fixed here, in code, and committed before
the holdout partition is evaluated. Changing any of it after the holdout has
been looked at invalidates the holdout.

Common to all experiments
  * the same panel, calendar, rebalance dates and labels for baseline and
    discrete feature sets;
  * features use only the LOOKBACK days up to and including a rebalance date,
    labels only the days after it;
  * rebalance dates are STEP days apart; partitions are chronological (train,
    validation, holdout), and enough rebalance dates are dropped at the start
    of validation and of holdout that no label window in one partition
    overlaps a label window in the next, plus one more (the embargo);
  * where the label horizon is longer than STEP (B1), labels within a
    partition overlap, and the bootstrap block is lengthened to cover it;
  * bins and normalisations are fitted on training dates only;
  * the primary endpoint of each experiment is the reduction in out-of-sample
    squared error when the discrete feature family is ADDED to the baseline
    features, with a moving-block bootstrap interval over rebalance dates;
  * models for validation are fitted on train; models for holdout on
    train + validation.

Standard library only, so the design and its tests run anywhere.
"""

import random

LOOKBACK = 120            # trading days of history behind every feature
HORIZON = 20              # label horizon for instrument and relative-return labels
PAIR_HORIZON = 60         # label horizon for future pair correlation
SPLIT = (0.50, 0.25, 0.25)
STEP = 20                 # trading days between rebalance dates
EMBARGO = 1               # extra rebalance dates dropped beyond those that would overlap
STATE_Q = (1001, 1000)    # log-state grid: ten basis points per state
EVENT_THRESHOLDS = (8, 16, 32)       # states
QUANT_SCALE = 10**8       # integer return scale for ordinal and count features
N_PAIRS = 3000            # seeded random sample of pairs
PAIR_SEED = 20261217
BOOTSTRAP_BLOCK = 3       # rebalance dates per block (B2, B3, B4)
PAIR_BOOTSTRAP_BLOCK = 6  # B1: 60-day labels on a 20-day step overlap two dates each way
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 1
CONFIDENCE = 0.95
PRIMARY_ENDPOINTS = 4     # B1..B4; Bonferroni level is 1 - (1 - CONFIDENCE) / 4
SELECTION_FRACTION = 0.10     # B1: top decile of pairs
B4_CORRELATION_FRACTION = 0.20  # B4: pairs in the top fifth by lookback correlation

FEATURES = {
    "B1": {
        "label": f"Pearson correlation of the pair over the next {PAIR_HORIZON} days",
        "baseline": ["pearson", "spearman", "residual_corr"],
        "discrete": ["kendall_tau_b", "direction_agreement", "band_mutual_info", "band_total_variation"],
    },
    "B2": {
        "label": f"log realised volatility over the next {HORIZON} days",
        "baseline": ["log_realised_vol", "log_realised_vol_20d", "log_mean_abs_return", "abs_trend",
                     "lag1_autocorr"],
        "discrete": ["log_v1", "log_v2", "efficiency", "reversal_rate", "log_mean_square_jump",
                     "log_max_jump"],
    },
    "B3": {
        "label": f"log realised volatility over the next {HORIZON} days",
        # calendar bars at several scales, so that the event clocks are compared
        # with multiscale calendar sampling and not with a single estimator
        "baseline": ["log_realised_vol", "log_realised_vol_20d", "log_mean_abs_return",
                     "log_vol_5day_bars"],
        "discrete": ["log_displacement_events_8", "log_displacement_events_16",
                     "log_displacement_events_32", "log_directional_events_16",
                     "log_directional_events_32"],
    },
    "B4": {
        "label": f"relative log return (x minus y) over the next {HORIZON} days",
        "baseline": ["ratio_zscore", "hedge_residual_zscore"],
        "discrete": ["state_distance_z", "relative_efficiency", "relative_reversal_rate"],
    },
}


def rebalance_points(n_returns, lookback, horizon, step=STEP):
    """Indices t such that features use returns [t - lookback, t) and the label
    uses returns [t, t + horizon)."""
    return list(range(lookback, n_returns - horizon + 1, step))


def split_points(points, horizon, split=SPLIT, embargo=EMBARGO):
    """Chronological train / validation / holdout.

    At each boundary the later partition loses the rebalance dates whose label
    window would overlap the last label window of the earlier partition, and
    ``embargo`` more.
    """
    n = len(points)
    a = int(n * split[0])
    b = int(n * (split[0] + split[1]))

    def later(start, previous_last):
        clear = [t for t in points[start:] if t >= previous_last + horizon]
        return clear[embargo:]

    train = points[:a]
    if not train:
        raise ValueError("not enough rebalance dates for three partitions")
    validation = [t for t in later(a, train[-1]) if t < points[b]] if b < n else []
    if not validation:
        raise ValueError("not enough rebalance dates for three partitions")
    holdout = later(b, validation[-1])
    if not holdout:
        raise ValueError("not enough rebalance dates for three partitions")
    return {"train": train, "validation": validation, "holdout": holdout}


def ranks(values):
    """Average ranks (1-based), ties sharing the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def rank_ic(feature, target):
    """Spearman rank correlation, ignoring positions where either is None or
    NaN. None if fewer than three usable points or either side is constant."""
    pairs = [(f, t) for f, t in zip(feature, target)
             if f is not None and t is not None and f == f and t == t]
    if len(pairs) < 3:
        return None
    rf, rt = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    n = len(pairs)
    mf, mt = sum(rf) / n, sum(rt) / n
    sff = sum((a - mf) ** 2 for a in rf)
    stt = sum((b - mt) ** 2 for b in rt)
    if sff == 0 or stt == 0:
        return None
    return sum((a - mf) * (b - mt) for a, b in zip(rf, rt)) / (sff * stt) ** 0.5


def block_bootstrap(values, level=CONFIDENCE, block=BOOTSTRAP_BLOCK,
                    resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Mean of a date-ordered series with a moving-block bootstrap interval.
    Returns (mean, low, high). Deterministic for a given seed."""
    values = [v for v in values if v is not None and v == v]
    n = len(values)
    if n == 0:
        return None
    mean = sum(values) / n
    block = min(block, n)
    starts = n - block + 1
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        sample = []
        while len(sample) < n:
            s = rng.randrange(starts)
            sample.extend(values[s:s + block])
        means.append(sum(sample[:n]) / n)
    means.sort()
    tail = (1 - level) / 2
    lo = means[int(tail * resamples)]
    hi = means[min(resamples - 1, int((1 - tail) * resamples))]
    return mean, lo, hi


def bonferroni_level(tests=PRIMARY_ENDPOINTS, level=CONFIDENCE):
    return 1 - (1 - level) / tests
