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

Version 2 (this file). Version 1 was frozen at commit f247e3f9 and its
holdout was evaluated once. A review then found that version 1 chose its
universe with information from the whole sample (a balanced panel of
instruments with complete histories). Version 2 changes, and only changes:

  * universe: at each rebalance date, the instruments known to be index
    members at that date (latest membership snapshot on or before it) that
    have a close on every day of the lookback. Instruments that later leave
    the index or stop trading are included while they qualify. A label is
    missing, and the row dropped, if the instrument stops trading inside the
    label window: delisting returns are not modelled;
  * the primary endpoint is computed as one ratio, (mean baseline error -
    mean error with the discrete family) / mean label variance, and its
    interval resamples dates for numerator and denominator together, so the
    interval is for the number displayed;
  * intervals are not reported when there are fewer than two blocks of dates;
    the B1 block is 4 dates rather than 6 so that its 10 or 11 evaluation
    dates give an interval at all. A block of 4 still spans the three dates
    whose 60-day labels overlap, but an interval from so few dates is weakly
    calibrated and is to be read as indicative only;
  * pre-specified secondary analyses: the same endpoint with sector and
    liquidity controls added to both models, and (B1, B4) turnover and a
    trading-cost assumption;
  * only the partitions being evaluated are featurised, labelled or
    summarised.

Feature lists, horizons, lookback, step, split, thresholds, seeds and the
other bootstrap block are unchanged from version 1. The same calendar period forms
the holdout, and version 1's holdout results for that period have been seen.
The version 2 holdout is therefore a corrected re-estimate, not a fresh
out-of-sample test.

Version 3 (this file) follows a third review, which found remaining ways for
later information to reach earlier dates in version 2. It changes, and only
changes:

  * an instrument is no longer dropped everywhere because of something that
    happens to it later: a gap in its dates ends its series at the gap, and a
    return that does not reconcile is unusable only in windows containing it;
  * index membership uses the snapshot table itself, so a gap in membership
    is respected;
  * the market return and the training population for the magnitude bands
    use index members as known at each date, not every instrument in the file;
  * pairs are chosen by a hash of the two tickers (one pair in PAIR_ONE_IN),
    so whether a pair is in the sample does not depend on which other
    instruments exist;
  * predictions are made wherever the features exist, and selections for the
    trading and pair-selection illustrations are made before any label is
    looked at. The trading illustration is accounted in cash: simple returns,
    holdings that drift, cost on the notional actually traded; an instrument
    that stops trading inside the holding period is carried at zero return
    and counted;
  * the sector control is today's classification applied to every date and is
    labelled retrospective.

As with version 2, the holdout period is the same and has been seen: the
version 3 holdout is a corrected re-estimate, not a fresh test.

Standard library only, so the design and its tests run anywhere.
"""

import random

DESIGN_VERSION = 3
COST_BPS_PER_SIDE = 5     # assumed cost of trading one leg once, in basis points of notional
LOOKBACK = 120            # trading days of history behind every feature
HORIZON = 20              # label horizon for instrument and relative-return labels
PAIR_HORIZON = 60         # label horizon for future pair correlation
SPLIT = (0.50, 0.25, 0.25)
STEP = 20                 # trading days between rebalance dates
EMBARGO = 1               # extra rebalance dates dropped beyond those that would overlap
STATE_Q = (1001, 1000)    # log-state grid: ten basis points per state
EVENT_THRESHOLDS = (8, 16, 32)       # states
QUANT_SCALE = 10**8       # integer return scale for ordinal and count features
PAIR_ONE_IN = 58          # a pair is sampled if its ticker hash is 0 modulo this (about 3,000 pairs)
PAIR_SEED = 20261217
BOOTSTRAP_BLOCK = 3       # rebalance dates per block (B2, B3, B4)
PAIR_BOOTSTRAP_BLOCK = 4  # B1: 60-day labels on a 20-day step overlap two dates each way (v1: 6)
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


def _block_samples(n, block, resamples, seed):
    """Index lists of length n built from moving blocks. Deterministic."""
    starts = n - block + 1
    rng = random.Random(seed)
    for _ in range(resamples):
        sample = []
        while len(sample) < n:
            s = rng.randrange(starts)
            sample.extend(range(s, s + block))
        yield sample[:n]


def _interval(stats, level):
    stats = sorted(stats)
    tail = (1 - level) / 2
    return stats[int(tail * len(stats))], stats[min(len(stats) - 1, int((1 - tail) * len(stats)))]


def block_bootstrap(values, level=CONFIDENCE, block=BOOTSTRAP_BLOCK,
                    resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Mean of a date-ordered series with a moving-block bootstrap interval.
    Returns (mean, low, high). Deterministic for a given seed.

    Missing values (None, NaN) are dropped first, which closes the gap they
    leave: blocks then span dates that were not adjacent. With fewer than two
    blocks of values the resamples are (nearly) all the same sample, so no
    interval is given: low and high are None.
    """
    values = [v for v in values if v is not None and v == v]
    n = len(values)
    if n == 0:
        return None
    mean = sum(values) / n
    if n < 2 * block:
        return mean, None, None
    means = [sum(values[i] for i in idx) / n for idx in _block_samples(n, block, resamples, seed)]
    return (mean,) + _interval(means, level)


def block_bootstrap_ratio(numerators, denominators, level=CONFIDENCE, block=BOOTSTRAP_BLOCK,
                          resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """sum(numerators) / sum(denominators) over dates, with a moving-block
    bootstrap interval in which each resample draws the same dates for both.
    Returns (ratio, low, high); low and high are None with fewer than two
    blocks of dates. Every value must be present."""
    n = len(numerators)
    if n != len(denominators):
        raise ValueError("numerators and denominators must be aligned")
    if n == 0:
        return None
    total = sum(denominators)
    if total == 0:
        return None
    ratio = sum(numerators) / total
    if n < 2 * block:
        return ratio, None, None
    stats = []
    for idx in _block_samples(n, block, resamples, seed):
        d = sum(denominators[i] for i in idx)
        if d != 0:
            stats.append(sum(numerators[i] for i in idx) / d)
    return (ratio,) + _interval(stats, level)


def bonferroni_level(tests=PRIMARY_ENDPOINTS, level=CONFIDENCE):
    return 1 - (1 - level) / tests
