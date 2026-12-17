"""Frozen design of the intraday walk-forward experiment (I1).

Question: for the next half hour's realised volatility of a US equity, do
statistics of the trade path in ticks add anything to the usual calendar-bar
statistics of the current half hour?

  * data: trade ticks and one-minute quote bars for the instruments in
    TICKERS over the SESSIONS trading days present in the data directory
    (fetched by tools/fetch_ticks.R; the instruments are those whose fetch
    had completed when this design was frozen, a matter of download order,
    not of results);
  * unit: instrument x day x half-hour bucket of the regular session; the
    features come from one bucket, the label from the next. Nothing crosses
    a session boundary;
  * label: log realised volatility of the next bucket, from one-minute log
    returns of the last eligible print;
  * baseline features, current bucket: log realised volatility from one-
    and five-minute returns, log mean absolute one-minute return, log number
    of eligible prints, log mean relative quoted spread;
  * controls, in both models: the instrument's mean label for the same
    bucket over all earlier days in the sample, log price, and an indicator
    per bucket;
  * discrete family, current bucket, from the path of on-ladder eligible
    prints in tick coordinates: log V1, log V2, reversal rate, share of
    prints with no price change, and log(1 + count) of displacement events
    at 2, 4 and 8 ticks and of directional-change events at 4 and 8 ticks;
  * partitions by day, in order: TRAIN_DAYS, then VALIDATION_DAYS, then
    HOLDOUT_DAYS. The first day only supplies the earlier-days control. Each
    day's control uses earlier days only. Models are pooled least squares;
    the validation model is fitted on train, the holdout model on train and
    validation;
  * primary endpoint: (error with baseline features - error with the
    discrete family added) / error of the intercept-only model, out of
    sample, with a bootstrap interval that resamples days. With five days in
    a partition that interval is indicative only;
  * the holdout is evaluated once, from a committed tree, and logged.

intraday-v2 differs from intraday-v1 in one respect: sessions end at the
exchange's actual close. 27 November 2026 closed at 13:00; v1 built buckets
to 16:00 on that day from late-reported prints (14 training rows). The
holdout days are the same as v1's and have been seen: v2 is a corrected
re-estimate.
"""

TICKERS = ("F", "T", "PFE", "INTC", "BAC", "KO", "CSCO", "XOM", "JPM", "DIS")
SESSIONS = 20
TRAIN_DAYS, VALIDATION_DAYS, HOLDOUT_DAYS = 10, 5, 5
BUCKET_SECONDS = 1800
BUCKETS = 13
BAR_SECONDS = 60
DISPLACEMENT_TICKS = (2, 4, 8)
DIRECTIONAL_TICKS = (4, 8)
BOOTSTRAP_BLOCK = 1
DESIGN_TAG = "intraday-v2"

BASELINE = ["log_rv_1min", "log_rv_5min", "log_mean_abs_return", "log_prints", "log_spread"]
CONTROLS = ["earlier_days_label", "log_price"]          # plus one indicator per bucket
DISCRETE = (["log_v1", "log_v2", "reversal_rate", "zero_move_share"]
            + [f"log_displacement_events_{h}" for h in DISPLACEMENT_TICKS]
            + [f"log_directional_events_{h}" for h in DIRECTIONAL_TICKS])


def partitions(days):
    """Chronological day lists. ``days`` must be the SESSIONS sorted days."""
    days = sorted(days)
    if len(days) != SESSIONS:
        raise ValueError(f"expected {SESSIONS} sessions, got {len(days)}")
    a, b = TRAIN_DAYS, TRAIN_DAYS + VALIDATION_DAYS
    return {"train": days[:a], "validation": days[a:b], "holdout": days[b:]}
