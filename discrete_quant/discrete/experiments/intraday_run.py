"""Run the intraday walk-forward experiment I1 (see ``intraday_design``).

    discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.experiments.intraday_run [data_dir] [--holdout] [--json FILE]

Without ``--holdout`` the holdout days are not loaded.
"""

import json
import os
import sys
import time
import warnings

import numpy as np

from ..clocks import DIRECTIONAL, DISPLACEMENT
from ..intraday import load_quotes, load_session, session_files, tick_path, us_equity_registry
from ..native import auto
from ..storage import file_digest, run_manifest
from . import design as D
from . import intraday_design as I
from .run import _fmt_ci, _ic, _interval_only, _plain, record_holdout_run

NAN = float("nan")
warnings.filterwarnings("ignore", category=RuntimeWarning)


def _log(x):
    return float(np.log(x)) if x > 0 else NAN


def bucket_features(session, quotes, registry):
    """One dict per half-hour bucket of a session; NaN where undefined."""
    times, ticks = tick_path(session, registry)
    q_time, bid, ask = quotes
    rows = []
    for b in range(I.BUCKETS):
        start = session.open_time + b * I.BUCKET_SECONDS
        end = start + I.BUCKET_SECONDS
        row = {name: NAN for name in I.BASELINE + I.DISCRETE + ["log_price"]}
        if end > session.close_time:                  # the session has closed (half day): no bucket
            rows.append(row)
            continue
        lo, hi = np.searchsorted(session.time, [start, end])
        row["log_prints"] = _log(hi - lo)
        if hi - lo >= 2:
            inside_t, inside_u = session.time[lo:hi], session.units[lo:hi]
            # last eligible print at each minute end; the first value is the first print
            idx = np.searchsorted(inside_t, start + I.BAR_SECONDS * np.arange(I.BUCKET_SECONDS // I.BAR_SECONDS + 1),
                                  side="left") - 1
            closes = np.log(inside_u[np.maximum(idx, 0)].astype(float))
            r1 = np.diff(closes)
            r5 = np.diff(closes[::5])
            row["log_rv_1min"] = _log(float(np.sqrt((r1 * r1).sum())))
            row["log_rv_5min"] = _log(float(np.sqrt((r5 * r5).sum())))
            row["log_mean_abs_return"] = _log(float(np.abs(r1).mean()))
            row["log_price"] = float(closes[-1] - np.log(10000.0))
        qa, qb = np.searchsorted(q_time, [start, end])
        if qb > qa:
            b_, a_ = bid[qa:qb].astype(float), ask[qa:qb].astype(float)
            ok = (a_ > b_) & (b_ > 0)
            if ok.any():
                row["log_spread"] = _log(float(np.mean(2 * (a_[ok] - b_[ok]) / (a_[ok] + b_[ok]))))
        lo, hi = np.searchsorted(times, [start, end])
        path = ticks[lo:hi]
        if len(path) >= 2:
            s = auto.path_summary(path)                   # exact integer statistics
            row["log_v1"], row["log_v2"] = _log(s["v1"]), _log(s["v2"])
            nonzero = s["up_moves"] + s["down_moves"]
            row["zero_move_share"] = 1 - nonzero / (len(path) - 1)
            if nonzero >= 2:
                row["reversal_rate"] = s["reversals"] / (nonzero - 1)
            for h in I.DISPLACEMENT_TICKS:
                row[f"log_displacement_events_{h}"] = float(np.log1p(auto.event_count(path, DISPLACEMENT, h)))
            for h in I.DIRECTIONAL_TICKS:
                row[f"log_directional_events_{h}"] = float(np.log1p(auto.event_count(path, DIRECTIONAL, h)))
        rows.append(row)
    return rows


def build(data_dir, days):
    """{(ticker, day): bucket rows} for the given days only."""
    files = session_files(data_dir)
    registry = us_equity_registry(min(days))
    out = {}
    for ticker in I.TICKERS:
        for day in days:
            path = files.get((ticker, day))
            if path is None:
                raise ValueError(f"no trade file for {ticker} on {day}")
            session = load_session(path, ticker, day, registry)
            quotes = load_quotes(path.replace("trades_", "quotes_"), day)
            out[ticker, day] = bucket_features(session, quotes, registry)
    return out


def design_rows(buckets, days):
    """Rows (bucket b -> label from bucket b + 1) for each day in ``days``,
    with the earlier-days control computed from days before it."""
    ordered = sorted({d for _, d in buckets})
    rows = {}
    for day in days:
        earlier = [d for d in ordered if d < day]
        out = []
        for ticker in I.TICKERS:
            today = buckets[ticker, day]
            for b in range(I.BUCKETS - 1):
                past = [buckets[ticker, d][b + 1]["log_rv_1min"] for d in earlier]
                past = [v for v in past if v == v]
                x = today[b]
                control = [float(np.mean(past)) if past else NAN, x["log_price"]]
                control += [1.0 if b == k else 0.0 for k in range(1, I.BUCKETS - 1)]
                out.append(([x[f] for f in I.BASELINE], [x[f] for f in I.DISCRETE], control,
                            today[b + 1]["log_rv_1min"]))
        base = np.array([r[0] for r in out]); disc = np.array([r[1] for r in out])
        ctrl = np.array([r[2] for r in out]); y = np.array([r[3] for r in out])
        ok = ~(np.isnan(base).any(axis=1) | np.isnan(disc).any(axis=1) | np.isnan(ctrl).any(axis=1)
               | np.isnan(y))
        rows[day] = (base, disc, ctrl, y, ok)
    return rows


def main(argv):
    holdout = "--holdout" in argv
    json_path = argv[argv.index("--json") + 1] if "--json" in argv else None
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--json")]
    data_dir = args[0] if args else "discrete_quant/discrete/data_ticks"
    print(f"INTRADAY WALK-FORWARD EXPERIMENT I1, design {I.DESIGN_TAG}"
          + ("  (HOLDOUT EVALUATED)" if holdout else ""))
    if holdout:
        record_holdout_run(I.DESIGN_TAG, repeat="--repeat-holdout" in argv)
    all_days = sorted({d for t, d in session_files(data_dir) if t == I.TICKERS[0]})
    parts = I.partitions(all_days)
    shown = ["train", "validation"] + (["holdout"] if holdout else [])
    days = [d for p in shown for d in parts[p]]
    t0 = time.perf_counter()
    buckets = build(data_dir, days)
    rows = design_rows(buckets, days[1:])                 # the first day only supplies the control
    parts["train"] = parts["train"][1:]
    print(f"   {len(I.TICKERS)} instruments ({', '.join(I.TICKERS)}), {len(days)} sessions loaded "
          f"({days[0]} to {days[-1]}), {I.BUCKETS} half-hour buckets; features in "
          f"{time.perf_counter() - t0:.0f}s")
    print("   rows used (all features, controls and label present): "
          + ", ".join(f"{p} {sum(int(rows[d][4].sum()) for d in parts[p])} over {len(parts[p])} days"
                      for p in shown))
    out = {"features": {}, "endpoint": {}, "tickers": list(I.TICKERS)}
    print(f"\n   mean over days of the rank correlation with the label, pooled across instruments and buckets")
    print(f"   {'feature':<30}{'set':<10}{'train':>9}   " + "".join(f"{p:<28}" for p in shown[1:]))
    for kind, names, col in (("baseline", I.BASELINE, 0), ("discrete", I.DISCRETE, 1)):
        for j, f in enumerate(names):
            cells = {p: [_ic(rows[d][col][:, j], rows[d][3]) for d in parts[p]] for p in shown}
            res = {p: D.block_bootstrap(cells[p], block=I.BOOTSTRAP_BLOCK) for p in shown[1:]}
            print(f"   {f:<30}{kind:<10}{np.nanmean(cells['train']):>+9.4f}   "
                  + "".join(f"{_fmt_ci(res[p]):<28}" for p in shown[1:]))
            out["features"][f] = {"set": kind, "train": float(np.nanmean(cells["train"])), **res}

    one = lambda x: np.column_stack([np.ones(len(x)), x])

    def stack(day_list, full):
        xs, ys = [], []
        for d in day_list:
            base, disc, ctrl, y, ok = rows[d]
            xs.append(np.column_stack([ctrl, base] + ([disc] if full else []))[ok])
            ys.append(y[ok])
        return xs, ys

    print("\n   primary endpoint: squared error with baseline features and controls, and with the "
          "discrete family added, as shares of the intercept-only model's error")
    runs = [("validation", parts["train"], parts["validation"])]
    if holdout:
        runs.append(("holdout", parts["train"] + parts["validation"], parts["holdout"]))
    for label, fit_days, eval_days in runs:
        errors = {}
        for full in (False, True):
            xs, ys = stack(fit_days, full)
            beta, *_ = np.linalg.lstsq(one(np.vstack(xs)), np.concatenate(ys), rcond=None)
            ex, ey = stack(eval_days, full)
            errors[full] = [float(((y - one(x) @ beta) ** 2).sum()) for x, y in zip(ex, ey)]
            mean_fit = float(np.concatenate(ys).mean())
            null = [float(((y - mean_fit) ** 2).sum()) for y in ey]
        gain = [b - f for b, f in zip(errors[False], errors[True])]
        res = D.block_bootstrap_ratio(gain, null, block=I.BOOTSTRAP_BLOCK)
        base_share, full_share = sum(errors[False]) / sum(null), sum(errors[True]) / sum(null)
        print(f"   {label:<11} baseline {base_share:.4f}, with discrete {full_share:.4f}; reduction "
              f"{_fmt_ci(res)} over {len(eval_days)} days")
        per_day = ", ".join(f"{g / n:+.4f}" for g, n in zip(gain, null))
        print(f"   {'':<11} by day: {per_day}")
        out["endpoint"][label] = {"baseline": base_share, "full": full_share, "reduction": res,
                                  "by_day": [g / n for g, n in zip(gain, null)]}
    if json_path:
        files = session_files(data_dir)
        out["manifest"] = run_manifest(
            datasets={os.path.basename(f): file_digest(f)
                      for t in I.TICKERS for d in days
                      for f in (files[t, d], files[t, d].replace("trades_", "quotes_"))},
            rules_version=us_equity_registry(min(days)).version,
            feature_spec={"design": I.DESIGN_TAG, "baseline": I.BASELINE, "controls": I.CONTROLS,
                          "discrete": I.DISCRETE, "bucket_seconds": I.BUCKET_SECONDS,
                          "bar_seconds": I.BAR_SECONDS},
            timezone="tick times are UTC epoch seconds; sessions are 09:30-16:00 America/New_York",
            sessions="one regular session per instrument and day; every statistic resets at the open",
            partitions={"train_days": I.TRAIN_DAYS, "validation_days": I.VALIDATION_DAYS,
                        "holdout_days": I.HOLDOUT_DAYS, "holdout_evaluated": holdout})
        with open(json_path, "w") as fh:
            json.dump(_plain(out), fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
