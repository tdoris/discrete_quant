"""Run the Track B walk-forward experiments B1-B4 on the real daily panel.

    discrete/.venv/bin/python -m discrete.experiments.run [data_dir] [--holdout]

Without ``--holdout`` only the train and validation partitions are evaluated.
The holdout is to be run once, after the design in ``design.py`` is committed.

For each experiment the report gives, per feature, the mean cross-sectional
rank correlation with the label on each partition, and the primary endpoint:
the change in out-of-sample squared error when the discrete feature family is
added to the baseline features (positive = lower error with the discrete
features), with a block-bootstrap interval over rebalance dates.
"""

import random
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

from ..clocks import DIRECTIONAL, DISPLACEMENT
from ..dependence import (
    DIRECTIONS, Bands, CountTable, direction, directional_agreement,
)
from ..errors import UndefinedError
from ..native import auto
from ..rational import Rational
from ..real_parity import describe_panel
from ..real_paths import exact_states
from ..realdata import aligned_universe
from ..returns import quantise_return
from . import design as D

NAN = float("nan")


# -- panel --------------------------------------------------------------------

class Panel:
    def __init__(self, data_dir):
        series, dates, failures, partial = aligned_universe(data_dir)
        self.tickers = sorted(series)
        self.dates = dates
        self.n = len(dates) - 1
        describe_panel(data_dir, series, dates, failures, partial)
        t0 = time.perf_counter()
        # exact inputs for the discrete features
        self.states = np.array([exact_states(series[t].gross) for t in self.tickers], dtype=np.int64)
        self.quant = [[quantise_return(g - 1, D.QUANT_SCALE).value for g in series[t].gross]
                      for t in self.tickers]
        # float inputs for the baselines and for every label
        self.logret = np.log(np.array([[g.to_float() for g in series[t].gross]
                                       for t in self.tickers]))
        self.market = self.logret.mean(axis=0)
        print(f"   exact log states and quantised returns prepared in {time.perf_counter() - t0:.0f}s",
              flush=True)


# -- evaluation ---------------------------------------------------------------

def _centred_ranks(x):
    """Cross-sectional ranks scaled to [-0.5, 0.5]; NaN stays NaN."""
    r = pd.Series(x).rank().to_numpy()
    n = np.count_nonzero(~np.isnan(r))
    return (r - 1) / max(n - 1, 1) - 0.5


def _ic(f, y):
    ok = ~(np.isnan(f) | np.isnan(y))
    if ok.sum() < 3:
        return NAN
    a, b = pd.Series(f[ok]).rank().to_numpy(), pd.Series(y[ok]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return NAN
    return float(np.corrcoef(a, b)[0, 1])


def _fmt_ci(res, scale=1.0, digits=4):
    if res is None:
        return "n/a"
    m, lo, hi = (v * scale for v in res)
    return f"{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def evaluate(name, feats, labels, points, horizon, holdout, extra_labels=None,
             block=D.BOOTSTRAP_BLOCK):
    """feats: {feature: {t: array}}, labels: {t: array}."""
    spec = D.FEATURES[name]
    parts = D.split_points(points, horizon)
    boot = lambda values, **kw: D.block_bootstrap(values, block=block, **kw)
    shown = ["train", "validation"] + (["holdout"] if holdout else [])
    print(f"   label: {spec['label']}")
    print("   rebalance dates: " + ", ".join(f"{p} {len(parts[p])}" for p in parts)
          + f" (holdout {'evaluated' if holdout else 'not evaluated'})")
    print(f"\n   mean rank correlation with the label (validation"
          f"{' and holdout' if holdout else ''} with {int(D.CONFIDENCE * 100)}% block-bootstrap interval)")
    print(f"   {'feature':<30}{'set':<10}{'coverage':>9}{'train':>9}   {'validation':<30}"
          + (f"{'holdout':<30}" if holdout else ""))
    for kind in ("baseline", "discrete"):
        for f in spec[kind]:
            cover = np.mean([np.mean(~np.isnan(feats[f][t])) for t in points])
            cells = {p: [_ic(feats[f][t], labels[t]) for t in parts[p]] for p in shown}
            line = f"   {f:<30}{kind:<10}{cover:>9.3f}{np.nanmean(cells['train']):>+9.4f}   "
            line += f"{_fmt_ci(boot(cells['validation'])):<30}"
            if holdout:
                line += f"{_fmt_ci(boot(cells['holdout'])):<30}"
            print(line)

    def design_matrix(t, names):
        x = np.column_stack([_centred_ranks(feats[f][t]) for f in names])
        y = labels[t] - np.nanmean(labels[t])
        return x, y

    def fit_and_score(fit_dates, eval_dates):
        everything = spec["baseline"] + spec["discrete"]
        nb = len(spec["baseline"])
        rows = {}
        for t in list(fit_dates) + list(eval_dates):
            x, y = design_matrix(t, everything)
            ok = ~(np.isnan(x).any(axis=1) | np.isnan(y))     # identical coverage for both models
            rows[t] = (x[ok], y[ok])
        xf = np.vstack([rows[t][0] for t in fit_dates])
        yf = np.concatenate([rows[t][1] for t in fit_dates])
        one = lambda x: np.column_stack([np.ones(len(x)), x])
        beta_base, *_ = np.linalg.lstsq(one(xf[:, :nb]), yf, rcond=None)
        beta_full, *_ = np.linalg.lstsq(one(xf), yf, rcond=None)
        base, full, null = [], [], []
        for t in eval_dates:
            x, y = rows[t]
            base.append(float(np.mean((y - one(x[:, :nb]) @ beta_base) ** 2)))
            full.append(float(np.mean((y - one(x) @ beta_full) ** 2)))
            null.append(float(np.mean(y ** 2)))
        return base, full, null

    print(f"\n   primary endpoint: squared error with baseline features, and with the discrete "
          f"family added")
    bonf = D.bonferroni_level()
    runs = [("validation", parts["train"], parts["validation"])]
    if holdout:
        runs.append(("holdout", parts["train"] + parts["validation"], parts["holdout"]))
    for label, fit_dates, eval_dates in runs:
        base, full, null = fit_and_score(fit_dates, eval_dates)
        gain = [(b - f) / n for b, f, n in zip(base, full, null)]
        print(f"   {label:<11} error as a share of the label's cross-sectional variance: "
              f"baseline {np.mean(base) / np.mean(null):.4f}, with discrete {np.mean(full) / np.mean(null):.4f}")
        print(f"   {'':<11} reduction from adding the discrete family, share of variance: "
              f"{_fmt_ci(boot(gain))}  "
              f"({bonf * 100:.2f}% interval {_fmt_ci(boot(gain, level=bonf))[8:]})")
    if extra_labels:
        for title, other in extra_labels.items():
            print(f"\n   secondary label: {title} (mean rank correlation)")
            for kind in ("baseline", "discrete"):
                for f in spec[kind]:
                    cells = {p: [_ic(feats[f][t], other[t]) for t in parts[p]] for p in shown}
                    print(f"   {f:<30}{kind:<10}" + "".join(
                        f"{p} {_fmt_ci(boot(cells[p]))}   " for p in shown))
    sys.stdout.flush()


# -- B2 and B3: per-instrument path and event features ------------------------

def _log(x):
    return float(np.log(x)) if x > 0 else NAN


def instrument_experiments(panel, holdout):
    points = D.rebalance_points(panel.n, D.LOOKBACK, D.HORIZON)
    m = len(panel.tickers)
    b2 = {f: {} for f in D.FEATURES["B2"]["baseline"] + D.FEATURES["B2"]["discrete"]}
    b3 = {f: {} for f in D.FEATURES["B3"]["baseline"] + D.FEATURES["B3"]["discrete"]}
    future_vol, future_ret, days_per_event = {}, {}, {h: [] for h in D.EVENT_THRESHOLDS}
    t0 = time.perf_counter()
    for t in points:
        r = panel.logret[:, t - D.LOOKBACK:t]
        rv = r.std(axis=1, ddof=1)
        b2["log_realised_vol"][t] = np.log(rv)
        b2["log_realised_vol_20d"][t] = np.log(r[:, -20:].std(axis=1, ddof=1))
        bars = r.reshape(m, D.LOOKBACK // 5, 5).sum(axis=2)
        b3["log_vol_5day_bars"][t] = np.log(bars.std(axis=1, ddof=1))
        b2["log_mean_abs_return"][t] = np.log(np.abs(r).mean(axis=1))
        b2["abs_trend"][t] = np.abs(r.sum(axis=1))
        a, b = r[:, 1:] - r[:, 1:].mean(axis=1, keepdims=True), r[:, :-1] - r[:, :-1].mean(axis=1, keepdims=True)
        b2["lag1_autocorr"][t] = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        for f in ("log_realised_vol", "log_realised_vol_20d", "log_mean_abs_return"):
            b3[f][t] = b2[f][t]
        cols = {f: np.full(m, NAN) for f in D.FEATURES["B2"]["discrete"] + D.FEATURES["B3"]["discrete"]}
        for i in range(m):
            path = panel.states[i, t - D.LOOKBACK:t + 1]
            s = auto.path_summary(path)
            v1, v2 = s["v1"], s["v2"]
            cols["log_v1"][i], cols["log_v2"][i] = _log(v1), _log(v2)
            cols["log_max_jump"][i] = _log(s["max_jump"])
            if v1:                                    # the definitions of paths.PathStats
                cols["efficiency"][i] = abs(int(path[-1]) - int(path[0])) / v1
                cols["log_mean_square_jump"][i] = _log(v2 / v1)
            nonzero = s["up_moves"] + s["down_moves"]
            if nonzero >= 2:
                cols["reversal_rate"][i] = s["reversals"] / (nonzero - 1)
            for h in D.EVENT_THRESHOLDS:
                n_events = auto.event_count(path, DISPLACEMENT, h)
                cols[f"log_displacement_events_{h}"][i] = float(np.log1p(n_events))
                days_per_event[h].append(D.LOOKBACK / n_events if n_events else NAN)
                if h != D.EVENT_THRESHOLDS[0]:
                    n_dc = auto.event_count(path, DIRECTIONAL, h)
                    cols[f"log_directional_events_{h}"][i] = float(np.log1p(n_dc))
        for f in D.FEATURES["B2"]["discrete"]:
            b2[f][t] = cols[f]
        for f in D.FEATURES["B3"]["discrete"]:
            b3[f][t] = cols[f]
        fwd = panel.logret[:, t:t + D.HORIZON]
        future_vol[t] = np.log(fwd.std(axis=1, ddof=1))
        future_ret[t] = fwd.sum(axis=1)
    elapsed = time.perf_counter() - t0
    print(f"\nB2 PATH DECOMPOSITION  ({m} instruments, {len(points)} rebalance dates, "
          f"lookback {D.LOOKBACK} days; features computed in {elapsed:.0f}s)")
    evaluate("B2", b2, future_vol, points, D.HORIZON, holdout,
             {f"log return over the next {D.HORIZON} days": future_ret})
    print(f"\nB3 EVENT TIME  (same instruments, dates and label as B2)")
    print("   mean calendar days per displacement event in the lookback: "
          + ", ".join(f"h={h}: {np.nanmean(days_per_event[h]):.2f}" for h in D.EVENT_THRESHOLDS))
    evaluate("B3", b3, future_vol, points, D.HORIZON, holdout)


# -- B1 and B4: pair features -------------------------------------------------

def sampled_pairs(m):
    pairs = list(combinations(range(m), 2))
    if len(pairs) <= D.N_PAIRS:
        return pairs
    return sorted(random.Random(D.PAIR_SEED).sample(pairs, D.N_PAIRS))


def _corr_rows(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def _residuals(r, mkt):
    mc = mkt - mkt.mean()
    beta = (r - r.mean(axis=1, keepdims=True)) @ mc / (mc @ mc)
    return r - r.mean(axis=1, keepdims=True) - np.outer(beta, mc)


def pair_dependence(panel, pairs, holdout):
    points = D.rebalance_points(panel.n, D.LOOKBACK, D.PAIR_HORIZON)
    parts = D.split_points(points, D.PAIR_HORIZON)
    ix, iy = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    # magnitude band fitted on training dates only: the median absolute quantised return
    last_train = parts["train"][-1]
    train_abs = sorted(abs(v) for row in panel.quant for v in row[:last_train])
    edge = train_abs[len(train_abs) // 2]
    bands = Bands([Rational(-edge), Rational(0), Rational(edge)])
    feats = {f: {} for f in D.FEATURES["B1"]["baseline"] + D.FEATURES["B1"]["discrete"]}
    labels, future_agreement = {}, {}
    dirs = DIRECTIONS
    t0 = time.perf_counter()
    for t in points:
        r = panel.logret[:, t - D.LOOKBACK:t]
        feats["pearson"][t] = _corr_rows(r[ix], r[iy])
        rk = pd.DataFrame(r.T).rank().to_numpy().T
        feats["spearman"][t] = _corr_rows(rk[ix], rk[iy])
        res = _residuals(r, panel.market[t - D.LOOKBACK:t])
        feats["residual_corr"][t] = _corr_rows(res[ix], res[iy])
        q = [row[t - D.LOOKBACK:t] for row in panel.quant]
        qa = np.array(q, dtype=np.int64)
        sym_dir = [[direction(v) for v in row] for row in q]
        sym_band = [[bands(v) for v in row] for row in q]
        cols = {f: np.full(len(pairs), NAN) for f in D.FEATURES["B1"]["discrete"]}
        for j, (a, b) in enumerate(pairs):
            try:
                cols["kendall_tau_b"][j] = auto.kendall_counts(qa[a], qa[b]).tau_b().to_float()
            except UndefinedError:
                pass
            try:
                table = CountTable.from_symbols(sym_dir[a], sym_dir[b], dirs, dirs)
                cols["direction_agreement"][j] = directional_agreement(table).value.to_float()
            except UndefinedError:
                pass
            try:
                table = CountTable.from_symbols(sym_band[a], sym_band[b], bands.alphabet, bands.alphabet)
                cols["band_mutual_info"][j] = table.mutual_information_float()
                cols["band_total_variation"][j] = table.total_variation().to_float()
            except UndefinedError:
                pass
        for f in cols:
            feats[f][t] = cols[f]
        fwd = panel.logret[:, t:t + D.PAIR_HORIZON]
        labels[t] = _corr_rows(fwd[ix], fwd[iy])
        s = np.sign(fwd)
        both = (s[ix] != 0) & (s[iy] != 0)
        future_agreement[t] = (s[ix] * s[iy] * both).sum(axis=1) / np.maximum(both.sum(axis=1), 1)
    print(f"\nB1 PAIR DEPENDENCE  ({len(pairs)} sampled pairs, {len(points)} rebalance dates, lookback "
          f"{D.LOOKBACK} days; features computed in {time.perf_counter() - t0:.0f}s)")
    print(f"   magnitude bands fitted on training dates: edges at 0 and +/-{edge / D.QUANT_SCALE:.6f}")
    evaluate("B1", feats, labels, points, D.PAIR_HORIZON, holdout,
             {f"directional agreement over the next {D.PAIR_HORIZON} days": future_agreement},
             block=D.PAIR_BOOTSTRAP_BLOCK)
    shown = ["train", "validation"] + (["holdout"] if holdout else [])
    print(f"\n   pair selection: of the top {int(D.SELECTION_FRACTION * 100)}% of pairs by each feature, "
          f"the share in the top {int(D.SELECTION_FRACTION * 100)}% by the label")
    k = max(1, int(len(pairs) * D.SELECTION_FRACTION))
    for kind in ("baseline", "discrete"):
        for f in D.FEATURES["B1"][kind]:
            line = f"   {f:<30}{kind:<10}"
            for p in shown:
                hits = []
                for t in parts[p]:
                    x = np.where(np.isnan(feats[f][t]), -np.inf, feats[f][t])
                    top_f = set(np.argsort(-x, kind="stable")[:k])
                    top_y = set(np.argsort(-labels[t], kind="stable")[:k])
                    hits.append(len(top_f & top_y) / k)
                line += f"{p} {_fmt_ci(D.block_bootstrap(hits, block=D.PAIR_BOOTSTRAP_BLOCK))}   "
            print(line)
    sys.stdout.flush()


def relative_geometry(panel, pairs, holdout):
    points = D.rebalance_points(panel.n, D.LOOKBACK, D.HORIZON)
    ix, iy = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    feats = {f: {} for f in D.FEATURES["B4"]["baseline"] + D.FEATURES["B4"]["discrete"]}
    labels, kept = {}, []
    logpx = np.concatenate([np.zeros((len(panel.tickers), 1)), panel.logret.cumsum(axis=1)], axis=1)
    t0 = time.perf_counter()
    for t in points:
        r = panel.logret[:, t - D.LOOKBACK:t]
        corr = _corr_rows(r[ix], r[iy])
        # pair eligibility uses the lookback only
        chosen = corr >= np.quantile(corr, 1 - D.B4_CORRELATION_FRACTION)
        kept.append(int(chosen.sum()))
        px, py = logpx[ix, t - D.LOOKBACK:t + 1], logpx[iy, t - D.LOOKBACK:t + 1]
        spread = px - py
        z = (spread[:, -1] - spread.mean(axis=1)) / spread.std(axis=1, ddof=1)
        xc, yc = px - px.mean(axis=1, keepdims=True), py - py.mean(axis=1, keepdims=True)
        beta = (xc * yc).sum(axis=1) / (yc * yc).sum(axis=1)
        resid = xc - beta[:, None] * yc
        hz = resid[:, -1] / resid.std(axis=1, ddof=1)
        # relative path in exact log states: integer arithmetic throughout
        rel = panel.states[ix, t - D.LOOKBACK:t + 1] - panel.states[iy, t - D.LOOKBACK:t + 1]
        moves = np.diff(rel, axis=1)
        v1, v2 = np.abs(moves).sum(axis=1), (moves * moves).sum(axis=1)
        n_obs = rel.shape[1]
        centred = n_obs * rel[:, -1] - rel.sum(axis=1)             # integer: n (k_last - mean)
        with np.errstate(divide="ignore", invalid="ignore"):
            dist = centred / (n_obs * np.sqrt(v2))
            eff = np.abs(rel[:, -1] - rel[:, 0]) / v1
            signs = np.sign(moves)
            rev = np.full(len(pairs), NAN)
            for j in range(len(pairs)):
                nz = signs[j][signs[j] != 0]
                if len(nz) >= 2:
                    rev[j] = np.count_nonzero(nz[1:] != nz[:-1]) / (len(nz) - 1)
        for name, col in (("ratio_zscore", z), ("hedge_residual_zscore", hz),
                          ("state_distance_z", dist), ("relative_efficiency", eff),
                          ("relative_reversal_rate", rev)):
            col = np.where(np.isfinite(col), col, NAN)
            feats[name][t] = np.where(chosen, col, NAN)
        fwd = panel.logret[:, t:t + D.HORIZON].sum(axis=1)
        labels[t] = np.where(chosen, fwd[ix] - fwd[iy], NAN)
    print(f"\nB4 RELATIVE GEOMETRY  ({len(pairs)} sampled pairs, of which the top "
          f"{int(D.B4_CORRELATION_FRACTION * 100)}% by lookback correlation at each date "
          f"(about {int(np.mean(kept))}); {len(points)} rebalance dates; "
          f"features computed in {time.perf_counter() - t0:.0f}s)")
    print("   coverage below is the share of ALL sampled pairs, so it is capped by that selection")
    evaluate("B4", feats, labels, points, D.HORIZON, holdout)


def main(argv):
    holdout = "--holdout" in argv
    args = [a for a in argv if not a.startswith("--")]
    data_dir = args[0] if args else "discrete/data_sp500"
    print("TRACK B WALK-FORWARD EXPERIMENTS" + ("  (HOLDOUT EVALUATED)" if holdout else ""))
    try:
        panel = Panel(data_dir)
    except ValueError as exc:
        sys.exit(f"cannot run: {exc}")
    print(f"   {D.PRIMARY_ENDPOINTS} primary endpoints; intervals are {int(D.CONFIDENCE * 100)}% "
          f"moving-block bootstrap over rebalance dates, with the Bonferroni-adjusted "
          f"{D.bonferroni_level() * 100:.2f}% interval alongside")
    pairs = sampled_pairs(len(panel.tickers))
    pair_dependence(panel, pairs, holdout)
    instrument_experiments(panel, holdout)
    relative_geometry(panel, pairs, holdout)


if __name__ == "__main__":
    main(sys.argv[1:])
