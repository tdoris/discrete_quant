"""Run the Track B walk-forward experiments B1-B4 on the real daily panel.

    discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.experiments.run [data_dir] [--holdout] [--repeat-holdout] [--json FILE]

Without ``--holdout`` only the train and validation partitions are
featurised, labelled and evaluated. ``--holdout`` refuses to run unless the
``discrete`` tree is committed, and appends a line to
``discrete_quant/discrete/experiments/holdout_runs.txt`` so that every evaluation of the
holdout is on record.

For each experiment the report gives, per feature, the mean cross-sectional
rank correlation with the label on each partition, and the primary endpoint:
the change in out-of-sample squared error when the discrete feature family is
added to the baseline features (positive = lower error with the discrete
features), with a block-bootstrap interval over rebalance dates.
"""

import csv
import hashlib
import datetime
import json
import os
import random
import subprocess
import sys
import time
import warnings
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
from ..real_paths import exact_states
from ..realdata import QUANTUM, manifest, point_in_time_panel
from ..returns import quantise_return
from ..storage import file_digest, run_manifest
from . import design as D

NAN = float("nan")
HOLDOUT_LOG = os.path.join(os.path.dirname(__file__), "holdout_runs.txt")
warnings.filterwarnings("ignore", category=RuntimeWarning)     # all-NaN rows are expected


# -- panel --------------------------------------------------------------------

class Panel:
    """Point-in-time, unbalanced. Row i is an instrument, column j a calendar
    date (closes, states, dollar volume) or the return from date j to j + 1."""

    def __init__(self, data_dir):
        pit = point_in_time_panel(data_dir)
        self.pit = pit
        self.tickers = sorted(pit.series)
        self.dates = pit.dates
        self.n = len(pit.dates) - 1
        m = len(self.tickers)
        print(f"   data: {data_dir}; " + manifest(data_dir).replace("\n", "; "))
        print(f"   {m} instruments on a calendar of {len(self.dates)} dates "
              f"({self.dates[0]} to {self.dates[-1]}); left out: "
              + ("; ".join(f"{t.replace(' US Equity', '')} ({why})" for t, why in sorted(pit.excluded.items()))
                 or "none")
              + f"; {sum(len(v) for v in pit.invalid.values())} returns of {len(pit.invalid)} "
                f"instruments do not reconcile and are unusable in windows containing them")
        t0 = time.perf_counter()
        self.first = np.array([pit.start[t] for t in self.tickers])
        self.last = np.array([pit.start[t] + len(pit.series[t].dates) - 1 for t in self.tickers])
        self.logret = np.full((m, self.n), NAN)
        self.states = np.zeros((m, self.n + 1), dtype=np.int64)      # exact log states, own anchor
        self.quant = np.zeros((m, self.n), dtype=np.int64)           # exact quantised returns
        close = np.full((m, self.n + 1), NAN)
        for i, t in enumerate(self.tickers):
            s, a = pit.series[t], pit.start[t]
            k = len(s.gross)
            self.logret[i, a:a + k] = np.log([g.to_float() for g in s.gross])
            self.states[i, a:a + k + 1] = exact_states(s.gross)
            self.quant[i, a:a + k] = [quantise_return(g - 1, D.QUANT_SCALE).value for g in s.gross]
            close[i, a:a + k + 1] = [(QUANTUM * u).to_float() for u in s.units]
        for t, marks in pit.invalid.items():              # returns that do not reconcile
            self.logret[self.tickers.index(t), list(marks)] = NAN
        # index membership as known at each calendar date
        self.member_at = np.array([[pit.member(t, d) for d in self.dates] for t in self.tickers])
        # market return for the day ending at date j + 1: the members known at that date
        self.market = np.nanmean(np.where(self.member_at[:, 1:], self.logret, NAN), axis=0)
        # controls: GICS sector (current classification) and dollar volume
        where = {t: i for i, t in enumerate(self.tickers)}
        day = {d: j for j, d in enumerate(self.dates)}
        sector = {}
        path = os.path.join(data_dir, "sectors.csv")
        if os.path.exists(path):
            with open(path, newline="") as fh:
                sector = {r["ticker"]: r["sector"] for r in csv.DictReader(fh)}
        # instruments with no classification (mostly delisted) form their own group
        names = sorted({v for v in sector.values() if v}) + ["(unclassified)"]
        self.sector_names = names
        self.sector = np.array([names.index(sector.get(t) or "(unclassified)") for t in self.tickers])
        self.classified = self.sector != len(names) - 1
        volume = np.full((m, self.n + 1), NAN)
        path = os.path.join(data_dir, "volume.csv")
        if os.path.exists(path):
            with open(path, newline="") as fh:
                for r in csv.DictReader(fh):
                    if r["ticker"] in where and r["date"] in day:
                        volume[where[r["ticker"]], day[r["date"]]] = float(r["volume"])
        self.dollar_volume = close * volume
        self.has_controls = len(names) > 1 and bool(np.isfinite(volume).any())
        print(f"   exact log states and quantised returns prepared in {time.perf_counter() - t0:.0f}s; "
              f"sector known for {int(self.classified.sum())} instruments, "
              f"volume for {int(np.isfinite(volume).any(axis=1).sum())}", flush=True)

    def eligible(self, t, lookback):
        """Instruments usable at return index t: known index members at
        dates[t] with a close on every date in [t - lookback, t] and every
        return between them usable. Nothing after dates[t] is consulted."""
        usable = ~np.isnan(self.logret[:, t - lookback:t]).any(axis=1)
        return self.member_at[:, t] & (self.first <= t - lookback) & (self.last >= t) & usable

    def liquidity(self, t, lookback):
        """log median dollar volume over the lookback closes."""
        return np.log(np.nanmedian(self.dollar_volume[:, t - lookback:t + 1], axis=1))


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
    m, lo, hi = res
    if lo is None:
        return f"{m * scale:+.{digits}f} [too few dates for an interval]"
    return f"{m * scale:+.{digits}f} [{lo * scale:+.{digits}f}, {hi * scale:+.{digits}f}]"


def _interval_only(res, scale=1.0, digits=4):
    if res is None or res[1] is None:
        return "n/a"
    return f"[{res[1] * scale:+.{digits}f}, {res[2] * scale:+.{digits}f}]"


def used_points(parts, holdout):
    return parts["train"] + parts["validation"] + (parts["holdout"] if holdout else [])


def evaluate(name, feats, labels, parts, holdout, extra_labels=None,
             block=D.BOOTSTRAP_BLOCK, controls=None):
    """feats: {feature: {t: array}}, labels: {t: array}, controls: {t: 2-D array}.
    Only dates in the evaluated partitions are read. Returns the numbers
    printed, and the out-of-sample predictions of both models."""
    spec = D.FEATURES[name]
    boot = lambda values, **kw: D.block_bootstrap(values, block=block, **kw)
    shown = ["train", "validation"] + (["holdout"] if holdout else [])
    points = used_points(parts, holdout)
    out = {"dates": {p: len(parts[p]) for p in shown}, "features": {}, "endpoint": {}}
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
            out["features"][f] = {"set": kind, "coverage": float(cover),
                                  "train": float(np.nanmean(cells["train"])),
                                  **{p: boot(cells[p]) for p in shown[1:]}}

    everything = spec["baseline"] + spec["discrete"]
    nb = len(spec["baseline"])
    one = lambda x: np.column_stack([np.ones(len(x)), x])

    def fit_and_score(fit_dates, eval_dates, with_controls):
        rows = {}
        for t in list(fit_dates) + list(eval_dates):
            x = np.column_stack([_centred_ranks(feats[f][t]) for f in everything])
            c = controls[t] if with_controls else np.zeros((len(x), 0))
            y = labels[t].astype(float)
            known = ~(np.isnan(x).any(axis=1) | np.isnan(c).any(axis=1))   # no label consulted
            ok = known & ~np.isnan(y)                     # identical rows for both models
            y = y - y[ok].mean() if ok.any() else y
            rows[t] = (ok, known, x, c, y)
        base_x = lambda t, m: np.column_stack([rows[t][3][m], rows[t][2][m][:, :nb]])
        full_x = lambda t, m: np.column_stack([rows[t][3][m], rows[t][2][m]])
        yf = np.concatenate([rows[t][4][rows[t][0]] for t in fit_dates])
        beta_base, *_ = np.linalg.lstsq(one(np.vstack([base_x(t, rows[t][0]) for t in fit_dates])),
                                        yf, rcond=None)
        beta_full, *_ = np.linalg.lstsq(one(np.vstack([full_x(t, rows[t][0]) for t in fit_dates])),
                                        yf, rcond=None)
        base, full, null, preds = [], [], [], {}
        for t in eval_dates:
            ok, known, _, _, y = rows[t]
            # predictions exist wherever the features do, whether or not a label later appears
            both = np.full((2, len(ok)), NAN)
            both[0, known] = one(base_x(t, known)) @ beta_base
            both[1, known] = one(full_x(t, known)) @ beta_full
            preds[t] = both
            base.append(float(np.mean((y[ok] - both[0, ok]) ** 2)))
            full.append(float(np.mean((y[ok] - both[1, ok]) ** 2)))
            null.append(float(np.mean(y[ok] ** 2)))
        return base, full, null, preds

    bonf = D.bonferroni_level()
    runs = [("validation", parts["train"], parts["validation"])]
    if holdout:
        runs.append(("holdout", parts["train"] + parts["validation"], parts["holdout"]))
    specs = [("primary endpoint", False)]
    if controls is not None:
        specs.append(("secondary: with liquidity and sector controls in both models (sector is today's "
                      "classification applied to every date: a retrospective control)", True))
    out["predictions"] = {}
    for title, with_controls in specs:
        print(f"\n   {title}: squared error with baseline features, and with the discrete family added")
        for label, fit_dates, eval_dates in runs:
            base, full, null, preds = fit_and_score(fit_dates, eval_dates, with_controls)
            gain = [b - f for b, f in zip(base, full)]
            res = D.block_bootstrap_ratio(gain, null, block=block)
            wide = D.block_bootstrap_ratio(gain, null, block=block, level=bonf)
            print(f"   {label:<11} error as a share of the label's cross-sectional variance: "
                  f"baseline {np.sum(base) / np.sum(null):.4f}, with discrete {np.sum(full) / np.sum(null):.4f}")
            print(f"   {'':<11} reduction from adding the discrete family (the difference of those two): "
                  f"{_fmt_ci(res)}  ({bonf * 100:.2f}% interval {_interval_only(wide)})")
            key = "controlled" if with_controls else "endpoint"
            out.setdefault(key, {})[label] = {
                "baseline": float(np.sum(base) / np.sum(null)), "full": float(np.sum(full) / np.sum(null)),
                "reduction": res, "bonferroni": wide, "dates": len(eval_dates)}
            if not with_controls:
                out["predictions"][label] = preds
    if extra_labels:
        for title, other in extra_labels.items():
            print(f"\n   secondary label: {title} (mean rank correlation)")
            for kind in ("baseline", "discrete"):
                for f in spec[kind]:
                    cells = {p: [_ic(feats[f][t], other[t]) for t in parts[p]] for p in shown}
                    print(f"   {f:<30}{kind:<10}" + "".join(
                        f"{p} {_fmt_ci(boot(cells[p]))}   " for p in shown))
    sys.stdout.flush()
    return out


def instrument_controls(panel, t, eligible):
    """Sector indicator columns and centred liquidity rank."""
    k = len(panel.sector_names)
    dummies = np.zeros((len(panel.tickers), k))
    dummies[np.arange(len(panel.tickers)), panel.sector] = 1.0
    liq = np.where(eligible, panel.liquidity(t, D.LOOKBACK), NAN)
    return np.column_stack([dummies[:, 1:], _centred_ranks(liq)])     # one sector is the reference


def pair_controls(panel, t, eligible, ix, iy):
    """Same-sector indicator and the centred rank of the pair's mean log liquidity."""
    sx, sy = panel.sector[ix], panel.sector[iy]
    same = ((sx == sy) & panel.classified[ix] & panel.classified[iy]).astype(float)
    liq = np.where(eligible, panel.liquidity(t, D.LOOKBACK), NAN)
    return np.column_stack([same, _centred_ranks((liq[ix] + liq[iy]) / 2)])


# -- B2 and B3: per-instrument path and event features ------------------------

def _log(x):
    return float(np.log(x)) if x > 0 else NAN


def instrument_experiments(panel, holdout):
    parts = D.split_points(D.rebalance_points(panel.n, D.LOOKBACK, D.HORIZON), D.HORIZON)
    points = used_points(parts, holdout)
    m = len(panel.tickers)
    b2 = {f: {} for f in D.FEATURES["B2"]["baseline"] + D.FEATURES["B2"]["discrete"]}
    b3 = {f: {} for f in D.FEATURES["B3"]["baseline"] + D.FEATURES["B3"]["discrete"]}
    future_vol, future_ret, controls, counts = {}, {}, {}, []
    lookback_per_event = {h: [] for h in D.EVENT_THRESHOLDS}
    t0 = time.perf_counter()
    for t in points:
        elig = panel.eligible(t, D.LOOKBACK)
        counts.append(int(elig.sum()))
        keep = lambda col: np.where(elig, col, NAN)
        r = panel.logret[:, t - D.LOOKBACK:t]
        b2["log_realised_vol"][t] = keep(np.log(r.std(axis=1, ddof=1)))
        b2["log_realised_vol_20d"][t] = keep(np.log(r[:, -20:].std(axis=1, ddof=1)))
        bars = r.reshape(m, D.LOOKBACK // 5, 5).sum(axis=2)
        b3["log_vol_5day_bars"][t] = keep(np.log(bars.std(axis=1, ddof=1)))
        b2["log_mean_abs_return"][t] = keep(np.log(np.abs(r).mean(axis=1)))
        b2["abs_trend"][t] = keep(np.abs(r.sum(axis=1)))
        a, b = r[:, 1:] - r[:, 1:].mean(axis=1, keepdims=True), r[:, :-1] - r[:, :-1].mean(axis=1, keepdims=True)
        b2["lag1_autocorr"][t] = keep((a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)))
        for f in ("log_realised_vol", "log_realised_vol_20d", "log_mean_abs_return"):
            b3[f][t] = b2[f][t]
        cols = {f: np.full(m, NAN) for f in D.FEATURES["B2"]["discrete"] + D.FEATURES["B3"]["discrete"]}
        for i in np.flatnonzero(elig):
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
                lookback_per_event[h].append(D.LOOKBACK / n_events if n_events else NAN)
                if h != D.EVENT_THRESHOLDS[0]:
                    n_dc = auto.event_count(path, DIRECTIONAL, h)
                    cols[f"log_directional_events_{h}"][i] = float(np.log1p(n_dc))
        for f in D.FEATURES["B2"]["discrete"]:
            b2[f][t] = cols[f]
        for f in D.FEATURES["B3"]["discrete"]:
            b3[f][t] = cols[f]
        fwd = panel.logret[:, t:t + D.HORIZON]        # NaN if the instrument stops trading
        future_vol[t] = keep(np.log(fwd.std(axis=1, ddof=1)))
        future_ret[t] = keep(fwd.sum(axis=1))
        if panel.has_controls:
            controls[t] = instrument_controls(panel, t, elig)
    elapsed = time.perf_counter() - t0
    print(f"\nB2 PATH DECOMPOSITION  ({min(counts)}-{max(counts)} eligible instruments per date, "
          f"{len(points)} rebalance dates evaluated, lookback {D.LOOKBACK} days; "
          f"features computed in {elapsed:.0f}s)")
    print("   coverage below is the share of all instruments in the panel, eligible or not")
    controls = controls if panel.has_controls else None
    out = {"B2": evaluate("B2", b2, future_vol, parts, holdout,
                          {f"log return over the next {D.HORIZON} days": future_ret}, controls=controls)}
    print(f"\nB3 EVENT TIME  (same instruments, dates and label as B2)")
    print(f"   lookback length divided by the number of displacement events in it "
          f"(trading days of exposure per event, not the time between events): "
          + ", ".join(f"h={h}: {np.nanmean(lookback_per_event[h]):.2f}" for h in D.EVENT_THRESHOLDS))
    out["B3"] = evaluate("B3", b3, future_vol, parts, holdout, controls=controls)
    return out


# -- B1 and B4: pair features -------------------------------------------------

def sampled_pairs(tickers):
    """Index pairs (i < j) into ``tickers`` chosen by a hash of the two names:
    whether a pair is sampled does not depend on any other instrument."""
    out = []
    for i, j in combinations(range(len(tickers)), 2):
        a, b = sorted((tickers[i], tickers[j]))
        digest = hashlib.sha256(f"{D.PAIR_SEED}|{a}|{b}".encode()).digest()
        if int.from_bytes(digest[:8], "big") % D.PAIR_ONE_IN == 0:
            out.append((i, j))
    return out


def _corr_rows(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def _residuals(r, mkt):
    mc = mkt - mkt.mean()
    beta = (r - r.mean(axis=1, keepdims=True)) @ mc / (mc @ mc)
    return r - r.mean(axis=1, keepdims=True) - np.outer(beta, mc)


def _top(values, k):
    """Indices of the k largest finite values."""
    finite = np.isfinite(values)
    x = np.where(finite, values, -np.inf)
    return set(np.argsort(-x, kind="stable")[:min(k, int(finite.sum()))].tolist())


def pair_dependence(panel, pairs, holdout):
    parts = D.split_points(D.rebalance_points(panel.n, D.LOOKBACK, D.PAIR_HORIZON), D.PAIR_HORIZON)
    points = used_points(parts, holdout)
    ix, iy = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    # magnitude band fitted on training dates only: the median absolute quantised return
    last_train = parts["train"][-1]
    have = ~np.isnan(panel.logret[:, :last_train]) & panel.member_at[:, 1:last_train + 1]
    train_abs = np.sort(np.abs(panel.quant[:, :last_train][have]))
    edge = int(train_abs[len(train_abs) // 2])
    bands = Bands([Rational(-edge), Rational(0), Rational(edge)])
    feats = {f: {} for f in D.FEATURES["B1"]["baseline"] + D.FEATURES["B1"]["discrete"]}
    labels, future_agreement, controls, counts, ok_pairs = {}, {}, {}, [], {}
    dirs = DIRECTIONS
    t0 = time.perf_counter()
    for t in points:
        elig = panel.eligible(t, D.LOOKBACK)
        both_in = elig[ix] & elig[iy]
        ok_pairs[t] = both_in
        counts.append(int(both_in.sum()))
        keep = lambda col: np.where(both_in, col, NAN)
        r = panel.logret[:, t - D.LOOKBACK:t]
        feats["pearson"][t] = keep(_corr_rows(r[ix], r[iy]))
        rk = pd.DataFrame(r.T).rank().to_numpy().T
        feats["spearman"][t] = keep(_corr_rows(rk[ix], rk[iy]))
        res = _residuals(r, panel.market[t - D.LOOKBACK:t])
        feats["residual_corr"][t] = keep(_corr_rows(res[ix], res[iy]))
        qa = panel.quant[:, t - D.LOOKBACK:t]
        rows = np.flatnonzero(elig)
        q = {i: [int(v) for v in qa[i]] for i in rows}
        sym_dir = {i: [direction(v) for v in q[i]] for i in rows}
        sym_band = {i: [bands(v) for v in q[i]] for i in rows}
        cols = {f: np.full(len(pairs), NAN) for f in D.FEATURES["B1"]["discrete"]}
        for j in np.flatnonzero(both_in):
            a, b = pairs[j]
            try:
                cols["kendall_tau_b"][j] = auto.kendall_counts(q[a], q[b]).tau_b().to_float()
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
        fwd = panel.logret[:, t:t + D.PAIR_HORIZON]      # NaN if an instrument stops trading
        labels[t] = keep(_corr_rows(fwd[ix], fwd[iy]))
        s = np.sign(fwd)
        both = (s[ix] != 0) & (s[iy] != 0)
        future_agreement[t] = keep((s[ix] * s[iy] * both).sum(axis=1) / np.maximum(both.sum(axis=1), 1))
        if panel.has_controls:
            controls[t] = pair_controls(panel, t, elig, ix, iy)
    print(f"\nB1 PAIR DEPENDENCE  ({len(pairs)} sampled pairs, {min(counts)}-{max(counts)} eligible per date; "
          f"{len(points)} rebalance dates evaluated, lookback {D.LOOKBACK} days; "
          f"features computed in {time.perf_counter() - t0:.0f}s)")
    print(f"   magnitude bands fitted on training dates: edges at 0 and +/-{edge / D.QUANT_SCALE:.6f}")
    print("   coverage below is the share of all sampled pairs, eligible or not")
    out = evaluate("B1", feats, labels, parts, holdout,
                   {f"directional agreement over the next {D.PAIR_HORIZON} days": future_agreement},
                   block=D.PAIR_BOOTSTRAP_BLOCK, controls=controls if panel.has_controls else None)
    shown = ["train", "validation"] + (["holdout"] if holdout else [])
    pct = int(D.SELECTION_FRACTION * 100)
    print(f"\n   pair selection: of the top {pct}% of eligible pairs by each feature, the share in the "
          f"top {pct}% by the label; and turnover, the share of the selected set replaced from one "
          f"rebalance date to the next (dates {D.STEP} days apart)")
    out["selection"] = {}
    for kind in ("baseline", "discrete"):
        for f in D.FEATURES["B1"][kind]:
            line = f"   {f:<30}{kind:<10}"
            for p in shown:
                hits, turnover, previous = [], [], None
                for t in parts[p]:
                    # the selection uses the feature only; the label is looked at afterwards
                    have_f, have_y = np.isfinite(feats[f][t]), np.isfinite(labels[t])
                    if not have_f.any() or not have_y.any():
                        previous = None
                        continue
                    k = max(1, int(have_f.sum() * D.SELECTION_FRACTION))
                    top_f = _top(feats[f][t], k)
                    top_y = _top(labels[t], max(1, int(have_y.sum() * D.SELECTION_FRACTION)))
                    hits.append(len(top_f & top_y) / k)
                    if previous is not None:
                        # half the absolute change in equal weights: also counts a change in size
                        names = top_f | previous
                        turnover.append(0.5 * sum(abs((n in top_f) / len(top_f) - (n in previous) / len(previous))
                                                  for n in names))
                    previous = top_f
                res = D.block_bootstrap(hits, block=D.PAIR_BOOTSTRAP_BLOCK)
                turn = float(np.mean(turnover)) if turnover else NAN
                line += f"{p} {_fmt_ci(res)} turnover {turn:.2f}   "
                out["selection"].setdefault(f, {})[p] = {"hit": res, "turnover": turn}
            print(line)
    sys.stdout.flush()
    return out


def relative_geometry(panel, pairs, holdout):
    parts = D.split_points(D.rebalance_points(panel.n, D.LOOKBACK, D.HORIZON), D.HORIZON)
    points = used_points(parts, holdout)
    ix, iy = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    feats = {f: {} for f in D.FEATURES["B4"]["baseline"] + D.FEATURES["B4"]["discrete"]}
    labels, controls, kept, simple = {}, {}, [], {}
    logpx = np.concatenate([np.zeros((len(panel.tickers), 1)),
                            np.nan_to_num(panel.logret).cumsum(axis=1)], axis=1)
    t0 = time.perf_counter()
    for t in points:
        elig = panel.eligible(t, D.LOOKBACK)
        both_in = elig[ix] & elig[iy]
        r = panel.logret[:, t - D.LOOKBACK:t]
        corr = np.where(both_in, _corr_rows(r[ix], r[iy]), NAN)
        # pair eligibility uses the lookback only
        chosen = both_in & (corr >= np.nanquantile(corr, 1 - D.B4_CORRELATION_FRACTION))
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
            for j in np.flatnonzero(chosen):
                nz = signs[j][signs[j] != 0]
                if len(nz) >= 2:
                    rev[j] = np.count_nonzero(nz[1:] != nz[:-1]) / (len(nz) - 1)
        for name, col in (("ratio_zscore", z), ("hedge_residual_zscore", hz),
                          ("state_distance_z", dist), ("relative_efficiency", eff),
                          ("relative_reversal_rate", rev)):
            col = np.where(np.isfinite(col), col, NAN)
            feats[name][t] = np.where(chosen, col, NAN)
        fwd = panel.logret[:, t:t + D.HORIZON].sum(axis=1)         # NaN if the instrument stops trading
        labels[t] = np.where(chosen, fwd[ix] - fwd[iy], NAN)
        simple[t] = (np.expm1(fwd[ix]), np.expm1(fwd[iy]))        # cash returns of the two legs
        if panel.has_controls:
            controls[t] = pair_controls(panel, t, elig, ix, iy)
    print(f"\nB4 RELATIVE GEOMETRY  ({len(pairs)} sampled pairs, of which the top "
          f"{int(D.B4_CORRELATION_FRACTION * 100)}% of eligible pairs by lookback correlation at each "
          f"date ({min(kept)}-{max(kept)}); {len(points)} rebalance dates evaluated; "
          f"features computed in {time.perf_counter() - t0:.0f}s)")
    print("   coverage below is the share of ALL sampled pairs, so it is capped by that selection")
    out = evaluate("B4", feats, labels, parts, holdout, controls=controls if panel.has_controls else None)
    # trading-cost assumption for the one experiment whose label is a return
    out["trading"] = trading_illustration(out["predictions"], simple, len(pairs))
    sys.stdout.flush()
    return out


def trade_path(dates, predictions, simple, n_pairs, cost):
    """Cash accounting of the illustration for one model.

    At each date the target is +1/k dollars of the predicted winner and -1/k
    of the other leg for each of the k selected pairs (gross 2 dollars per
    dollar of capital, reset to that at every date; capital is not
    compounded). Holdings drift with each leg's simple return, and the cost
    is charged on the dollars traded to get from the drifted holdings to the
    target. Legs of different pairs in the same instrument are not netted.
    A leg whose instrument stops trading in the period is carried at zero
    return and counted. Returns per-date lists (pnl, traded, net) and that count.
    """
    held_x, held_y = np.zeros(n_pairs), np.zeros(n_pairs)
    pnl, traded, net, unknown = [], [], [], 0
    for t in dates:
        pred = predictions[t]
        w = np.zeros(n_pairs)
        candidates = int(np.isfinite(pred).sum())
        if candidates:
            k = max(1, int(candidates * D.SELECTION_FRACTION))
            top = sorted(_top(np.abs(pred), k))           # chosen before any return is seen
            w[top] = np.sign(pred[top]) / len(top)
        trade = float(np.abs(w - held_x).sum() + np.abs(-w - held_y).sum())
        rx, ry = simple[t]
        active = w != 0
        unknown += int((np.isnan(rx[active]) | np.isnan(ry[active])).sum())
        rx, ry = np.nan_to_num(rx), np.nan_to_num(ry)
        gain = float((w * rx - w * ry).sum())
        pnl.append(gain)
        traded.append(trade)
        net.append(gain - trade * cost)
        held_x, held_y = w * (1 + rx), -w * (1 + ry)
    return pnl, traded, net, unknown


def trading_illustration(predictions, simple, n_pairs):
    cost = D.COST_BPS_PER_SIDE * 1e-4
    pct = int(D.SELECTION_FRACTION * 100)
    bp = lambda res: None if res is None else tuple(None if v is None else v * 1e4 for v in res)
    print(f"\n   trading illustration: at each date hold the {pct}% of pairs with the largest absolute "
          f"predicted relative return, one dollar long the predicted winner and one short the other "
          f"per dollar of capital, equal weight, for {D.HORIZON} days. Cash returns; holdings drift; "
          f"{D.COST_BPS_PER_SIDE} bp on every dollar traded to reach the next target (entry at the "
          f"first date, no exit charge at the last). Basis points of capital per {D.HORIZON}-day period.")
    out = {}
    for part, preds in predictions.items():
        dates = sorted(preds)
        series = {}
        for which, row in (("baseline", 0), ("with discrete", 1)):
            pnl, traded, net, unknown = trade_path(dates, {t: preds[t][row] for t in dates},
                                                   simple, n_pairs, cost)
            series[which] = net
            res = bp(D.block_bootstrap(net))
            print(f"   {part:<11}{which:<15} before cost {np.mean(pnl) * 1e4:+7.1f}   traded per date "
                  f"{np.mean(traded):.2f} dollars per dollar of capital   after cost {_fmt_ci(res, 1, 1)}"
                  + (f"   ({unknown} legs stopped trading, carried at zero)" if unknown else ""))
            out.setdefault(part, {})[which] = {
                "before_cost_bp": float(np.mean(pnl) * 1e4), "traded_per_date": float(np.mean(traded)),
                "after_cost_bp": res, "legs_stopped_trading": unknown}
        diff = bp(D.block_bootstrap([a - b for a, b in zip(series["with discrete"], series["baseline"])]))
        print(f"   {part:<11}after cost, with discrete minus baseline: {_fmt_ci(diff, 1, 1)}")
        out[part]["difference_after_cost_bp"] = diff
    return out


def record_holdout_run(tag=None, repeat=False):
    """Refuse to evaluate the holdout from uncommitted code, or a second time
    for the same design unless ``repeat`` is given; keep a record either way."""
    tag = tag or f"v{D.DESIGN_VERSION}"
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "discrete"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sys.exit("cannot evaluate the holdout: not in a git checkout, so the design cannot be tied to a commit")
    if dirty:
        sys.exit("cannot evaluate the holdout: commit the discrete tree first (including "
                 "holdout_runs.txt from any earlier run), so the design in force is on record:\n" + dirty)
    earlier = []
    if os.path.exists(HOLDOUT_LOG):
        with open(HOLDOUT_LOG) as fh:
            earlier = [line for line in fh if line.split()[:1] == [tag]]
    if earlier and not repeat:
        sys.exit(f"the holdout of design {tag} has already been evaluated ("
                 + "; ".join(line.strip() for line in earlier)
                 + "). Pass --repeat-holdout to evaluate it again; the repeat is logged.")
    with open(HOLDOUT_LOG, "a") as fh:
        fh.write(f"{tag} {datetime.datetime.now().isoformat(timespec='seconds')} "
                 f"commit {commit}\n")
    print(f"   holdout evaluation number {len(earlier) + 1} of design {tag}, "
          f"at commit {commit}" + ("" if not earlier else "  (NOT the first: " + "; ".join(
              line.strip() for line in earlier) + ")"))


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items() if k != "predictions"}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def main(argv):
    holdout = "--holdout" in argv
    json_path = argv[argv.index("--json") + 1] if "--json" in argv else None
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--json")]
    data_dir = args[0] if args else "discrete_quant/discrete/data_sp500"
    print(f"TRACK B WALK-FORWARD EXPERIMENTS, design version {D.DESIGN_VERSION}"
          + ("  (HOLDOUT EVALUATED)" if holdout else ""))
    if holdout:
        record_holdout_run(repeat="--repeat-holdout" in argv)
    try:
        panel = Panel(data_dir)
    except ValueError as exc:
        sys.exit(f"cannot run: {exc}")
    print(f"   {D.PRIMARY_ENDPOINTS} primary endpoints; intervals are {int(D.CONFIDENCE * 100)}% "
          f"moving-block bootstrap over rebalance dates, with the Bonferroni-adjusted "
          f"{D.bonferroni_level() * 100:.2f}% interval alongside")
    pairs = sampled_pairs(panel.tickers)
    results = {"B1": pair_dependence(panel, pairs, holdout)}
    results.update(instrument_experiments(panel, holdout))
    results["B4"] = relative_geometry(panel, pairs, holdout)
    if json_path:
        files = ("unadjusted.csv", "adjusted.csv", "actions.csv", "factors.csv", "universe.csv",
                 "sectors.csv", "volume.csv", "membership.csv")
        results["manifest"] = run_manifest(
            datasets={f: file_digest(os.path.join(data_dir, f)) for f in files
                      if os.path.exists(os.path.join(data_dir, f))},
            rules_version="none: daily closes in 1/10000 dollars, no quoting ladder",
            feature_spec={"design_version": D.DESIGN_VERSION, "features": D.FEATURES,
                          "lookback": D.LOOKBACK, "horizon": D.HORIZON, "pair_horizon": D.PAIR_HORIZON,
                          "step": D.STEP, "state_q": list(D.STATE_Q), "quant_scale": D.QUANT_SCALE,
                          "event_thresholds": list(D.EVENT_THRESHOLDS), "pair_one_in": D.PAIR_ONE_IN,
                          "pair_seed": D.PAIR_SEED},
            timezone="exchange dates (New York)",
            sessions="one close per trading day; paths run across days by design",
            partitions={"split": list(D.SPLIT), "embargo": D.EMBARGO, "holdout_evaluated": holdout})
        with open(json_path, "w") as fh:
            json.dump(_plain(results), fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
