"""Portfolio risk parity on real daily data (experiment B5, arithmetic part).

Truth is exact: rational corporate-action-adjusted returns, integer weights,
no rounding anywhere. Against it, the same quantities computed in float64 with
numpy from the same inputs, from Bloomberg's adjusted closes, and from returns
quantised at S = 1e8.

Each instrument's exact returns share a denominator of thousands of bits, so
the fully rational matrix work is kept to a core of names; everything else
uses the whole panel. Exact sums, Gram matrices and PSD tests go through
``native.auto``, which uses the C++ kernels when they are built and the
Python core otherwise, with identical results.

  * sections 1 and 5 use a fixed core of 40 large caps, fully rational;
  * section 2 uses the whole panel with returns quantised at S = 1e8, where
    the integer Gram matrix is still exact for those inputs;
  * sections 3 and 4 draw portfolios from the whole panel, each holding a
    limited number of names, and are fully rational.

    discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_risk [data_dir]
"""

import random
import sys
import time
from fractions import Fraction
from statistics import median

import numpy as np
import pandas as pd

from .native import auto
from .rational import Rational
from .real_parity import describe_panel, float_returns
from .realdata import QUANTUM, aligned_universe
from .returns import common_denominator, quantise_return
from .risk import historical_es, historical_var, ols

S8 = 10**8
CORE = ("AAPL MSFT NVDA AMZN GOOGL GOOG META TSLA AVGO JPM BAC WFC C GS MS V MA XOM CVX COP "
        "KO PEP PG WMT COST HD LOW MCD CMG UNH JNJ PFE MRK ABBV LLY CSCO ORCL INTC AMD DIS").split()
HOLDINGS = 40


def _rel(value, exact):
    """|value - exact| / |exact| as a float, measured exactly. Where the exact
    value is zero there is no relative error; the absolute error is returned."""
    exact = exact.as_fraction() if isinstance(exact, Rational) else exact
    diff = abs(Fraction(float(value)) - exact)
    return float(diff / abs(exact)) if exact else float(diff)


def exact_portfolio_variance(returns, v):
    """Exact variance of sum_i v_i r_i from the portfolio's own return series.
    ``returns`` is a list of columns; only columns with a non-zero weight are
    touched."""
    held = [(col, w) for col, w in zip(returns, v) if w]
    z = [sum((col[t] * w for col, w in held), Rational(0)) for t in range(len(returns[0]))]
    ints, scale = common_denominator(z)
    return auto.pair_moments([ints], [(0, 0)])[0].variance_x(scale)


def _singular_windows(columns, fl, window, label, rescale=False):
    """Exact PSD/rank against numpy on windows shorter than the matrix is wide.
    ``columns`` are integer columns, or Rational columns with ``rescale`` (each
    window is then put on its own common denominators; PSD and rank do not
    depend on a positive per-column scale)."""
    n = len(columns[0])
    starts = list(range(0, n - window + 1, window))
    negative = rank_differs = 0
    worst, ranks = 0.0, set()
    for lo in starts:
        cols = [c[lo:lo + window] for c in columns]
        if rescale:
            cols = [common_denominator(c)[0] for c in cols]
        res = auto.psd_check(auto.gram(cols).K())
        if not res.is_psd:
            raise AssertionError("an exact Gram matrix on common rows must be PSD")
        ranks.add(res.rank)
        f = np.cov(fl[:, lo:lo + window])
        eig = np.linalg.eigvalsh(f)
        negative += eig[0] < 0
        worst = min(worst, eig[0] / eig[-1])
        rank_differs += np.linalg.matrix_rank(f) != res.rank
    print(f"   {len(starts)} windows of {window} days ({label}; fewer days than instruments, "
          f"so the matrix is singular):")
    print(f"     exact: PSD in all {len(starts)}; exact rank {min(ranks)} to {max(ranks)} "
          f"(at most {window - 1} is possible)")
    print(f"     numpy: smallest eigenvalue negative in {negative} of {len(starts)} "
          f"(worst {worst:.1e} of the largest); tolerance-based matrix_rank differs "
          f"from the exact rank in {rank_differs}", flush=True)


def section_core_covariance(core, exact_r, fl):
    m, n = len(core), len(exact_r[0])
    print(f"\n1. Covariance matrix, core of {m} instruments, exact rational returns")
    ints, scales = zip(*(common_denominator(r) for r in exact_r))
    t0 = time.perf_counter()
    acc = auto.gram(ints)
    cov = acc.covariance(scales)
    t_exact = time.perf_counter() - t0
    t0 = time.perf_counter()
    fcov = np.cov(fl)
    t_float = time.perf_counter() - t0
    errs = [_rel(fcov[i, j], cov[i][j]) for i in range(m) for j in range(i, m)]
    print(f"   full sample, {n} days: numpy.cov relative error max {max(errs):.1e}, "
          f"median {median(errs):.1e}")
    t0 = time.perf_counter()
    res = auto.psd_check(acc.K())
    t_psd = time.perf_counter() - t0
    print(f"   exact PSD test: is_psd={res.is_psd}, rank {res.rank} of {m}; "
          f"numpy smallest eigenvalue {np.linalg.eigvalsh(fcov)[0]:.3e}")
    print(f"   time: exact Gram {t_exact:.1f}s, exact PSD test {t_psd:.1f}s, numpy.cov {t_float:.4f}s")
    # each window gets its own common denominators, which keeps the integers small
    window = min(30, m - 5)
    _singular_windows(exact_r, fl, window, "core", rescale=True)
    return acc, scales


def section_panel_covariance(quant):
    """The whole panel at S = 1e8: integer Gram matrix against numpy on the
    SAME quantised returns, so any difference is arithmetic."""
    m, n = len(quant), len(quant[0])
    fq = np.array(quant, dtype=float) / S8
    print(f"\n2. Covariance matrix, whole panel of {m} instruments, returns quantised at S=1e8")
    t0 = time.perf_counter()
    qacc = auto.gram(quant)
    t_gram = time.perf_counter() - t0
    cov, fcov = qacc.covariance(S8), np.cov(fq)
    rng = random.Random(7)
    cells = [(rng.randrange(m), rng.randrange(m)) for _ in range(20000)]
    errs = [_rel(fcov[i, j], cov[i][j]) for i, j in cells]
    print(f"   full sample, {n} days: numpy.cov relative error max {max(errs):.1e}, "
          f"median {median(errs):.1e} (20,000 random entries)")
    t0 = time.perf_counter()
    res = auto.psd_check(qacc.K())
    t_psd = time.perf_counter() - t0
    eig = np.linalg.eigvalsh(fcov)
    print(f"   exact PSD test: is_psd={res.is_psd}, rank {res.rank} of {m}; numpy smallest "
          f"eigenvalue {eig[0]:.3e}, matrix_rank {np.linalg.matrix_rank(fcov)}")
    print(f"   time: exact Gram {t_gram:.1f}s, exact PSD test {t_psd:.1f}s", flush=True)
    _singular_windows(quant, fq, min(250, m // 2), "whole panel")
    return qacc


def section_portfolios(tickers, exact_r, fl, bbg, qacc, core_acc, core_scales, core, rng):
    m = len(tickers)
    idx = {t: i for i, t in enumerate(tickers)}
    fcov, bcov = np.cov(fl), np.cov(bbg)

    def sparse(low, high):
        v = [0] * m
        for i in rng.sample(range(m), min(HOLDINGS, m)):
            v[i] = rng.randint(low, high) or 1
        return v

    def on_core(weights):
        v = [0] * m
        for t, w in zip(core, weights):
            v[idx[t]] = w
        return v

    ci = [idx[t] for t in core]
    minvar = np.linalg.solve(fcov[np.ix_(ci, ci)], np.ones(len(core)))
    minvar_int = [int(round(x)) for x in minvar / np.abs(minvar).max() * 10000]
    groups = {
        f"long-only, {HOLDINGS} names": [sparse(1, 100) for _ in range(40)],
        f"long/short, {HOLDINGS} names": [sparse(-100, 100) for _ in range(40)],
        "minimum variance (core)": [on_core(minvar_int)],
    }
    if {"GOOGL US Equity", "GOOG US Equity"} <= set(core):
        groups["share-class hedge"] = [on_core([1 if t.startswith("GOOGL ") else
                                               -1 if t.startswith("GOOG ") else 0 for t in core])]
    print(f"\n3. Portfolio variance, integer weights drawn from all {m} instruments: "
          f"relative error against exact")
    print(f"   {'portfolio type':<26}{'count':>6}{'numpy w.S.w':>13}{'numpy var(Xw)':>15}"
          f"{'Bloomberg adj':>15}{'quantised 1e8':>15}")
    truths, floats = [], []
    for label, portfolios in groups.items():
        worst = [0.0] * 4
        for v in portfolios:
            truth = exact_portfolio_variance(exact_r, v)
            w = np.array(v, dtype=float)
            values = (float(w @ fcov @ w), float(np.var(w @ fl, ddof=1)), float(w @ bcov @ w))
            for i, val in enumerate(values):
                worst[i] = max(worst[i], _rel(val, truth))
            q = qacc.portfolio_variance(v, 1, S8)
            worst[3] = max(worst[3], (abs(q - truth) / truth).to_float())
            truths.append(truth)
            floats.append(values[0])
        print(f"   {label:<26}{len(portfolios):>6}" + "".join(f"{e:>14.1e} " for e in worst),
              flush=True)
    order_true = sorted(range(len(truths)), key=lambda i: truths[i])
    order_float = sorted(range(len(floats)), key=lambda i: floats[i])
    print(f"   risk ranking of all {len(truths)} portfolios: "
          f"{sum(a != b for a, b in zip(order_true, order_float))} positions differ (numpy vs exact)")
    via_gram = core_acc.portfolio_variance(minvar_int, 1, core_scales)
    assert via_gram == truths[80], "v'Kv must equal the direct portfolio-series variance"
    print("   cross-check: v'Kv from the exact core Gram matrix equals the direct series result")


def section_var(series, tickers, exact_r, fl, rng, portfolios=10, holdings=100):
    m, n = len(tickers), len(exact_r[0])
    last = [QUANTUM * series[t].units[-1] for t in tickers]
    flast = np.array([p.to_float() for p in last])
    alphas = (Rational(95, 100), Rational(975, 1000), Rational(99, 100))
    worst_es, worst_var, picks, total = 0.0, 0.0, 0, 0
    for _ in range(portfolios):
        qty = [0] * m
        for i in rng.sample(range(m), min(holdings, m)):
            qty[i] = rng.randint(-5000, 5000)
        held = [(exact_r[i], last[i] * q) for i, q in enumerate(qty) if q]
        losses = [-sum((r[t] * e for r, e in held), Rational(0)) for t in range(n)]
        floss = -(np.array(qty, dtype=float) * flast) @ fl
        exact_order = sorted(range(n), key=lambda t: losses[t])
        float_order = list(np.argsort(floss, kind="stable"))
        fsorted = np.sort(floss)
        for a in alphas:
            k = -((-a.num * n) // a.den)
            var, es = historical_var(losses, a), historical_es(losses, a)
            af = a.to_float()
            f_es = (fsorted[k:].sum() + (k - af * n) * fsorted[k - 1]) / (n * (1 - af))
            worst_var = max(worst_var, _rel(fsorted[k - 1], var))
            worst_es = max(worst_es, _rel(f_es, es))
            picks += exact_order[k - 1] != float_order[k - 1]
            total += 1
    print(f"\n4. Historical VaR and expected shortfall ({portfolios} random integer-share portfolios "
          f"of {min(holdings, m)} names, {n} scenarios, 95% / 97.5% / 99%)")
    print(f"   numpy picks a different VaR scenario in {picks} of {total} cases")
    print(f"   relative error: VaR max {worst_var:.1e}, expected shortfall max {worst_es:.1e}",
          flush=True)


def section_ols(core, fl_core, acc, scales):
    idx = {t.split()[0]: i for i, t in enumerate(core)}
    cases = {
        "AAPL on MSFT, NVDA, AMZN": ("AAPL", ["MSFT", "NVDA", "AMZN"]),
        "META on GOOGL, GOOG, MSFT (near-collinear)": ("META", ["GOOGL", "GOOG", "MSFT"]),
    }
    print("\n5. Multi-factor OLS betas: numpy least squares against the exact solution")
    for label, (y, xs) in cases.items():
        if y not in idx or any(x not in idx for x in xs):
            print(f"   {label}: skipped, an instrument is not in the panel")
            continue
        yi, xi = idx[y], [idx[x] for x in xs]
        exact = ols(acc, yi, xi, scales)
        design = np.column_stack([fl_core[i] for i in xi] + [np.ones(fl_core.shape[1])])
        coef, *_ = np.linalg.lstsq(design, fl_core[yi], rcond=None)
        normal = np.linalg.solve(design.T @ design, design.T @ fl_core[yi])
        e_lstsq = max(_rel(c, b) for c, b in zip(coef, exact.betas))
        e_normal = max(_rel(c, b) for c, b in zip(normal, exact.betas))
        betas = ", ".join(f"{b.to_float():+.4f}" for b in exact.betas)
        print(f"   {label}")
        print(f"     exact betas {betas}; R^2 {exact.r_squared.to_float():.4f}; "
              f"condition number {np.linalg.cond(design[:, :-1]):.0f}")
        print(f"     beta relative error: lstsq {e_lstsq:.1e}, normal equations {e_normal:.1e}")


def main(data_dir="discrete_quant/discrete/data"):
    try:
        series, dates, failures, partial = aligned_universe(data_dir)
    except ValueError as exc:
        sys.exit(f"cannot run: {exc}")
    tickers = sorted(series)
    n = len(dates) - 1
    print("PORTFOLIO RISK PARITY ON REAL DAILY DATA")
    describe_panel(data_dir, series, dates, failures, partial)
    core = [f"{s} US Equity" for s in CORE if f"{s} US Equity" in series]
    print(f"   core for the fully rational matrix sections: {len(core)} of {len(CORE)} named large caps",
          flush=True)
    exact_r = [[g - 1 for g in series[t].gross] for t in tickers]
    fr = float_returns(series, 0, n)  # subtraction-first: the fairer float form
    fl = np.array([fr[t] for t in tickers])
    px = pd.read_csv(f"{data_dir}/adjusted.csv").pivot(index="date", columns="ticker", values="close")
    bbg = px.loc[dates, tickers].pct_change().iloc[1:].to_numpy().T
    quant = [[quantise_return(r, S8).value for r in col] for col in exact_r]
    pos = {t: i for i, t in enumerate(tickers)}
    core_r = [exact_r[pos[t]] for t in core]
    core_fl = np.array([fr[t] for t in core])
    rng = random.Random(20261217)
    acc, scales = section_core_covariance(core, core_r, core_fl)
    qacc = section_panel_covariance(quant)
    section_portfolios(tickers, exact_r, fl, bbg, qacc, acc, scales, core, rng)
    section_var(series, tickers, exact_r, fl, rng)
    section_ols(core, core_fl, acc, scales)


if __name__ == "__main__":
    main(*sys.argv[1:])
