"""Portfolio risk parity on real daily data (experiment B5, arithmetic part).

Truth is exact: rational corporate-action-adjusted returns, integer weights,
no rounding anywhere. Against it, the same quantities computed in float64 with
numpy from the same inputs, from Bloomberg's adjusted closes, and from returns
quantised at S = 1e8.

    discrete/.venv/bin/python -m discrete.real_risk
"""

import random
import sys
import time
from fractions import Fraction
from statistics import median

import numpy as np
import pandas as pd

from .moments import Moments
from .parity import BRACKET
from .rational import Rational
from .real_parity import float_returns
from .realdata import QUANTUM, aligned_universe, manifest
from .returns import common_denominator, quantise_return
from .risk import (
    GramAccumulator, historical_es, historical_var, ols, psd_check,
)

S8 = 10**8


def _rel(value, exact):
    """|value - exact| / |exact| as a float, measured exactly. Where the exact
    value is zero there is no relative error; the absolute error is returned."""
    exact = exact.as_fraction() if isinstance(exact, Rational) else exact
    diff = abs(Fraction(float(value)) - exact)
    return float(diff / abs(exact)) if exact else float(diff)


def exact_portfolio_variance(returns, v):
    """Exact variance of sum_i v_i r_i from the portfolio's own return series."""
    z = [sum((r * w for r, w in zip(row, v) if w), Rational(0)) for row in zip(*returns)]
    ints, scale = common_denominator(z)
    return Moments.from_pairs(ints, ints).variance_x(scale)


def section_covariance(tickers, exact_r, fl, window=30):
    m, n = len(tickers), len(exact_r[0])
    print(f"\n1. Covariance matrix ({m} instruments)")
    ints, scales = zip(*(common_denominator(r) for r in exact_r))
    t0 = time.perf_counter()
    acc = GramAccumulator.from_columns(ints)
    cov = acc.covariance(scales)
    t_exact = time.perf_counter() - t0
    t0 = time.perf_counter()
    fcov = np.cov(fl)
    t_float = time.perf_counter() - t0
    errs = [_rel(fcov[i, j], cov[i][j]) for i in range(m) for j in range(i, m)]
    print(f"   full sample, {n} days: numpy.cov relative error max {max(errs):.1e}, "
          f"median {median(errs):.1e}")
    t0 = time.perf_counter()
    res = psd_check(acc.K())
    t_psd = time.perf_counter() - t0
    print(f"   exact PSD test: is_psd={res.is_psd}, rank {res.rank} of {m}; "
          f"numpy smallest eigenvalue {np.linalg.eigvalsh(fcov)[0]:.3e}")
    print(f"   time: exact Gram {t_exact:.1f}s, exact PSD test {t_psd:.1f}s, numpy.cov {t_float:.4f}s")

    starts = list(range(0, n - window + 1, window))
    negative = rank_differs = 0
    worst, ranks = 0.0, set()
    for lo in starts:
        cols = [common_denominator(r[lo:lo + window])[0] for r in exact_r]
        res = psd_check(GramAccumulator.from_columns(cols).K())
        if not res.is_psd:
            raise AssertionError("an exact Gram matrix on common rows must be PSD")
        ranks.add(res.rank)
        f = np.cov(fl[:, lo:lo + window])
        eig = np.linalg.eigvalsh(f)
        negative += eig[0] < 0
        worst = min(worst, eig[0] / eig[-1])
        rank_differs += np.linalg.matrix_rank(f) != res.rank
    print(f"   {len(starts)} windows of {window} days (fewer days than instruments, so the matrix is singular):")
    print(f"     exact: PSD in all {len(starts)}; exact rank {min(ranks)} to {max(ranks)} "
          f"(at most {window - 1} is possible)")
    print(f"     numpy: smallest eigenvalue negative in {negative} of {len(starts)} "
          f"(worst {worst:.1e} of the largest); tolerance-based matrix_rank differs "
          f"from the exact rank in {rank_differs}")
    return acc, scales


def section_portfolios(tickers, exact_r, fl, bbg, quant, acc, scales, rng):
    m = len(tickers)
    fcov, bcov = np.cov(fl), np.cov(bbg)
    qacc = GramAccumulator.from_columns(quant)
    idx = {t: i for i, t in enumerate(tickers)}

    def hedge(a, b):
        v = [0] * m
        v[idx[a]], v[idx[b]] = 1, -1
        return v

    minvar = np.linalg.solve(fcov, np.ones(m))
    minvar_int = [int(round(x)) for x in minvar / np.abs(minvar).max() * 10000]
    groups = {
        "long-only, random": [[rng.randint(1, 100) for _ in range(m)] for _ in range(40)],
        "long/short, random": [[rng.randint(-100, 100) for _ in range(m)] for _ in range(40)],
        "share-class hedge": [hedge("GOOGL US Equity", "GOOG US Equity")],
        "minimum variance": [minvar_int],
    }
    print("\n2. Portfolio variance, integer weights: relative error against exact")
    print(f"   {'portfolio type':<22}{'count':>6}{'numpy w.S.w':>13}{'numpy var(Xw)':>15}"
          f"{'Bloomberg adj':>15}{'quantised 1e8':>15}")
    truths, floats = [], []
    for label, portfolios in groups.items():
        worst = [0.0] * 4
        for v in portfolios:
            truth = exact_portfolio_variance(exact_r, v)
            w = np.array(v, dtype=float)
            f1 = float(w @ fcov @ w)
            f2 = float(np.var(w @ fl, ddof=1))
            f3 = float(w @ bcov @ w)
            q = qacc.portfolio_variance(v, 1, S8)
            for i, val in enumerate((f1, f2, f3)):
                worst[i] = max(worst[i], _rel(val, truth))
            worst[3] = max(worst[3], (abs(q - truth) / truth).to_float())
            truths.append(truth)
            floats.append(f1)
        print(f"   {label:<22}{len(portfolios):>6}" + "".join(f"{e:>14.1e} " for e in worst))
    order_true = sorted(range(len(truths)), key=lambda i: truths[i])
    order_float = sorted(range(len(floats)), key=lambda i: floats[i])
    print(f"   risk ranking of all {len(truths)} portfolios: "
          f"{sum(a != b for a, b in zip(order_true, order_float))} positions differ (numpy vs exact)")
    v = groups["long/short, random"][0]
    t0 = time.perf_counter()
    via_gram = acc.portfolio_variance(v, 1, scales)
    t_gram = time.perf_counter() - t0
    assert via_gram == truths[40]
    print(f"   cross-check: v'Kv from the exact Gram matrix equals the direct series result "
          f"({t_gram:.1f}s for one portfolio)")


def section_var(series, tickers, exact_r, fl, rng, portfolios=25):
    m, n = len(tickers), len(exact_r[0])
    last = [QUANTUM * series[t].units[-1] for t in tickers]
    flast = np.array([p.to_float() for p in last])
    alphas = (Rational(95, 100), Rational(975, 1000), Rational(99, 100))
    worst_es, worst_var, picks, total = 0.0, 0.0, 0, 0
    for _ in range(portfolios):
        qty = [rng.randint(-5000, 5000) for _ in range(m)]
        exposure = [p * q for p, q in zip(last, qty)]
        losses = [-sum((r[t] * e for r, e in zip(exact_r, exposure)), Rational(0))
                  for t in range(n)]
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
    print(f"\n3. Historical VaR and expected shortfall ({portfolios} random integer-share portfolios, "
          f"{n} scenarios, 95% / 97.5% / 99%)")
    print(f"   numpy picks a different VaR scenario in {picks} of {total} cases")
    print(f"   relative error: VaR max {worst_var:.1e}, expected shortfall max {worst_es:.1e}")


def section_ols(tickers, fl, acc, scales):
    idx = {t: i for i, t in enumerate(tickers)}
    cases = {
        "AAPL on MSFT, NVDA, AMZN": ("AAPL", ["MSFT", "NVDA", "AMZN"]),
        "META on GOOGL, GOOG, MSFT (near-collinear)": ("META", ["GOOGL", "GOOG", "MSFT"]),
    }
    print("\n4. Multi-factor OLS betas: numpy least squares against the exact solution")
    for label, (y, xs) in cases.items():
        yi, xi = idx[f"{y} US Equity"], [idx[f"{x} US Equity"] for x in xs]
        exact = ols(acc, yi, xi, scales)
        design = np.column_stack([fl[i] for i in xi] + [np.ones(fl.shape[1])])
        coef, *_ = np.linalg.lstsq(design, fl[yi], rcond=None)
        normal = np.linalg.solve(design.T @ design, design.T @ fl[yi])
        e_lstsq = max(_rel(c, b) for c, b in zip(coef, exact.betas))
        e_normal = max(_rel(c, b) for c, b in zip(normal, exact.betas))
        betas = ", ".join(f"{b.to_float():+.4f}" for b in exact.betas)
        print(f"   {label}")
        print(f"     exact betas {betas}; R^2 {exact.r_squared.to_float():.4f}; "
              f"condition number {np.linalg.cond(design[:, :-1]):.0f}")
        print(f"     beta relative error: lstsq {e_lstsq:.1e}, normal equations {e_normal:.1e}")


def main(data_dir="discrete/data"):
    try:
        series, dates, failures = aligned_universe(data_dir)
    except ValueError as exc:
        sys.exit(f"cannot run: {exc}")
    tickers = sorted(series)
    n = len(dates) - 1
    exact_r = [[g - 1 for g in series[t].gross] for t in tickers]
    fr = float_returns(series, 0, n)  # subtraction-first: the fairer float form
    fl = np.array([fr[t] for t in tickers])
    px = pd.read_csv(f"{data_dir}/adjusted.csv").pivot(index="date", columns="ticker", values="close")
    bbg = px.loc[dates, tickers].pct_change().iloc[1:].to_numpy().T
    quant = [[quantise_return(r, S8).value for r in col] for col in exact_r]
    rng = random.Random(20261217)
    print("PORTFOLIO RISK PARITY ON REAL DAILY DATA")
    print(f"   {len(tickers)} instruments, {dates[0]} to {dates[-1]}, {n} daily returns each, "
          f"one common calendar")
    print(f"   inputs: {manifest(data_dir)}")
    print(f"   excluded after validation: {sorted(failures) if failures else 'none'}")
    acc, scales = section_covariance(tickers, exact_r, fl)
    section_portfolios(tickers, exact_r, fl, bbg, quant, acc, scales, rng)
    section_var(series, tickers, exact_r, fl, rng)
    section_ols(tickers, fl, acc, scales)


if __name__ == "__main__":
    main(*sys.argv[1:])
