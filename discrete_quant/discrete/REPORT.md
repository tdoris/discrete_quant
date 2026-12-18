# Discrete Market Geometry: findings

Package `discrete_quant/discrete/`. Results as of 17 December 2026.

The project explores discrete formulations (integers, rationals, finite states, event counts) of
methods that are normally built on real-valued arithmetic. This report states what those formulations
look like on real data: where they coincide with the real-valued method, what they provide that the
real-valued method does not, what they cost, and how much information the discrete statistics carry.

## Findings

1. **Each method in the reference has a discrete formulation that runs at index scale.** Returns,
   moments, correlation, covariance, positive-semidefinite tests, least squares, path statistics, event
   clocks, dependence counts and transition models are all computed on integers and rationals. A
   534-instrument exact covariance matrix is built and certified positive definite in about 6 seconds.
2. **On identical inputs the discrete and float64 results coincide.** They agree to about 1e-13 and give
   the same rankings, threshold decisions, VaR scenarios and model selections. The discrete forms are
   numerically equivalent replacements; what they add is of a different kind (finding 3).
3. **The discrete formulations give decisions, not estimates with a tolerance.** They return an exact
   rank and a definiteness certificate, resolve exact ties, give price states that do not drift, give
   identical results on every backend, and keep undefined values and off-ladder prices explicit.
4. **The inputs set the accuracy, for either arithmetic.** Rebuilding returns exactly from unadjusted
   prices and corporate actions, or taking the vendor's adjusted series, differs by about 6e-5 in
   correlation. The fixed-point scale at which returns are held has a measurable effect down to 1e-8.
5. **As forecasting features, the discrete statistics carry about the same information as their
   real-valued analogues.** Kendall's tau behaves like Spearman correlation, total variation like mean
   absolute return, and event counts like realised volatility. Adding the discrete family to standard
   baselines changes out-of-sample squared error by between -0.8% and +0.6% of the label's variance.
6. **Tick data is discrete by construction, and the ladder is only part of the tape.** Between 17% and
   92% of last-sale-eligible prints are sub-penny and are not states of the one-cent ladder. On the
   ladder, tick paths show bid-ask bounce and event counts that approach diffusive scaling once the
   threshold is clear of the spread.
7. **Exact arithmetic costs one to three orders of magnitude in time** against numpy, depending on the
   method, after native kernels.

## Discrete counterparts

| Real-valued method | Discrete formulation | What it returns | Agreement with float64 on the same inputs |
|---|---|---|---|
| Adjusted return series | Rational gross return from unadjusted close, split ratio and cash dividend | Exact rational per day, checked against the vendor series | Reconciles for 594 of 595 instruments |
| Mean, variance, correlation | Integer power sums; correlation as a rational times a square root | Exact value; exact comparison of two correlations | Max error 2.1e-15 (full sample), 7.6e-15 (60-day windows); no ranking moved |
| Covariance matrix, eigenvalue PSD check | Integer Gram matrix, fraction-free elimination | Certificate of definiteness and exact rank | Covariance entries within 1.7e-13; rank agrees in every window |
| Portfolio variance, VaR, OLS | Rational quadratic forms, exact order statistics, exact normal equations | Exact values and exact scenario choice | Within 1.5e-13 (variance), 3.2e-13 (betas); same scenario in 30 of 30 |
| Log price | Integer log state on a geometric grid, certified by integer comparison | State index anchored to a reference price | 14 of 664,296 observations differ, all exact ties |
| Realised volatility, mean absolute return | V1, V2, efficiency, reversal rate, jump histogram on states | Integer path statistics | Identical on the same states |
| Volatility in calendar time | Displacement, crossing and directional-change event counts | Event counts per threshold and their scaling | Identical on the same states |
| Pearson and Spearman dependence | Count tables, Kendall concordance counts, directional agreement, mutual information | Integer counts and certified comparisons | Not applicable (no float counterpart computed) |
| Autoregressive models | Transition counts and rational transition matrices of any order | Exact stationary distributions, certified long-horizon bounds | Same model selected for every instrument |

## Findings in detail

### Returns and corporate actions

- The exact return is `G_t = s_t * P_t / ((P_{t-1} - D_t) * v_t)` with split ratio `s`, cash dividend
  `D` and vendor factor `v` (1 except for distributions with no exact description).
- 594 of 595 instruments reconcile with Bloomberg's adjusted series on every day. CRH does not: on
  three dates its reported dividend does not match what the adjusted series implies.
- 34 returns (spin-offs and similar distributions) have no exact description in the data. They use
  Bloomberg's printed adjustment factor, a rounded decimal, and are flagged as exact functions of a
  rounded input.
- 473 returns reconcile only after allowing for the rounding of Bloomberg's adjustment factor (about
  the sixth decimal).
- When two cash dividends share an ex-date, Bloomberg's series matches their sum on most dates and one
  factor per payment on 9. On 4 further dates both forms reconcile and the vendor series cannot tell
  them apart. The choice is fitted to the vendor series, not derived from a rule.
- 13 of 8,658 corporate actions cannot be confirmed: removing them still reconciles. In 11 the
  adjusted quote around the date is too coarse to tell, one is a vendor factor of exactly 1, and one
  belongs to CRH.

### Moments and correlation

534 instruments, 5,000 sampled pairs. Differences are from the exact rational result.

| Input or arithmetic | Full sample: max correlation difference | Full sample: rankings moved | 60-day windows: max correlation difference | 60-day windows: rankings moved | Threshold decisions changed |
|---|---|---|---|---|---|
| float64 on the same inputs | 2.1e-15 | 0 of 5,000 | 7.6e-15 | 0 of 100,000 | 0 |
| Returns held as integers at scale 1e-8 | 2.5e-8 | 2 | 2.0e-7 | 12 | 0 |
| Returns held as integers at scale 1e-6 | 2.9e-6 | 44 | 2.2e-5 | 2,473 | 0 |
| Returns held as integers at scale 1e-4 | 2.8e-4 | 2,229 | 2.0e-3 | 74,459 | 92 |
| Bloomberg adjusted series | 5.8e-5 | 204 | 6.2e-4 | 9,952 | 4 |

- The integer formulation needs a scale. At 1e-8 it is close to the rational result; at one basis
  point it moves most rankings in 60-day windows.
- The vendor's adjusted series sits between the 1e-4 and 1e-6 scales.
- Time for 5,000 pairs: exact rational 23 s, integer moments at a fixed scale 0.7 s, numpy 0.02 s.

### Covariance, definiteness and risk

- The exact test certifies the 534 x 534 covariance matrix positive definite at full rank.
- In windows with fewer days than instruments the exact test certifies the matrix positive
  semidefinite and gives its rank (249 of 534 for a 250-day window). A float eigenvalue decomposition
  returns a smallest eigenvalue within rounding of zero (worst -2.9e-16 of the largest), and a
  tolerance-based rank that matched the exact rank in every window.
- Portfolio variance for 82 portfolios, risk ranking, VaR scenario choice and OLS betas all agree with
  numpy (table above). With Bloomberg's adjusted series as input, portfolio variance differs by up to
  5.7e-5 relative; with returns at scale 1e-8, by up to 2.0e-7.

### Log states and path statistics

534 instruments, daily data, ten basis points per state.

- Integer log states anchored to a reference price do not drift. Summing independently binned daily
  returns drifts by about 620 states over the sample.
- Float64 on the same inputs gives a different state on 14 of 664,296 observations. All 14 are exact
  ties, where the price is exactly on a state boundary.
- Bloomberg's adjusted series gives a different state on 738 observations across 299 instruments, and
  a different event count at the one-state threshold for 59 instruments.
- Certifying a state does not require exact logarithms. A float logarithm proposes the state and
  integer comparisons accept or correct it: 2.4 s for 595 instruments.

### Event clocks

- On daily data the event-count ratio N(h)/N(2h) runs from 1.06 to 2.6, below the diffusion value of
  4, because one daily observation often crosses several thresholds. Daily sampling is too coarse for
  the event clock to be distinct from calendar time.
- On ticks the ratio runs from 2.7 at one tick to 3.8 at 16 to 32 ticks, approaching 4 once the
  threshold is clear of the spread.

### Finite-state dynamics

- Daily direction has almost no memory. A model that ignores the past predicts the second half of the
  sample best for 479 of 534 instruments.
- Tick direction has memory for low-priced names. For F, T and PFE a first-order model needs 0.68 to
  0.86 bits per move against 1.00 for a coin flip. For most other names the gain is 1% to 2%, and for
  BAC and DIS the Markov models are worse than the coin flip.

### The tick tape

10 instruments, 20 sessions, per-session medians.

| Instrument | Price | Prints | Eligible to set last sale | Sub-penny share of eligible | Unchanged tick | Reversal rate |
|---|---|---|---|---|---|---|
| F | 11.68 | 124,784 | 45.4% | 42.8% | 93.1% | 0.820 |
| T | 22.60 | 134,460 | 46.7% | 40.0% | 93.2% | 0.752 |
| PFE | 28.38 | 130,664 | 42.5% | 35.9% | 91.6% | 0.711 |
| BAC | 47.35 | 191,474 | 47.5% | 60.4% | 93.5% | 0.630 |
| INTC | 55.13 | 565,134 | 45.0% | 29.2% | 80.7% | 0.560 |
| KO | 95.45 | 278,482 | 19.5% | 61.5% | 83.5% | 0.545 |
| CSCO | 105.20 | 226,046 | 30.9% | 18.0% | 63.3% | 0.561 |
| DIS | 129.20 | 127,694 | 27.8% | 91.9% | 87.1% | 0.795 |
| XOM | 160.97 | 140,210 | 21.8% | 17.1% | 61.4% | 0.543 |
| JPM | 316.27 | 141,272 | 29.9% | 18.9% | 51.0% | 0.575 |

- More than half of all prints carry a condition code that stops them setting the last sale (mostly
  odd lots).
- Sub-penny prints are counted and left out of tick paths, not rounded. BAC, KO and DIS trade mostly
  off the ladder in this sample, so their tick paths are sparse and their results are the least
  reliable.
- A random walk reverses half the time. Low-priced names reverse 71% to 82% of the time, which is
  bid-ask bounce.
- No print is finer than 1/10000 of a dollar, so four-decimal storage is exact. Float64 and exact log
  states agree on all 16.0 million eligible prints.

### Information content of the discrete statistics

Each experiment adds one discrete feature family to standard real-valued baselines for one forecast,
walk-forward. The figure is the out-of-sample squared error with baselines only minus the error with
the discrete family added, as a share of the label's cross-sectional variance. Positive means the
discrete family reduced the error. Intervals are block bootstraps over dates.

| Experiment | Forecast | Discrete family | Baseline error | Change (95% interval) | 98.75% interval |
|---|---|---|---|---|---|
| B1 | 60-day pair correlation | Kendall counts, directional agreement, bands | 0.7240 | +0.0008 [-0.0004, +0.0018] | [-0.0006, +0.0020] |
| B2 | 20-day realised volatility | V1, V2, efficiency, reversals | 0.4878 | +0.0063 [-0.0003, +0.0113] | [-0.0014, +0.0130] |
| B3 | 20-day realised volatility | Event counts | 0.4891 | +0.0017 [+0.0003, +0.0032] | [-0.0000, +0.0035] |
| B4 | 20-day relative return of a pair | Relative-state geometry | 0.9998 | +0.0003 [-0.0015, +0.0018] | [-0.0018, +0.0022] |
| I1 | Next half hour's realised volatility | Tick V1, V2, reversals, event counts | 0.2247 | -0.0076 [-0.0127, -0.0022] | |

Daily rows: holdout, 11 to 13 rebalance dates, about 500 instruments and 2,100 sampled pairs per date.
Intraday row: holdout, 5 days, 10 instruments.

- The discrete statistics are close substitutes for their real-valued analogues. Kendall's tau has the
  same rank correlation with future correlation as Spearman (0.5245 against 0.5248). Log V1 matches
  log mean absolute return. Event counts match realised volatility.
- Because they are substitutes, adding them to the baselines changes little. No daily interval
  excludes zero at the multiple-comparison level; B3's unadjusted interval does by a small margin.
- With liquidity and sector controls in both models the daily changes are +0.0009, +0.0045, +0.0015
  and +0.0003.
- Intraday, the tick statistics have a rank correlation of 0.25 to 0.30 with the label against 0.78
  for one-minute realised volatility, and adding them made the pooled forecast slightly worse (on 4 of
  5 holdout days; validation -0.0038 [-0.0102, +0.0027]). Tick counts are not comparable across price
  levels and the model is pooled across instruments, which accounts for part of that gap.
- B4's label is unpredictable from any feature tested (error share 1.00). A trading illustration on
  it, at 5 basis points per dollar traded, returns -32 bp of capital per 20-day period for the
  baseline and -56 bp with the discrete family; the difference is -24 bp [-190, +86].
- B1 pair selection replaces 19% to 27% of the top decile every 20 days, for every feature.

### Cost

| Task | Python core | Native |
|---|---|---|
| Exact PSD test, 501 x 501 integer matrix | 2,597 s | 27 s (GMP, 24 threads); 5.6 s (multi-modular, 24 threads) |
| Exact PSD test, 40 x 40 rational matrix (18,000-bit entries) | 143 s | 3.6 s (GMP); 24 s (multi-modular) |
| Exact pair moments, 5,000 pairs | 219 s | 3.5 s |
| Path, event and Kendall kernels | | 50 to 300 times faster |
| Exact log states, 595 instruments | 58 to 77 s | 2.4 s (Python; float-proposed, integer-certified) |

- Multi-modular elimination is faster on large matrices of small integers; GMP is faster when entries
  are very large.
- All backends return identical results. A kernel that would overflow 128 bits falls back to the
  Python core.
- Loading and validating the 595-instrument universe takes about 10 seconds. The full daily
  walk-forward run takes about 30 seconds and the intraday run about 40.

## Data and scope

- **Daily.** Point-in-time S&P 500 membership from annual snapshots, 3 January 2022 to 16 December
  2026: 595 instruments, 1,244 trading days. The exact-against-float comparisons use the 534
  instruments with a complete history. The forecasting experiments use all 595, each for the dates it
  has.
- **Intraday.** Trade ticks and one-minute quotes for F, T, PFE, INTC, BAC, KO, CSCO, XOM, JPM and
  DIS over 20 sessions (18 November to 16 December 2026): 43.5 million prints inside regular sessions.
- **Code.** 256 tests. The exact core needs only the standard library; the native kernels, numpy
  baselines and studies are optional layers on top.

## Limits

- **The holdout periods have been evaluated more than once.** The daily design has three versions and
  the intraday design two, each frozen before its run, all on the same holdout periods. The figures
  above are from the latest versions; earlier versions gave changes of the same size and sign
  (`discrete_quant/discrete/experiments/holdout_runs.txt`). A clean test needs new data.
- **Intervals rest on few dates:** 11 to 13 daily rebalance dates and 5 intraday days.
- **The experiments are cross-sectional.** They rank instruments within a date and say nothing about
  forecasting the level of the market or of volatility through time.
- **Membership is annual,** so an index addition is seen up to a year late. Instruments that stop
  trading inside a label window are dropped from that date; there are no delisting returns.
- **The sector control uses today's classification** on every date.
- **Intraday coverage is narrow:** 10 instruments, none priced above about 320 dollars, one forecast
  target, one-second timestamps.
- **Vendor-fitted adjustments.** The vendor-factor dates and the sum-or-compound choice for same-day
  dividends are matched to Bloomberg's series and are not independent of it.
- **Not explored.** Order-book and queue states, exchange rule history before the sample, costs
  beyond a flat rate, and ablations by backend, coordinate or clock.
- **Review status.** The code has had three external reviews. The fixes from the third are tested but
  have not been reviewed again.

## Reproducing the numbers

```
sh discrete_quant/discrete/native/build.sh
discrete_quant/discrete/.venv/bin/python -m unittest discover -s discrete_quant/discrete/tests -t .
Rscript discrete_quant/discrete/tools/fetch_daily.R "SPX Index" discrete_quant/discrete/data_sp500
Rscript discrete_quant/discrete/tools/fetch_reference.R discrete_quant/discrete/data_sp500   # factors, sectors, volume
Rscript discrete_quant/discrete/tools/fetch_ticks.R discrete_quant/discrete/data_ticks 20 2026-12-16
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_parity discrete_quant/discrete/data_sp500 5000 5000
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_risk discrete_quant/discrete/data_sp500
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_paths discrete_quant/discrete/data_sp500
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_dynamics discrete_quant/discrete/data_sp500
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_intraday discrete_quant/discrete/data_ticks
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.experiments.run discrete_quant/discrete/data_sp500 [--holdout]
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.experiments.intraday_run discrete_quant/discrete/data_ticks [--holdout]
```

The data directories are not in git.
