# Discrete Market Geometry: results to 17 December 2026

Branch `experimental/discrete-math`, package `discrete/`. This report covers what was built, what the
studies on real data show, and what is still open. The numbers come from the runs listed under
"Reproducing the numbers".

## Summary

1. **Exact arithmetic works at index scale.** Every statistic in the reference (returns, moments,
   correlation, covariance, PSD tests, path statistics, event clocks, transition models) is implemented
   on Python integers and rationals, with C++ kernels for the heavy parts. A 534-name exact covariance
   matrix is built and certified positive definite in about 6 seconds.
2. **Float64 on the same inputs is already accurate.** On identical inputs, numpy agrees with the exact
   answers to about 1e-13 or better, makes no threshold or ranking error on full-sample statistics, and
   picks the same VaR scenario in 30 of 30 cases. Where float differs at all, the cases are exact ties.
3. **The data pipeline matters more than the arithmetic.** Bloomberg's adjusted price series differs
   from exactly rebuilt returns by about 6e-5 in correlation, and moves several thousand rankings in
   short windows. That gap is four to ten orders of magnitude larger than float rounding.
4. **The discrete features add little or nothing to forecasts.** In five frozen walk-forward experiments
   (four daily, one intraday), adding the discrete feature family to standard baselines changes
   out-of-sample squared error by between -0.8% and +0.6% of the label's variance. No holdout interval
   excludes zero after the multiple-comparison adjustment. Kendall's tau behaves like Spearman, total
   variation like mean absolute return, and event counts like realised volatility.
5. **Intraday ticks are where the discrete structure is visible**, but it did not help the one forecast
   tested. Between 17% and 92% of eligible prints are sub-penny and are not states of the quoting
   ladder; tick direction is strongly predictable for low-priced names (bid-ask bounce); adding tick-path
   statistics to half-hour volatility forecasts made them slightly worse on the holdout.

## What was built

| Area | Module | Contents |
|---|---|---|
| Exact core | `rational`, `radical`, `money`, `ladder`, `returns`, `moments`, `risk` | Rationals, ratios with square roots, money on a quantum, tick ladders, exact returns and log states, integer moment accumulators, Gram matrices, fraction-free PSD test, exact least squares |
| Paths and clocks | `paths`, `clocks` | V1, V2, efficiency, reversal rate, jump histogram, drawdown; displacement, virtual-crossing and directional-change clocks; joint clock; event spectrum |
| Dependence | `dependence` | Count tables, Kendall counts, directional agreement, bands, mutual information with certified comparisons |
| Dynamics | `dynamics` | Transition counts of any order, exact transition matrices and stationary distributions, certified long-horizon bounds, holding times, graph Laplacians and filters, word and subsequence counts |
| Rules and storage | `registry`, `storage` | Effective-dated ladders, lot sizes, rounding conventions and corporate actions with a version digest; exact columnar files with separate undefined values; run manifests |
| Native kernels | `native/` | 128-bit overflow-checked kernels, GMP big-integer elimination, multi-modular elimination, automatic backend choice with fallback to the Python core |
| Real data | `realdata`, `intraday`, `tools/` | Bloomberg fetch scripts, exact rebuild of adjusted returns with validation against the vendor series, point-in-time panel, tick loader |
| Studies | `real_parity`, `real_risk`, `real_paths`, `real_dynamics`, `real_intraday` | Exact against float on real data |
| Experiments | `experiments/` | Frozen walk-forward designs and runners for the daily and intraday tests |

256 tests cover the package. The core and its tests need only the standard library; under the system
Python 224 run and 32 that need numpy or the native kernels are skipped.

## Data

**Daily.** Point-in-time S&P 500 membership from annual snapshots, 3 January 2022 to 16 December 2026:
595 instruments, 1,244 trading days. Returns are rebuilt exactly from unadjusted closes, split ratios and
cash dividends, then checked day by day against Bloomberg's adjusted series.

- 594 of 595 instruments now reconcile on every day (it was 558). The remaining one is CRH: on three dates its
  reported dividend does not match what the adjusted series implies. Not investigated further.
- Spin-offs and similar distributions have no exact description in the data. On those dates (34 returns)
  the return uses Bloomberg's own printed adjustment factor, which is a rounded decimal. These returns
  are exact functions of a rounded input and are flagged as such.
- When two cash dividends share an ex-date, Bloomberg's series is sometimes consistent with their sum
  and sometimes with one adjustment factor per payment. The loader uses the form that reconciles and
  records the choice (9 dates). This is fitted to the vendor series, not derived from a rule.
- The earlier fetch dropped a payment when two identical dividends fell on one date (9 cases). Fixed.
- 13 of 8,658 corporate actions cannot be confirmed by validation: removing them still reconciles. In 11
  the adjusted quote around the date is reported to two decimals or fewer, so it is too coarse to tell;
  one is a vendor factor of exactly 1; one belongs to CRH.
- 473 returns reconcile only after allowing for Bloomberg's rounded adjustment factor (about the sixth
  decimal).

- On 4 further multi-dividend dates both forms reconcile, so the vendor series cannot tell them apart;
  the sum is used and the dates are recorded.

Two panels are used. The four exact-against-float studies use the 534 instruments with a complete
history, because they pair observations by position. The walk-forward experiments use all 595
instruments, each for the dates it has, with index membership taken from the snapshot in force at each
date. Nothing that happens to an instrument later removes its earlier dates: a trading halt ends its
series at the halt, and CRH's three unreconciled returns are unusable only in windows that contain them.

**Intraday.** Trade ticks and one-minute quotes for 10 US large caps over 20 sessions (18 November to
16 December 2026), 43.5 million prints inside regular sessions (27 November closed at 13:00). The fetch was planned for 24 instruments and stopped after 10
because of download time; the 10 are the first in download order (F, T, PFE, INTC, BAC, KO, CSCO, XOM,
JPM, DIS), so the higher-priced names are missing.

## Track A: exact against float

**Correlation and volatility (534 instruments, 5,000 sampled pairs).** Errors are against the exact
rational result.

| Pipeline | Full sample: max correlation error | Full sample: rankings moved | 60-day windows: max correlation error | 60-day windows: rankings moved | Threshold errors |
|---|---|---|---|---|---|
| float64 on the same inputs (three variants) | 2.1e-15 | 0 of 5,000 | 7.6e-15 | 0 of 100,000 | 0 |
| Bloomberg adjusted series | 5.8e-5 | 204 | 6.2e-4 | 9,952 | 4 |
| Returns quantised at 1e-4 | 2.8e-4 | 2,229 | 2.0e-3 | 74,459 | 92 |
| Returns quantised at 1e-6 | 2.9e-6 | 44 | 2.2e-5 | 2,473 | 0 |
| Returns quantised at 1e-8 | 2.5e-8 | 2 | 2.0e-7 | 12 | 0 |

- Float64 never moves a ranking or crosses a threshold. Its error is at the level of rounding.
- Using Bloomberg's adjusted closes moves about one ranking in ten in 60-day windows. Rounding returns to
  a basis point is worse than that; rounding at 1e-6 is comparable; 1e-8 is close to exact.
- Exact rational moments for 5,000 pairs take 23 seconds with the native kernels against 0.02 seconds
  for numpy.

**Risk (534 instruments).**

| Quantity | numpy, same inputs | Bloomberg adjusted series | Returns quantised at 1e-8 |
|---|---|---|---|
| Covariance entries, relative error | at most 1.7e-13 | | |
| Portfolio variance, 82 portfolios, relative error | at most 1.5e-13 | up to 5.7e-5 | up to 2.0e-7 |
| Risk ranking of 82 portfolios | 0 positions differ | | |
| VaR scenario chosen (30 cases) | same in 30 | | |
| OLS betas, relative error | at most 3.2e-13 | | |

- The exact test certifies the full covariance matrix positive definite at rank 534.
- In windows with fewer days than instruments, numpy's smallest eigenvalue is slightly negative in every
  window (worst -2.9e-16 of the largest). The exact test certifies the matrix positive semidefinite and
  gives its rank (249 of 534 for a 250-day window). numpy's tolerance-based rank agreed with the exact
  rank in every window.

**Paths and event clocks (534 instruments, ten basis points per log state).**

- Float64 on the same inputs gives a different state on 14 of 664,296 observations. All 14 are exact
  ties: the price is back exactly on a state boundary and the float product lands just below it.
- Bloomberg's adjusted series gives a different state on 738 observations across 299 instruments, and a
  different event count at the one-state threshold for 59 instruments.
- Summing independently binned daily returns, instead of differencing anchored states, drifts by about
  620 states over the sample. Anchored states do not drift.
- On daily data the event-count ratio N(h)/N(2h) runs from 1.06 to 2.6, well below the diffusion value
  of 4, because one daily observation often crosses several thresholds.

**Finite-state dynamics.** Daily direction has almost no memory. A model that ignores the past predicts
the second half of the sample best for 479 of 534 instruments. Float64 log-likelihoods pick the same
winner as the exact comparison for every instrument.

## Track B: walk-forward experiments on daily data

Each experiment asks whether a discrete feature family adds to standard baselines for one forecast. The
endpoint is the out-of-sample squared error with baseline features minus the error with the discrete
family added, as a share of the label's cross-sectional variance. Positive means the discrete features
helped. Intervals are block bootstraps over rebalance dates.

| Experiment | Forecast | Baseline error | Change from adding discrete (95% interval) | 98.75% interval |
|---|---|---|---|---|
| B1 pair dependence | 60-day pair correlation | 0.7240 | +0.0008 [-0.0004, +0.0018] | [-0.0006, +0.0020] |
| B2 path decomposition | 20-day realised volatility | 0.4878 | +0.0063 [-0.0003, +0.0113] | [-0.0014, +0.0130] |
| B3 event time | 20-day realised volatility | 0.4891 | +0.0017 [+0.0003, +0.0032] | [-0.0000, +0.0035] |
| B4 relative geometry | 20-day relative return of a pair | 0.9998 | +0.0003 [-0.0015, +0.0018] | [-0.0018, +0.0022] |

These are the holdout results of design version 3 (11 to 13 rebalance dates; about 500 instruments and
2,100 sampled pairs per date).

- No interval excludes zero at the adjusted level. B3's unadjusted interval does, by a small margin.
- With liquidity and sector controls in both models the changes are +0.0009, +0.0045, +0.0015 and
  +0.0003; only B3's unadjusted interval excludes zero. The sector control is today's classification
  applied to every date, so it is retrospective.
- Individually, Kendall's tau has the same rank correlation with future correlation as Spearman (0.5245
  against 0.5248). Log V1 matches log mean absolute return. Event counts match realised volatility.
- B4 trading illustration, holdout, cash accounting with 5 basis points on every dollar traded: the
  baseline model returns -32 bp of capital per 20-day period after cost, the model with discrete
  features -56 bp [-213, +82]; the difference is -24 bp [-190, +86]. Neither model has anything to
  trade on: the label is unpredictable here (error share 1.00), and each rebalance trades about three
  dollars per dollar of capital.
- B1 pair selection turnover is similar for every feature: 19% to 27% of the top decile is replaced each
  20 days.

**How to read these.** The design was corrected twice after code review, and each correction was frozen
in a commit before its holdout run:

| Design | What changed | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|
| Version 1 | Balanced panel of instruments with complete histories | +0.0012 | +0.0019 | +0.0012 | +0.0001 |
| Version 2 | Point-in-time universe; endpoint and interval as one ratio; holdout dates untouched unless asked | +0.0002 | +0.0060 | +0.0017 | +0.0002 |
| Version 3 | Later events cannot remove earlier dates; dated membership for market return and bands; hash-sampled pairs; selections made before labels are seen | +0.0008 | +0.0063 | +0.0017 | +0.0003 |

All three use the same calendar period as the holdout. Versions 2 and 3 are therefore corrected
re-estimates of a period already seen, not fresh out-of-sample tests. The conclusion did not change
across versions. The experiments rank instruments within each date and remove the date's average from
the label, so they say nothing about forecasting the level of the market or of volatility through time.

## Intraday

**The tape.** Per-session medians for the 10 instruments:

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

- More than half of all prints carry a condition code that stops them setting the last sale (mostly odd
  lots). Of the rest, 17% to 92% are sub-penny prices and are not states of the one-cent ladder. They
  are counted and left out of tick paths, not rounded. BAC, KO and DIS in this sample trade mostly off
  the ladder; their tick paths are sparse and their results below are the least reliable.
- A random walk reverses half the time. Low-priced names reverse 71% to 82% of the time, which is
  bid-ask bounce.
- Event counts per session scale as N(h)/N(2h) from 2.7 at one tick to 3.8 at 16 to 32 ticks, approaching
  the diffusion value of 4 once the threshold is clear of the spread.
- Tick direction, scored on the second half of the sessions with every model scored on the same moves:
  for F, T and PFE a first-order Markov model needs 0.68 to 0.86 bits per move against 1.00 for a coin flip. For the other names the gain is
  1% to 2%, and for BAC and DIS the Markov models are worse than the coin flip.
- Float64 and exact log states agree on all 16.0 million eligible prints.
- No print in the sample is finer than 1/10000 of a dollar, so the four-decimal files are exact.

**Experiment I1.** Forecast: next half hour's realised volatility for each instrument. Baselines:
realised volatility from one- and five-minute returns, mean absolute return, print count, quoted
spread. Controls in both models: the instrument's own earlier-days level for that half hour, log price,
time of day. Discrete family: tick V1 and V2, reversal rate, unchanged share, displacement and
directional event counts.

| Partition | Baseline error | With discrete | Change (95% interval over days) |
|---|---|---|---|
| Validation, 5 days | 0.2750 | 0.2788 | -0.0038 [-0.0102, +0.0027] |
| Holdout, 5 days | 0.2247 | 0.2322 | -0.0076 [-0.0127, -0.0022] |

Adding the discrete family made the forecast slightly worse in both partitions (worse on 4 of 5 holdout
days). These are the results of the second version of the design. The first built half-hour buckets up
to 16:00 on 27 November, when the exchange closed at 13:00; its holdout change was -0.0066. The second
version ends each session at the actual close. Its holdout days are the same and had been seen. The baselines already explain about three quarters of the variance. Individually the tick
statistics have a rank correlation of about 0.25 to 0.30 with the label against 0.78 for one-minute
realised volatility. Part of that gap is by construction: tick counts are not comparable across price
levels and the model is pooled across instruments. An interval from five days is indicative only.

## Performance

| Task | Python core | Native |
|---|---|---|
| Exact PSD test, 501 x 501 integer matrix | 2,597 s | 27 s (GMP, 24 threads), 5.6 s (multi-modular, 24 threads) |
| Exact PSD test, 40 x 40 rational matrix (18,000-bit entries) | 143 s | 3.6 s (GMP), 24 s (multi-modular) |
| Exact pair moments, 5,000 pairs | 219 s | 3.5 s |
| Path, event and Kendall kernels | | 50 to 300 times faster |
| Exact log states, 595 instruments | 58 to 77 s | 2.4 s (still Python: a better algorithm, not C++) |

- Multi-modular elimination wins on large matrices of small integers; GMP wins when entries are very
  large. The backend picks between them and falls back to the Python core when a kernel is not built or
  a 128-bit sum would overflow. All backends return identical results; the tests assert it.
- The log-state speed-up uses a float logarithm to propose each state and exact integer comparisons to
  accept or correct it. The result is the one the integer comparisons certify.
- Loading and validating the 595-instrument universe takes about 10 seconds in Python and was left as
  it is. The full daily walk-forward run takes about 30 seconds, the intraday run about 40.

## Reviews and what they changed

Three Codex reviews were run. The second found 12 defects, all fixed with regression tests:

- Native kernels: the square of a price jump and the event count could overflow silently at the extremes
  of the 64-bit range. Both are now checked, and event counts are returned as exact integers of any size.
- Backend selection silently truncated floats and booleans to integers. It now refuses them as the core
  does, and recovers correctly from overflow on numpy input.
- Walk-forward design: look-ahead in the choice of universe, holdout dates featurised without the flag,
  and an interval computed for a different quantity from the one displayed. Fixed in version 2.
- Dynamics: unbounded upper bounds in long-horizon powers, transition matrices multiplied without
  checking state order, tuple-valued and `None` states mishandled.
- Smaller items: a mislabelled "days per event" figure, and a function that drained iterators.

The third review confirmed 10 of those 12 as fixed and 2 as partly fixed, and found 20 further items.
All are fixed with regression tests:

- **Remaining look-ahead in the daily experiments.** An instrument was dropped from every date if it
  later failed validation or had a trading halt; membership between two snapshots was assumed
  continuous; the market return and the magnitude bands used every instrument in the file; the pair
  sample depended on which instruments existed. These led to design version 3.
- **Selection after the fact.** Predictions existed only where a label later appeared, so the trading
  and pair-selection illustrations could not pick an instrument that went on to stop trading.
- **Trading illustration.** It summed log returns and ignored the drift of holdings. It now accounts in
  cash and charges cost on the dollars actually traded.
- **Intraday.** The early close on 27 November; quote files missing from the run manifest; Markov orders
  scored on different numbers of moves; a mislabelled seconds-per-event figure.
- **Registry and storage.** Rounding could change a price's currency, rejected prices on a finer
  quantum, and failed at the top of a bounded ladder; segments merged across a change of rounding rule;
  the storage digest did not cover scales or undefined-row positions.
- **Smaller items.** A grid ratio very close to 1 crashed the fast log-state function; an event
  threshold above the 64-bit range raised instead of falling back; a dividend sum above the prior close
  aborted the load; the tick fetch would have rounded any print finer than 1/10000 (none occurred).

The fixes made after the third review have been tested but not independently reviewed again. A second
holdout evaluation of the same design is now refused unless explicitly requested.

## Limits and open items

- **Membership is annual.** Index membership is known from one snapshot a year, so an addition is seen
  up to a year late. Instruments that stop trading inside a label window are dropped from that date
  (no delisting returns).
- **Sectors are current, not historical.** The sector control uses today's GICS classification; 44
  mostly delisted instruments have none and form their own group. It is a retrospective control.
- **The holdout has been seen.** Three daily designs and two intraday designs were evaluated on the same
  holdout periods. A clean test needs new data.
- **Small samples for intervals.** The daily holdout has 11 to 13 rebalance dates and the intraday one 5
  days. B1's bootstrap block was shortened from 6 to 4 dates so that an interval could be formed at all.
- **Intraday coverage.** 10 instruments, 20 sessions, none priced above about 320 dollars. One-second
  timestamps; order within a second is tape order. One forecast target only.
- **Vendor-fitted adjustments.** The vendor-factor dates and the sum-or-compound choice for same-day
  dividends are matched to Bloomberg's series and are not independent of it.
- **Not built.** Order-book and queue states, the exchange-specific rule history before the sample
  (the registry holds only the current US ladder), costs beyond the flat per-leg assumption, and
  ablations by backend, coordinate or clock. Validation and certified brackets remain in Python.

## Reproducing the numbers

```
sh discrete/native/build.sh
discrete/.venv/bin/python -m unittest discover -s discrete/tests -t .
Rscript discrete/tools/fetch_daily.R "SPX Index" discrete/data_sp500
Rscript discrete/tools/fetch_reference.R discrete/data_sp500   # factors, sectors, volume
Rscript discrete/tools/fetch_ticks.R discrete/data_ticks 20 2026-12-16
discrete/.venv/bin/python -m discrete.real_parity discrete/data_sp500 5000 5000
discrete/.venv/bin/python -m discrete.real_risk discrete/data_sp500
discrete/.venv/bin/python -m discrete.real_paths discrete/data_sp500
discrete/.venv/bin/python -m discrete.real_dynamics discrete/data_sp500
discrete/.venv/bin/python -m discrete.real_intraday discrete/data_ticks
discrete/.venv/bin/python -m discrete.experiments.run discrete/data_sp500 [--holdout]
discrete/.venv/bin/python -m discrete.experiments.intraday_run discrete/data_ticks [--holdout]
```

The data directories are not in git. Holdout evaluations are logged in
`discrete/experiments/holdout_runs.txt`: daily version 2 at `8023ee34` and version 3 at `fb173c09`;
intraday version 1 at `53bc4242` and version 2 at `4ccd11bc`. Version 1 of the daily design predates
the log; it was frozen at `f247e3f9`.
