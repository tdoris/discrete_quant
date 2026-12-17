# discrete — exact integer/rational core

Experimental. Implements the Track A "exact core" (weeks 2–3) of the
*Discrete Market Geometry* technical reference, v0.1: returns, moments,
correlation and volatility with no binary floating point inside the core.

Pure standard library, Python 3.12. This is the reference oracle, written for
clarity rather than speed.

| Module | Contents | Reference |
|---|---|---|
| `rational.py` | `Rational`, `Ordering`, `compare_rational`, `div_round_half_even` | §3 |
| `radical.py` | `RadicalRatio`: signed √ of a rational, exact ordering, certified brackets | §4, §9 |
| `money.py` | `Money`: integer units of a declared quantum and currency | §2 |
| `ladder.py` | `Ladder`, `TickState`, `encode_price`, `decode_price`, tick and monetary distance | §2 |
| `returns.py` | `gross_return`, `net_return`, `ScaledInt`, `quantise_return`, `log_bin`, `log_state` | §3 |
| `moments.py` | `Moments`, `RollingMoments`, `RationalMoments`, `correlation_above`, `compare_correlation(s)`, `moment_bit_bounds` | §4, §13 |
| `baselines.py` | Float64 opponents: naive, corrected two-pass, Welford, Chan–Golub–LeVeque pairwise. Outside the strict core. | §4, §11 A1 |
| `parity.py` | A1 parity harness, synthetic stress scenarios and report | §11 A1 |
| `realdata.py` | Exact corporate-action-adjusted returns from unadjusted closes, splits and dividends; validation against Bloomberg adjusted closes | §3, §11 |
| `real_parity.py` | A1 parity on real daily data | §11 A1 |
| `risk.py` | `GramAccumulator`, exact covariance and portfolio variance, `psd_check`, `shrink`, `solve_exact`, `ols`, `historical_var`, `historical_es`, risk-budget predicates | §9 |
| `dependence.py` | `CountTable`, `CountTensor`, `Bands`, directional agreement, total variation, chi-squared, exact mutual-information comparison, shrunk conditionals, Kendall tau-b | §5 |
| `paths.py` | `PathStats` (total and quadratic variation, efficiency, reversals, jump histogram, drawdown, dwell), tick, money and log coordinates | §6 |
| `clocks.py` | Displacement, virtual-crossing and directional-change clocks, `event_stream`, `event_spectrum`, `JointDisplacementClock` | §7 |
| `dynamics.py` | `TransitionCounts`, `TransitionMatrix` (exact powers, certified fixed-point bounds, stationary distribution), `HoldingTimes`, graph Laplacians and polynomial filters, word and subsequence counts | §8 |
| `experiments/design.py` | Frozen design of the Track B walk-forward experiments: horizons, partitions, feature sets, endpoints, bootstrap | §11 |
| `experiments/run.py` | Runs B1–B4 on the real panel; the holdout only with `--holdout` | §11 B1–B4 |
| `native/` | C++ extensions, each tested for equality against the Python core. `_kernels`: 128-bit overflow-checked moments, Gram matrix, Kendall counts, path statistics, event counts. `psd.py`: the exact PSD test two ways, GMP Bareiss (`psd_check_gmp`) and multi-modular with exact certification (`psd_check_modular`), plus big-integer pair moments. `bench.py` compares them. Build with `sh discrete/native/build.sh` | §4–7, §9 |
| `real_risk.py` | Portfolio risk parity on real daily data | §11 B5 |
| `real_dynamics.py` | Direction-state Markov models on real daily data: exact transitions, run lengths, out-of-sample order comparison | §8 |
| `real_paths.py` | Path statistics and event clocks on real daily data, exact states against float64 | §6–7 |
| `tools/fetch_daily.R` | Pulls the daily inputs through the streamline Bloomberg helpers | §11 |

The specification is in `reference/` (original `.docx` and a plain-text
conversion).

## Rules of the core

- Only Python `int` goes in. `float`, `bool` and fixed-width integers such as
  `numpy.int64` raise `StrictTypeError`; convert with `int(x)` at the boundary.
- Floats come out only through the explicit `to_float()` methods.
- Undefined quantities (correlation of a constant series, variance with n < 2,
  returns from non-positive prices) raise `UndefinedError`. They are never
  encoded as zero or NaN.
- Scales, currencies, quanta and ladder versions never mix silently.

## Example

```python
from discrete import Money, Rational, Moments, net_return, quantise_return, correlation_above

cent = Rational(1, 100)
r = net_return(Money.parse("100.03", cent, "USD"), Money.parse("100.07", cent, "USD"))
# Rational(4, 10003)
x = quantise_return(r, 10**6)          # ScaledInt(400, 1000000)

m = Moments.from_pairs((1, 2, 3, 4, 5), (1, 3, 4, 4, 5))
m.correlation()                        # exactly 45/sqrt(2300), kept symbolic
correlation_above(m, Rational(4, 5))   # True, decided in integers
```

## Tests

From the repository root:

```
python3 -m unittest discover -s discrete/tests -t .
```

The suite covers the §13 property list for this layer, using
`fractions.Fraction` as an independent oracle and the document's worked
examples as fixtures.

## A1 parity report

```
python3 -m discrete.parity
```

Prints float64-versus-exact error on identical integer inputs, float64 and
quantised returns against exact rational returns, how far each computation
moves under reordering and repartitioning, and runtime, on synthetic data.

For real daily data:

```
# needs streamline and Bloomberg; arguments: index, output directory, start, end
Rscript discrete/tools/fetch_daily.R "SPX Index" discrete/data_sp500
uv venv discrete/.venv --python 3.12
uv pip install --python discrete/.venv/bin/python -r discrete/requirements-research.txt
sh discrete/native/build.sh                           # optional C++ kernels; needs g++
discrete/.venv/bin/python -m discrete.real_parity discrete/data_sp500 5000 5000
discrete/.venv/bin/python -m discrete.real_paths  discrete/data_sp500
discrete/.venv/bin/python -m discrete.real_dynamics discrete/data_sp500
discrete/.venv/bin/python -m discrete.real_risk   discrete/data_sp500   # long
```

The universe is point-in-time: every member of the index at each year start in
the window and at the end date. The studies then use a balanced panel, the
instruments that pass validation and share the full calendar. Instruments with
a shorter history, or whose returns do not reconcile with Bloomberg's adjusted
series (spin-offs and other unmodelled actions), are counted and left out.
The two numbers after the directory in `real_parity` are how many randomly
sampled pairs to use for the full sample and for the 60-day windows; omit them
for every pair.

The fetch writes CSVs to its output directory, which is git-ignored: market data
stays out of the repository. numpy and pandas are needed only for the
research baselines; the core and its tests use the standard library alone.

## Not yet built

The effective-dated rules registry; intraday data; factor and sector controls,
turnover and cost assumptions in the walk-forward experiments.
