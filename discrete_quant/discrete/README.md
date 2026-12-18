# discrete — exact integer/rational core

Experimental. Implements the *Discrete Market Geometry* technical reference,
v0.1: returns, moments, correlation, risk, path statistics, event clocks and
finite-state dynamics with no binary floating point inside the core, and the
studies and walk-forward experiments that compare them with float64 baselines
on real daily and intraday data.

Results are in [REPORT.md](REPORT.md).

The core is pure standard library, Python 3.12: the reference oracle, written
for clarity. Optional C++ kernels in `native/` return identical results faster.

It is built on the foundation package `dcm` (`../dcm/README.md`):

| Here | From the foundation |
|---|---|
| `Rational` | A strict subclass of `fractions.Fraction`, the foundation's number type. Foundation routines accept a `Rational` as it is; every operator, including `==`, refuses a float or a bool |
| `Ordering`, `StrictTypeError`, `DiscreteError`, `require_int` | The foundation's own. `UndefinedError` extends its `DomainError` |
| `psd_check`, `solve_exact`, `ols`, `TransitionMatrix.stationary` | `linalg.psd_decide` and `linalg.solve` (fraction-free elimination) |
| `quadratic_form`, `apply_matrix`, `dirichlet_energy`, `polynomial_filter`, `walk_counts`, `TransitionMatrix` products and powers | `linalg.matvec`, `dot`, `matmul`, `matpow` in the integer, rational or counting semiring |
| `weighted_laplacian`, `ladder_laplacian`, `gradient` | `structure.graph.laplacian`, `calculus.difference` |
| `kendall_counts` | `stats.rank.kendall` (merge-sort count) |
| `correlation_above`, `compare_correlation(s)` | `stats.sufficient.Correlation` |
| `mutual_information_exp`, `compare_mutual_information` | `information.entropy` |

`Moments` and `GramAccumulator` are the integer-only, fixed-shape cases of the
foundation's `Gram`. They stay separate classes because their per-observation
update is the hot path of the studies and the native kernels fill their fields
directly, but they hold the same numbers: `to_gram()` and `from_gram()` convert
exactly in both directions, with the schema, and
`tests/test_gram_unification.py` checks that merges, removals and read-outs
agree.

Accumulating 30,000 integer pairs (median of 5 runs, Python 3.12.7, one machine;
`python -m discrete_quant.discrete.bench_accumulators` prints the full grid):

| Implementation | Time |
|---|---|
| `Gram.add`, before it held integers natively | 376 ms |
| `Gram.add`, row by row | 37 ms |
| `GramAccumulator`, row by row | 42 ms |
| `Moments.from_pairs` | 18 ms |
| `Gram.of`, a whole block | 9 ms |
| Native kernel (int64 inputs, 128-bit checked) | 6 ms |

- Row by row, the specialised `Moments` is about twice as fast as `Gram`; for a
  whole block `Gram.of` is faster than either, because it sums columns in C.
- `Gram.of` holds the block in memory (2.5 MiB here); row-by-row accumulation
  needs about 1 KiB.
- Widths: 16-bit inputs give 44-bit sums of squares at this size, 64-bit inputs
  140 bits, 256-bit inputs 524 bits. The native kernel takes int64 inputs only (the benchmark uses it up to 62-bit
  values); the Python paths have no limit.

The other integer accumulators (`CountTable`, `TransitionCounts`), `RadicalRatio`,
money, ladders, clocks and path statistics are specific to this package.

| Module | Contents | Reference |
|---|---|---|
| `rational.py` | `Rational`, `Ordering`, `compare_rational`, `div_round_half_even` | §3 |
| `radical.py` | `RadicalRatio`: signed √ of a rational, exact ordering, certified brackets | §4, §9 |
| `money.py` | `Money`: integer units of a declared quantum and currency | §2 |
| `ladder.py` | `Ladder`, `TickState`, `encode_price`, `decode_price`, tick and monetary distance | §2 |
| `returns.py` | `gross_return`, `net_return`, `ScaledInt`, `quantise_return`, `log_bin`, `log_state` | §3 |
| `moments.py` | `Moments`, `RollingMoments`, `RationalMoments`, `correlation_above`, `compare_correlation(s)`, `moment_bit_bounds`, `pair_schema` | §4, §13 |
| `backends.py` | The execution backends for accumulation and for ridge and least-squares solves, each marked exact, certified or approximate | §11 |
| `bench_backends.py` | Reproducible measurements of those backends, with correctness checks; results and findings in [BACKENDS.md](BACKENDS.md) | §11 |
| `bench_accumulators.py` | Time, peak memory and integer width of accumulating second moments: the foundation's `Gram`, `GramAccumulator`, `Moments` and the native kernel on identical seeded data, each checked equal | §4, §11 |
| `baselines.py` | Float64 opponents: naive, corrected two-pass, Welford, Chan–Golub–LeVeque pairwise. Outside the strict core. | §4, §11 A1 |
| `parity.py` | A1 parity harness, synthetic stress scenarios and report | §11 A1 |
| `realdata.py` | Exact corporate-action-adjusted returns from unadjusted closes, splits and dividends; validation against Bloomberg adjusted closes | §3, §11 |
| `real_parity.py` | A1 parity on real daily data | §11 A1 |
| `risk.py` | `GramAccumulator`, exact covariance and portfolio variance, `psd_check`, `shrink`, `solve_exact`, `ols`, `historical_var`, `historical_es`, risk-budget predicates | §9 |
| `dependence.py` | `CountTable`, `CountTensor`, `Bands`, directional agreement, total variation, chi-squared, exact mutual-information comparison, shrunk conditionals, Kendall tau-b | §5 |
| `paths.py` | `PathStats` (total and quadratic variation, efficiency, reversals, jump histogram, drawdown, dwell), tick, money and log coordinates | §6 |
| `clocks.py` | Displacement, virtual-crossing and directional-change clocks, `event_stream`, `event_spectrum`, `JointDisplacementClock` | §7 |
| `dynamics.py` | `TransitionCounts`, `TransitionMatrix` (exact powers, certified fixed-point bounds, stationary distribution), `HoldingTimes`, graph Laplacians and polynomial filters, word and subsequence counts | §8 |
| `registry.py` | `RulesRegistry`: effective-dated ladders, lot sizes, rounding conventions and corporate actions, with a version digest; `snap_units`, `decimal_ladder` | §2, §12 |
| `storage.py` | Exact columnar files (`Column`, `write_table`, `read_table`) with undefined values kept separate; `run_manifest` | §12 |
| `intraday.py` | Trade ticks as exact integer paths: eligibility by condition code, ladder membership, tick coordinates through the registry | §2, §6 |
| `real_intraday.py` | Tick-path geometry, event clocks and tick-direction dynamics on intraday data | §6–8 |
| `experiments/design.py` | Frozen design (version 2) of the Track B walk-forward experiments: horizons, partitions, feature sets, endpoints, bootstrap | §11 |
| `experiments/run.py` | Runs B1–B4 on the point-in-time panel, with sector and liquidity controls, turnover and a cost assumption; the holdout only with `--holdout`, from a committed tree, logged in `experiments/holdout_runs.txt` | §11 B1–B4 |
| `experiments/intraday_design.py`, `intraday_run.py` | Frozen intraday experiment I1: next half hour's realised volatility from calendar-bar baselines with tick-path statistics added | §11 |
| `native/` | C++ extensions, each tested for equality against the Python core. `_kernels`: 128-bit overflow-checked moments, Gram matrix, Kendall counts, path statistics, event counts. `psd.py`: the exact PSD test two ways, GMP Bareiss (`psd_check_gmp`) and multi-modular with exact certification (`psd_check_modular`), plus big-integer pair moments. `bench.py` compares them. Build with `sh discrete_quant/discrete/native/build.sh` | §4–7, §9 |
| `real_risk.py` | Portfolio risk parity on real daily data | §11 B5 |
| `real_dynamics.py` | Direction-state Markov models on real daily data: exact transitions, run lengths, out-of-sample order comparison | §8 |
| `real_paths.py` | Path statistics and event clocks on real daily data, exact states against float64 | §6–7 |
| `tools/fetch_daily.R` | Pulls the daily inputs through the streamline Bloomberg helpers | §11 |
| `tools/fetch_reference.R` | Bloomberg adjustment factors, GICS sectors and daily volume for a fetched directory | §11 |
| `tools/fetch_ticks.R` | Trade ticks and one-minute quotes through the Bloomberg terminal tunnel | §11 |

The specification is in `reference/` (original `.docx` and a plain-text
conversion).

## Rules of the core

- Only Python `int` goes in. `float`, `bool` and fixed-width integers such as
  `numpy.int64` raise `StrictTypeError`; convert with `int(x)` at the boundary.
- Floats come out only through the explicit `to_float()` methods.
- Undefined quantities (correlation of a constant series, variance with n < 2,
  returns from non-positive prices) raise `UndefinedError`. They are never
  encoded as zero or NaN.
- Scales, currencies, quanta and ladder versions never mix silently. `Moments` and
  `GramAccumulator` hold bare integers, so this holds for them when they are built
  with a schema (`pair_schema`, `Moments.from_scaled`): accumulators with different
  series, scales, missing-data policies or populations then refuse to merge
  (`SchemaError`). Without a schema the caller is responsible, as before.

## Example

```python
from discrete_quant.discrete import Money, Rational, Moments, net_return, quantise_return, correlation_above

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
python3 -m unittest discover -s discrete_quant/discrete/tests -t .
```

The suite covers the §13 property list for this layer, using plain
`fractions.Fraction` arithmetic and brute-force definitions as independent
oracles and the document's worked examples as fixtures. `test_foundation.py`
checks each routine delegated to `dcm` against a second, independent route there
(the certified definiteness check, p-adic lifting, the pairwise Kendall count).

## A1 parity report

```
python3 -m discrete_quant.discrete.parity
```

Prints float64-versus-exact error on identical integer inputs, float64 and
quantised returns against exact rational returns, how far each computation
moves under reordering and repartitioning, and runtime, on synthetic data.

For real daily data:

```
# needs streamline and Bloomberg; arguments: index, output directory, start, end
# (writes prices, actions, the universe and the per-snapshot membership table)
Rscript discrete_quant/discrete/tools/fetch_daily.R "SPX Index" discrete_quant/discrete/data_sp500
Rscript discrete_quant/discrete/tools/fetch_reference.R discrete_quant/discrete/data_sp500   # factors, sectors, volume
uv venv discrete_quant/discrete/.venv --python 3.12
uv pip install --python discrete_quant/discrete/.venv/bin/python -r discrete_quant/discrete/requirements-research.txt
sh discrete_quant/discrete/native/build.sh                           # optional C++ kernels; needs g++
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_parity discrete_quant/discrete/data_sp500 5000 5000
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_paths  discrete_quant/discrete/data_sp500
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_dynamics discrete_quant/discrete/data_sp500
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_risk   discrete_quant/discrete/data_sp500
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.experiments.run discrete_quant/discrete/data_sp500        # add --holdout once
# intraday: needs the Bloomberg terminal tunnel on localhost:8194
Rscript discrete_quant/discrete/tools/fetch_ticks.R discrete_quant/discrete/data_ticks 20 2026-12-16
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.real_intraday discrete_quant/discrete/data_ticks
discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.experiments.intraday_run discrete_quant/discrete/data_ticks
```

The universe is point-in-time: every member of the index at each year start in
the window and at the end date. The four exact-against-float studies use a
balanced panel, the instruments that pass validation and share the full
calendar. The walk-forward experiments use `point_in_time_panel`: every
validated instrument for the dates it has, with index membership as known at
each date.

Returns are rebuilt exactly from splits and cash dividends. Where an action has
no exact description (a spin-off, a rights issue) the return uses Bloomberg's
printed adjustment factor from `factors.csv` and is flagged in
`Series.vendor`. Several dividends on one ex-date are summed or compounded
according to which form reconciles with the adjusted series; the choice is in
`Series.compounded`. Instruments whose returns still do not reconcile are
counted and left out.
The two numbers after the directory in `real_parity` are how many randomly
sampled pairs to use for the full sample and for the 60-day windows; omit them
for every pair.

The fetch writes CSVs to its output directory, which is git-ignored: market data
stays out of the repository. numpy and pandas are needed only for the
research baselines; the core and its tests use the standard library alone.

## Not yet built

Order-book and queue states; rule history before the sample (the registry
holds the current US equity ladder only); historical sector classifications;
delisting returns; costs beyond a flat per-leg assumption.
