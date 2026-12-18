# Execution backends: measurements

The foundation defines what the answer is. `discrete/backends.py` lists the
ways this repository has of computing it, and `discrete/bench_backends.py`
measures them:

```
python -m discrete_quant.discrete.bench_backends [--quick] [--repeats N] [--json FILE] [--markdown FILE]
```

Every backend states what kind of answer it returns, and the results below are
grouped by that kind. The groups are not ranked against each other: they are
different products.

| Kind | Meaning | Backends |
|---|---|---|
| Exact | The answer itself, in integers and rationals | `reference`, `block`, `native` (accumulation); `reference`, `dixon`, `multimodular` (solves) |
| Certified | A float64 answer with a proven bound on its distance from the exact one | `float64-certified` (ridge with a positive penalty) |
| Approximate | A float64 answer with no guarantee; its error is measured here against the exact answer | `float64` |

## What each accumulation backend accepts

Every backend takes a non-empty block of rows of one length and refuses an empty
or ragged block before doing anything else. The exact backends truncate and
coerce nothing on the way to a kernel.

| Backend | Values accepted | Refused |
|---|---|---|
| `reference`, `block` | Ints and exact rationals (`Fraction`, decimal strings) | Floats, bools |
| `native` | Ints of any size (Python or numpy integers) | Floats, bools, `Fraction` values even when integral |
| The bounded kernel alone (`accumulate_native_strict`) | Ints within int64 | The same, and a wider int raises `OverflowError` before the cast |
| `float64` | Whatever numpy converts to float64: ints and floats, and also bools, numeric strings and `Fraction` values, each rounded | Nothing by type. It is approximate by declaration and makes no claim about its inputs |

The native backends are integer-only on purpose. A block with rational values
goes to `reference` or `block`; there is no silent move from one input domain
to another.

## What is checked before a number is reported

- The data comes from a fixed seed, so inputs, results and bit widths reproduce
  exactly. Times do not.
- Every exact backend must return the same object as the reference. A
  difference stops the run.
- Every exact solve is checked by `certify.verify` against the actual system,
  and the time of that check is reported.
- A certified result must have a bound that covers its true error, and must
  pass `Model.verify()`.
- An approximate result is compared with the exact one and the error reported.
- Merging is checked in both orders and against one pass over all the rows.
- The bounded native kernel is run alone to see whether the input fits it. It
  raises `OverflowError` when it does not, and the `native` backend then falls
  back to an arbitrary-precision path. The note column says which happened.

## Findings

These are from the run recorded below: one machine, one interpreter, five timed
runs per entry. Ratios between entries of that run are indicative. They are not
general claims about the methods.

**Float64 is the fastest way to accumulate and to solve, by a wide margin.**

- Accumulating 100,000 rows of 10 columns: 53 ms in float64, 303 ms in the
  native exact kernel, 392 ms in the block Python path, 1,133 ms one row at a
  time.
- A 40-coefficient solve: 2.3 ms in float64, 51 ms exactly.
- On well-conditioned problems the float answer is also accurate: relative
  error near 1e-16 at every size tried, and float accumulation of 16-bit
  inputs was exact.

**Exactness cost more here than it bought on well-conditioned data.** Nothing
in these measurements says an exact solve improves a fit whose inputs are
themselves rounded.

**Where the float answer was wrong.**

- With regressors collinear by a factor of 1e6, the float solve was off by
  about 1% of the solution's length (relative error 6e-3 without a penalty,
  1e-2 with one).
- At a factor of 1e9, numpy reported the matrix singular. The exact system has
  a unique solution, and all three exact solvers found it in 1 to 13 ms.
- Float accumulation of 32-bit and wider inputs had relative error near 1e-14.

**The certificate is honest, and often not useful.**

- On well-conditioned problems the proven bound was 1e-7 to 1e-6 where the
  true error was 1e-16 to 1e-15: valid, and nine orders of magnitude loose.
- On the collinear problems the bound was vacuous: 1.6 against a true error of
  8e-6, and 2e6 against 0.3. The bound divides the residual by the penalty, so
  a small penalty on a badly conditioned problem gives a large bound.
- When the float solver gave no answer there was no candidate to certify.
- With rational statistics the bound was tight: it equalled the true error to
  two digits at 32-bit and 64-bit denominators.
- Certifying cost 3 to 4 times the float solve on integer statistics, and at 40
  coefficients was still 6 times faster than solving exactly. With 64-bit
  denominators it cost about 50 times the float solve (4.2 ms against 0.08 ms).

**The modular solvers lost to plain fraction-free elimination at every size
tried.**

- Dixon lifting took 2 to 2.5 times as long as the reference from 5 to 40
  coefficients. The multimodular solver took 30 times as long at 40.
- With rational statistics they were far worse: at 64-bit denominators the
  reference took 11 ms, Dixon 3.1 s and multimodular 12 s. Scaling the system to
  integers makes its entries thousands of bits long, and both methods then
  need thousands of primes or lifting steps.
- These are pure-Python implementations on small dense systems. Their
  asymptotic advantage did not appear at these sizes.

**Checking a solution certificate was not much cheaper than solving.** At 40
coefficients the check took 35 ms and the solve 51 ms. The check multiplies the
matrix by the solution exactly and runs one elimination modulo a prime.

**The native kernel helps only in a narrow range.**

- It was faster than the block Python path at 10 columns from 10,000 rows up
  (303 ms against 392 ms at 100,000 rows) and with 32-bit inputs, and slower at
  2 and 5 columns with 16-bit inputs, where converting Python integers to an array costs more
  than the arithmetic saves.
- Its sums are 128-bit. With 62-bit inputs, 10,000 rows overflow them; the
  kernel detected that and the backend fell back, ending at 34 ms against 17 ms
  for the block path.
- Given data already in an int64 array the conversion cost would not be paid.
  That case is not measured here.

**Row-at-a-time accumulation uses almost no memory** (a few KiB against 15 MiB
for the block paths at 100,000 by 10), and is the slowest exact path.

**Merging is cheap.** A thousand 5-column blocks merged in 7 ms, with the same
result in either order.

**Evidence held on a problem saves a decision, and the saving grows with the
size.** A ridge error bound needs the matrix to be positive semidefinite. A
problem compiled here from observations already has that established; the same
numbers supplied as bare matrices are decided first, and nothing is fitted or
bounded until they pass.

- At 5 coefficients the bound took 0.14 ms with evidence and 0.20 ms without.
  At 40 it took 5.7 ms against 21 ms.
- `Model.check`, which verifies the result again and relies on no evidence, was
  the most expensive of the three at every size (28 ms at 40 coefficients).
- The two routes returned the same bound in every case, and the check accepted
  it. Evidence cannot be supplied by a caller, so the fast route is taken only
  for statistics accumulated or verified in this process.

This table was measured separately from the others, after the change that
made evidence unforgeable (same machine, same seed, 5 runs).

## Not measured

- Data arriving as arrays rather than Python lists.
- Systems larger than 40 unknowns, or sparse ones.
- FLINT or another mature exact linear-algebra library. The repository uses
  GMP in its native kernels and has no binding to an exact solver library.
- More than one machine.

## Full results

Python 3.12.7 (CPython), numpy 2.5.5, Windows AMD64, 16 CPUs; native: 128-bit kernels, GMP, multi-modular; 16 threads; seed 20261218; 5 timed runs per entry..

### Exact results

| Task | Case | Backend | Median ms (range) | Check ms | Peak KiB | Result bits | Note |
|---|---|---|---|---|---|---|---|
| accumulate | n=1000, k=2, 16-bit | reference | 1.18 (1.15 to 1.23) |  | 1 | 39 |  |
| accumulate | n=1000, k=2, 16-bit | block | 0.26 (0.25 to 0.36) |  | 87 | 39 |  |
| accumulate | n=1000, k=2, 16-bit | native | 0.60 (0.53 to 0.84) |  | 86 | 39 | fits |
| accumulate | n=1000, k=5, 16-bit | reference | 3.67 (3.64 to 3.79) |  | 2 | 39 |  |
| accumulate | n=1000, k=5, 16-bit | block | 0.68 (0.67 to 0.75) |  | 111 | 39 |  |
| accumulate | n=1000, k=5, 16-bit | native | 1.28 (1.19 to 1.46) |  | 110 | 39 | fits |
| accumulate | n=1000, k=10, 16-bit | reference | 11.31 (10.72 to 11.45) |  | 6 | 39 |  |
| accumulate | n=1000, k=10, 16-bit | block | 2.00 (1.99 to 2.10) |  | 151 | 39 |  |
| accumulate | n=1000, k=10, 16-bit | native | 2.22 (1.93 to 2.82) |  | 171 | 39 | fits |
| accumulate | n=10000, k=2, 16-bit | reference | 11.43 (11.30 to 11.64) |  | 1 | 42 |  |
| accumulate | n=10000, k=2, 16-bit | block | 2.46 (2.41 to 2.58) |  | 865 | 42 |  |
| accumulate | n=10000, k=2, 16-bit | native | 3.34 (3.20 to 3.58) |  | 860 | 42 | fits |
| accumulate | n=10000, k=5, 16-bit | reference | 36.62 (35.96 to 36.93) |  | 2 | 42 |  |
| accumulate | n=10000, k=5, 16-bit | block | 7.61 (7.39 to 10.65) |  | 1100 | 42 |  |
| accumulate | n=10000, k=5, 16-bit | native | 8.27 (8.10 to 8.69) |  | 1094 | 42 | fits |
| accumulate | n=10000, k=10, 16-bit | reference | 117.51 (110.58 to 118.73) |  | 6 | 42 |  |
| accumulate | n=10000, k=10, 16-bit | block | 20.84 (20.67 to 21.24) |  | 1491 | 42 |  |
| accumulate | n=10000, k=10, 16-bit | native | 17.45 (16.16 to 18.11) |  | 1619 | 42 | fits |
| accumulate | n=100000, k=2, 16-bit | reference | 116.69 (115.87 to 117.81) |  | 1 | 46 |  |
| accumulate | n=100000, k=2, 16-bit | block | 32.61 (31.58 to 42.38) |  | 8595 | 46 |  |
| accumulate | n=100000, k=2, 16-bit | native | 38.44 (37.05 to 39.43) |  | 8594 | 46 | fits |
| accumulate | n=100000, k=5, 16-bit | reference | 369.05 (359.82 to 390.72) |  | 2 | 46 |  |
| accumulate | n=100000, k=5, 16-bit | block | 105.91 (99.60 to 107.72) |  | 10939 | 46 |  |
| accumulate | n=100000, k=5, 16-bit | native | 131.68 (116.03 to 169.41) |  | 10938 | 46 | fits |
| accumulate | n=100000, k=10, 16-bit | reference | 1132.82 (1112.46 to 1223.39) |  | 6 | 46 |  |
| accumulate | n=100000, k=10, 16-bit | block | 391.54 (375.45 to 425.95) |  | 14846 | 46 |  |
| accumulate | n=100000, k=10, 16-bit | native | 303.36 (287.08 to 322.99) |  | 15641 | 46 | fits |
| accumulate | n=10000, k=5, 32-bit | reference | 46.23 (44.78 to 48.66) |  | 2 | 74 |  |
| accumulate | n=10000, k=5, 32-bit | block | 13.80 (13.20 to 14.40) |  | 1100 | 74 |  |
| accumulate | n=10000, k=5, 32-bit | native | 8.71 (8.54 to 9.29) |  | 1094 | 74 | fits |
| accumulate | n=10000, k=5, 62-bit | reference | 50.16 (48.13 to 51.79) |  | 3 | 134 |  |
| accumulate | n=10000, k=5, 62-bit | block | 16.70 (15.73 to 17.18) |  | 1100 | 134 |  |
| accumulate | n=10000, k=5, 62-bit | native | 34.35 (32.55 to 37.70) |  | 7541 | 134 | overflow detected; fell back |
| accumulate | n=10000, k=5, 256-bit | reference | 68.64 (67.83 to 72.76) |  | 4 | 522 |  |
| accumulate | n=10000, k=5, 256-bit | block | 32.63 (32.37 to 46.55) |  | 1100 | 522 |  |
| accumulate | n=10000, k=5, 256-bit | native | 46.67 (39.03 to 60.37) |  | 9884 | 522 | overflow detected; fell back |
| accumulate | n=4, k=2, 63-bit | reference | 0.01 (0.01 to 0.02) |  | 1 | 126 |  |
| accumulate | n=4, k=2, 63-bit | block | 0.01 (0.01 to 0.02) |  | 1 | 126 |  |
| accumulate | n=4, k=2, 63-bit | native | 0.22 (0.21 to 0.40) |  | 1 | 126 | fits |
| merge | 100 blocks, k=5, 16-bit | block | 0.70 (0.69 to 1.01) |  | 5 | 41 |  |
| merge | 100 blocks, k=20, 16-bit | block | 6.72 (6.07 to 8.54) |  | 45 | 41 |  |
| merge | 1000 blocks, k=5, 16-bit | block | 6.98 (6.87 to 7.26) |  | 12 | 45 |  |
| merge | 100 blocks, k=5, 256-bit | block | 0.75 (0.75 to 0.79) |  | 8 | 521 |  |
| solve | p=5, independent, lam=1/10 | reference | 0.28 (0.28 to 0.36) | 0.24 | 8 | 147 |  |
| solve | p=5, independent, lam=1/10 | dixon | 0.68 (0.67 to 0.80) | 0.26 | 6 | 147 |  |
| solve | p=5, independent, lam=1/10 | multimodular | 1.93 (1.92 to 1.95) | 0.24 | 7 | 147 |  |
| solve | p=5, independent, lam=0 | reference | 0.28 (0.28 to 0.30) | 0.24 | 8 | 131 |  |
| solve | p=5, independent, lam=0 | dixon | 0.69 (0.68 to 0.71) | 0.29 | 6 | 131 |  |
| solve | p=5, independent, lam=0 | multimodular | 1.62 (1.62 to 1.67) | 0.24 | 6 | 131 |  |
| solve | p=10, independent, lam=1/10 | reference | 1.07 (1.05 to 1.34) | 0.96 | 23 | 293 |  |
| solve | p=10, independent, lam=1/10 | dixon | 2.62 (2.57 to 2.90) | 0.93 | 15 | 293 |  |
| solve | p=10, independent, lam=1/10 | multimodular | 11.18 (11.06 to 11.72) | 0.96 | 19 | 293 |  |
| solve | p=10, independent, lam=0 | reference | 1.02 (1.01 to 1.03) | 0.89 | 23 | 259 |  |
| solve | p=10, independent, lam=0 | dixon | 2.43 (2.42 to 3.08) | 0.88 | 15 | 259 |  |
| solve | p=10, independent, lam=0 | multimodular | 9.51 (9.46 to 9.82) | 1.02 | 17 | 259 |  |
| solve | p=20, independent, lam=1/10 | reference | 6.13 (5.92 to 6.36) | 5.09 | 80 | 585 |  |
| solve | p=20, independent, lam=1/10 | dixon | 14.85 (14.80 to 15.06) | 5.01 | 56 | 585 |  |
| solve | p=20, independent, lam=1/10 | multimodular | 109.90 (109.22 to 114.16) | 5.12 | 61 | 585 |  |
| solve | p=20, independent, lam=0 | reference | 5.75 (5.61 to 5.99) | 5.01 | 79 | 518 |  |
| solve | p=20, independent, lam=0 | dixon | 13.73 (13.59 to 13.81) | 5.00 | 56 | 518 |  |
| solve | p=20, independent, lam=0 | multimodular | 100.67 (98.92 to 101.63) | 5.02 | 61 | 518 |  |
| solve | p=40, independent, lam=1/10 | reference | 50.58 (50.13 to 52.39) | 35.34 | 300 | 1167 |  |
| solve | p=40, independent, lam=1/10 | dixon | 101.42 (99.66 to 102.01) | 35.65 | 222 | 1167 |  |
| solve | p=40, independent, lam=1/10 | multimodular | 1583.82 (1562.38 to 1613.02) | 34.76 | 242 | 1167 |  |
| solve | p=40, independent, lam=0 | reference | 47.12 (46.14 to 47.63) | 31.81 | 299 | 1033 |  |
| solve | p=40, independent, lam=0 | dixon | 91.19 (90.57 to 92.07) | 32.09 | 222 | 1033 |  |
| solve | p=40, independent, lam=0 | multimodular | 1407.13 (1385.69 to 1419.09) | 32.40 | 241 | 1033 |  |
| solve | p=10, collinear x1e+03, lam=1/10 | reference | 1.05 (1.03 to 1.19) | 0.96 | 24 | 302 |  |
| solve | p=10, collinear x1e+03, lam=1/10 | dixon | 2.78 (2.74 to 3.03) | 0.95 | 16 | 302 |  |
| solve | p=10, collinear x1e+03, lam=1/10 | multimodular | 10.64 (10.42 to 10.81) | 0.95 | 17 | 302 |  |
| solve | p=10, collinear x1e+06, lam=1/10 | reference | 1.08 (1.06 to 1.64) | 1.00 | 25 | 312 |  |
| solve | p=10, collinear x1e+06, lam=1/10 | dixon | 4.03 (3.80 to 4.12) | 1.00 | 16 | 312 |  |
| solve | p=10, collinear x1e+06, lam=1/10 | multimodular | 12.49 (12.10 to 14.13) | 1.00 | 20 | 312 |  |
| solve | p=10, collinear x1e+09, lam=1/10 | reference | 1.10 (1.08 to 1.21) | 1.01 | 25 | 327 |  |
| solve | p=10, collinear x1e+09, lam=1/10 | dixon | 3.45 (3.23 to 3.69) | 1.01 | 17 | 327 |  |
| solve | p=10, collinear x1e+09, lam=1/10 | multimodular | 12.74 (12.59 to 14.48) | 1.17 | 18 | 327 |  |
| solve | p=10, collinear x1e+03, lam=0 | reference | 1.03 (1.02 to 1.29) | 0.94 | 24 | 267 |  |
| solve | p=10, collinear x1e+03, lam=0 | dixon | 2.46 (2.46 to 2.74) | 0.95 | 16 | 267 |  |
| solve | p=10, collinear x1e+03, lam=0 | multimodular | 9.90 (9.58 to 10.35) | 0.94 | 17 | 267 |  |
| solve | p=10, collinear x1e+06, lam=0 | reference | 1.03 (1.02 to 1.04) | 0.96 | 24 | 278 |  |
| solve | p=10, collinear x1e+06, lam=0 | dixon | 2.68 (2.66 to 2.94) | 0.96 | 16 | 278 |  |
| solve | p=10, collinear x1e+06, lam=0 | multimodular | 10.70 (10.67 to 10.81) | 0.98 | 19 | 278 |  |
| solve | p=4, independent, 8-bit denominators, lam=1/10 | reference | 0.37 (0.37 to 0.39) | 0.38 | 8 | 767 |  |
| solve | p=4, independent, 8-bit denominators, lam=1/10 | dixon | 5.01 (4.85 to 5.18) | 0.41 | 8 | 767 |  |
| solve | p=4, independent, 8-bit denominators, lam=1/10 | multimodular | 18.59 (18.38 to 19.05) | 0.37 | 8 | 767 |  |
| solve | p=4, independent, 32-bit denominators, lam=1/10 | reference | 3.43 (3.24 to 4.41) | 2.62 | 43 | 5063 |  |
| solve | p=4, independent, 32-bit denominators, lam=1/10 | dixon | 419.71 (415.65 to 421.84) | 2.60 | 47 | 5063 |  |
| solve | p=4, independent, 32-bit denominators, lam=1/10 | multimodular | 1541.58 (1533.87 to 1556.32) | 2.50 | 48 | 5063 |  |
| solve | p=4, independent, 64-bit denominators, lam=1/10 | reference | 11.21 (11.17 to 11.51) | 7.98 | 136 | 10756 |  |
| solve | p=4, independent, 64-bit denominators, lam=1/10 | dixon | 3148.33 (3129.39 to 3150.60) | 7.97 | 104 | 10756 |  |
| solve | p=4, independent, 64-bit denominators, lam=1/10 | multimodular | 12385.84 (12344.53 to 12486.89) | 7.93 | 103 | 10756 |  |

### Certified results

| Task | Case | Backend | Median ms (range) | Proven error bound | True error |
|---|---|---|---|---|---|
| solve | p=5, independent, lam=1/10 | float64-certified | 0.21 (0.20 to 0.34) | 1.5e-07 | 1.8e-16 |
| solve | p=10, independent, lam=1/10 | float64-certified | 0.60 (0.58 to 1.01) | 3.4e-07 | 5.3e-16 |
| solve | p=20, independent, lam=1/10 | float64-certified | 2.09 (2.00 to 2.36) | 7.4e-07 | 1.2e-15 |
| solve | p=40, independent, lam=1/10 | float64-certified | 7.84 (7.62 to 8.18) | 1.3e-06 | 3.0e-15 |
| solve | p=10, collinear x1e+03, lam=1/10 | float64-certified | 0.61 (0.59 to 0.66) | 1.6e+00 | 7.8e-06 |
| solve | p=10, collinear x1e+06, lam=1/10 | float64-certified | 0.69 (0.62 to 0.81) | 2.1e+06 | 3.1e-01 |
| solve | p=4, independent, 8-bit denominators, lam=1/10 | float64-certified | 0.25 (0.25 to 0.32) | 3.0e-13 | 1.8e-16 |
| solve | p=4, independent, 32-bit denominators, lam=1/10 | float64-certified | 1.43 (1.38 to 1.49) | 1.2e-27 | 1.2e-27 |
| solve | p=4, independent, 64-bit denominators, lam=1/10 | float64-certified | 4.24 (4.12 to 4.37) | 3.8e-47 | 3.8e-47 |

### Approximate results

| Task | Case | Backend | Median ms (range) | Measured error | Relative error |
|---|---|---|---|---|---|
| accumulate | n=1000, k=2, 16-bit | float64 | 0.20 (0.20 to 0.29) |  | 0.0e+00 |
| accumulate | n=1000, k=5, 16-bit | float64 | 0.35 (0.30 to 0.40) |  | 0.0e+00 |
| accumulate | n=1000, k=10, 16-bit | float64 | 0.47 (0.47 to 0.52) |  | 0.0e+00 |
| accumulate | n=10000, k=2, 16-bit | float64 | 1.94 (1.92 to 2.01) |  | 0.0e+00 |
| accumulate | n=10000, k=5, 16-bit | float64 | 2.97 (2.96 to 3.08) |  | 0.0e+00 |
| accumulate | n=10000, k=10, 16-bit | float64 | 4.87 (4.85 to 4.94) |  | 0.0e+00 |
| accumulate | n=100000, k=2, 16-bit | float64 | 21.17 (20.97 to 21.49) |  | 0.0e+00 |
| accumulate | n=100000, k=5, 16-bit | float64 | 34.41 (32.84 to 37.97) |  | 0.0e+00 |
| accumulate | n=100000, k=10, 16-bit | float64 | 52.65 (50.79 to 57.01) |  | 0.0e+00 |
| accumulate | n=10000, k=5, 32-bit | float64 | 3.73 (3.59 to 4.24) |  | 5.7e-15 |
| accumulate | n=10000, k=5, 62-bit | float64 | 4.59 (4.28 to 5.35) |  | 8.0e-15 |
| accumulate | n=10000, k=5, 256-bit | float64 | 5.84 (4.54 to 6.52) |  | 9.4e-15 |
| accumulate | n=4, k=2, 63-bit | float64 | 0.01 (0.01 to 0.03) |  | 3.6e-16 |
| solve | p=5, independent, lam=1/10 | float64 | 0.06 (0.06 to 0.07) | 1.8e-16 | 8.6e-17 |
| solve | p=5, independent, lam=0 | float64 | 0.06 (0.06 to 0.11) | 2.6e-16 | 1.2e-16 |
| solve | p=10, independent, lam=1/10 | float64 | 0.16 (0.16 to 0.17) | 5.3e-16 | 1.7e-16 |
| solve | p=10, independent, lam=0 | float64 | 0.16 (0.16 to 0.22) | 4.6e-16 | 1.5e-16 |
| solve | p=20, independent, lam=1/10 | float64 | 0.57 (0.56 to 0.77) | 1.2e-15 | 2.8e-16 |
| solve | p=20, independent, lam=0 | float64 | 0.56 (0.56 to 0.63) | 9.9e-16 | 2.2e-16 |
| solve | p=40, independent, lam=1/10 | float64 | 2.27 (2.13 to 5.64) | 3.0e-15 | 4.8e-16 |
| solve | p=40, independent, lam=0 | float64 | 2.15 (2.13 to 2.63) | 2.2e-15 | 3.5e-16 |
| solve | p=10, collinear x1e+03, lam=1/10 | float64 | 0.16 (0.16 to 0.17) | 7.8e-06 | 2.0e-08 |
| solve | p=10, collinear x1e+06, lam=1/10 | float64 | 0.26 (0.20 to 0.29) | 3.1e-01 | 1.0e-02 |
| solve | p=10, collinear x1e+09, lam=1/10 | float64 | no answer: float64 elimination found the matrix singular |  |  |
| solve | p=10, collinear x1e+03, lam=0 | float64 | 0.16 (0.16 to 0.22) | 4.3e-07 | 1.1e-09 |
| solve | p=10, collinear x1e+06, lam=0 | float64 | 0.17 (0.16 to 0.23) | 2.2e+03 | 5.9e-03 |
| solve | p=4, independent, 8-bit denominators, lam=1/10 | float64 | 0.05 (0.05 to 0.07) | 1.8e-16 | 1.0e-16 |
| solve | p=4, independent, 32-bit denominators, lam=1/10 | float64 | 0.06 (0.06 to 0.08) | 1.2e-27 | 1.2e-16 |
| solve | p=4, independent, 64-bit denominators, lam=1/10 | float64 | 0.08 (0.07 to 0.10) | 3.8e-47 | 4.9e-17 |

### Ridge error bound: what evidence saves

| Case | Path | Median ms (range) |
|---|---|---|
| p=5, independent, lam=1/10 | evidence held | 0.14 (0.13 to 0.18) |
| p=5, independent, lam=1/10 | validity decided first | 0.20 (0.20 to 0.22) |
| p=5, independent, lam=1/10 | independent check of the result | 0.24 (0.23 to 0.30) |
| p=10, independent, lam=1/10 | evidence held | 0.42 (0.42 to 0.43) |
| p=10, independent, lam=1/10 | validity decided first | 0.62 (0.62 to 0.63) |
| p=10, independent, lam=1/10 | independent check of the result | 0.80 (0.80 to 0.82) |
| p=20, independent, lam=1/10 | evidence held | 1.48 (1.47 to 1.53) |
| p=20, independent, lam=1/10 | validity decided first | 2.56 (2.56 to 2.60) |
| p=20, independent, lam=1/10 | independent check of the result | 3.70 (3.69 to 3.76) |
| p=40, independent, lam=1/10 | evidence held | 5.67 (5.60 to 5.75) |
| p=40, independent, lam=1/10 | validity decided first | 20.73 (16.95 to 23.86) |
| p=40, independent, lam=1/10 | independent check of the result | 27.60 (27.39 to 27.91) |
