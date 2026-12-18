# discrete_quant

[![CI](https://github.com/tdoris/discrete_quant/actions/workflows/ci.yml/badge.svg)](https://github.com/tdoris/discrete_quant/actions/workflows/ci.yml)

Exact, discrete counterparts of methods that are usually computed with real
numbers, and their application to market data.

Everything in the core is an integer or a ratio of integers. A function returns
the exact answer, or it says in its return type that there is no answer or that
it could not establish one. It never returns the nearest float.

The project is an exploration of what these discrete forms look like and what
they cost. It is not a replacement for numpy. On well-conditioned real data
float64 gives the same numbers to about 13 digits, far faster; see
[what it costs](#what-it-costs).

## Motivating examples

Each example runs as shown. The float results are from Python 3.12 and numpy 2.

### A threshold that floating point gets wrong

These two series have a correlation of exactly 4/5.

```python
import numpy as np
from discrete_quant.discrete import Moments, Rational, compare_correlation

xs, ys = (-2, -1, 0, 1, 2), (-1, -2, 0, 2, 1)

np.corrcoef(xs, ys)[0, 1]                    # 0.7999999999999999
np.corrcoef(xs, ys)[0, 1] >= 0.8             # False

m = Moments.from_pairs(xs, ys)
m.correlation()                              # sqrt(16/25), kept exact
compare_correlation(m, Rational(4, 5))       # Ordering.EQUAL
```

The exact test needs no square root. With integer sums `A`, `B`, `C` the
correlation is `C / sqrt(A B)`, and `rho > 4/5` is the integer comparison
`25 C² > 16 A B` with `C > 0`.

### A singular system that floating point solves anyway

The matrix below has rank 2. The first right-hand side has infinitely many
solutions and the second has none. numpy returns one confident vector for
each.

```python
import numpy as np
from discrete_quant import dcm

A = [["0.1", "0.2", "0.3"], ["0.4", "0.5", "0.6"], ["0.7", "0.8", "0.9"]]
Af = np.array(A, dtype=float)

np.linalg.solve(Af, [0.6, 1.5, 2.4])         # [0.75, 1.5, 0.75]
np.linalg.solve(Af, [0.6, 1.5, 2.5])         # [-4.5e+14, 9.0e+14, -4.5e+14]

dcm.solve(A, ["0.6", "1.5", "2.4"])
# AffineFamily(particular=(0, 3, 0), basis=((1, -2, 1),), rank=2, prime=2147483659)

dcm.solve(A, ["0.6", "1.5", "2.5"])
# Inconsistent(witness=(1, -2, 1))
```

Each outcome is a different type, and each carries its proof. The witness
`y = (1, -2, 1)` satisfies `yᵗA = 0` and `yᵗh ≠ 0`, which anyone can check with
two multiplications. `dcm.verify` does that check with code that shares
nothing with the solver.

### An ill-conditioned system

The Hilbert matrix is the standard hard case. The right-hand side here is
chosen so that the solution is all ones.

```python
from fractions import Fraction as F
from discrete_quant import dcm
from discrete_quant.dcm.learn.linear import float_solve

for n in (8, 12, 14):
    H = [[F(1, i + j + 1) for j in range(n)] for i in range(n)]
    h = [sum(row) for row in H]
    exact = dcm.solve(H, h).solution                     # all ones, at every n
    worst = max(abs(v - 1) for v in float_solve(H, h))   # float64 elimination
```

| n | Largest error of the float64 solution | Exact solution |
|---|---|---|
| 8 | 3.3e-07 | all ones |
| 12 | 6.0e-03 | all ones |
| 14 | 6.7 | all ones |

`numpy.linalg.solve` has an error of 6.0 at n = 14.

### Equality of irrational numbers

```python
import math
from discrete_quant import dcm
from discrete_quant.dcm import Budget
from discrete_quant.dcm.scalar import computable
from discrete_quant.dcm.scalar.algebraic import sqrt

math.sqrt(2) * math.sqrt(2) == 2                                  # False
math.sqrt(2) + math.sqrt(3) == math.sqrt(5 + 2 * math.sqrt(6))    # False

dcm.compare(sqrt(2) * sqrt(2), 2).ordering                        # Ordering.EQUAL
dcm.compare(sqrt(2) + sqrt(3), (5 + 2 * sqrt(6)).sqrt()).ordering # Ordering.EQUAL

r = computable.sqrt(2)                 # a real known only by its enclosures
dcm.compare(r * r, 2, Budget(precision=64)).ordering              # Ordering.UNDETERMINED
```

Algebraic numbers are compared exactly. A general computable real cannot be
tested for equality by any program, so the answer after 64 bits is
`UNDETERMINED`, not a guess.

### Statistics that merge exactly

The one-pass variance formula, `(Σx² − (Σx)²/n) / (n − 1)`, is the form that can
be accumulated in blocks and merged. In float64 it cancels catastrophically:

```python
from discrete_quant.discrete import Moments

xs = [10**9 + 1, 10**9 + 2, 10**9 + 3]          # variance is 1
f = [float(x) for x in xs]
(sum(v * v for v in f) - sum(f) ** 2 / 3) / 2   # 0.0

Moments.from_pairs(xs, xs).variance_x()         # 1
```

Stable float algorithms exist (numpy's two-pass variance returns 1.0 here), but
they need the data again. Integer sums do not: any partition of the data, merged
in any order, gives the identical result, and a known block can be removed.

```python
from discrete_quant import dcm
from discrete_quant.dcm.stats.sufficient import Gram

rows = [[10**16, 1], [1, 2], [-10**16, 3], [4, 4]]
a, b = Gram.of(rows[:1]), Gram.of(rows[1:])

dcm.aggregate(a, b) == dcm.aggregate(b, a) == Gram.of(rows)   # True
Gram.of(rows) - a == b                                        # True
Gram.of(rows).mean(0)                                         # Fraction(5, 4)

Gram.of([[0, 1], [1, 3], [2, 5], [3, 7]]).regression(1, [0])  # y = 1 + 2x, rss = 0
```

`Gram` holds the counts, sums and cross-products. Means, covariances and
least-squares fits are read from it without the original rows.

### A float answer with a proven error bound

Exact and floating-point computation can work together. A float solver proposes
the ridge coefficients; the exact residual then bounds how far they are from the
true solution.

```python
from fractions import Fraction as F
from discrete_quant.dcm.learn import linear

xs = [[1, 2], [2, 1], [3, 5], [4, 3], [5, 8]]
ys = [3, 4, 9, 8, 14]
g, h, _ = linear.normal_equations(xs, ys)
lam = F(1, 10)

system, rhs = linear.ridge_system(g, h, lam)
candidate = linear.float_solve(system, rhs)     # [0.18602..., 1.30704..., 0.91818...]
cert = linear.certify_ridge(g, h, lam, candidate)
float(cert.error_bound_squared)                 # 1.05e-25

linear.ridge(g, h, lam).solution                # (119880/644431, 842300/644431, 591710/644431)
```

The bound is a theorem about this candidate, not an estimate: its squared
distance from the exact solution is at most `rᵗr / λ²`, where `r` is the
residual computed in rationals.

### Prices and returns without rounding

```python
from discrete_quant.discrete import Money, Rational, net_return, quantise_return

cent = Rational(1, 100)
Money.parse("0.10", cent, "USD") + Money.parse("0.20", cent, "USD") == Money.parse("0.30", cent, "USD")
# True; in floats 0.1 + 0.2 == 0.3 is False

r = net_return(Money.parse("100.03", cent, "USD"), Money.parse("100.07", cent, "USD"))
# Rational(4, 10003)
quantise_return(r, 10**6)                       # ScaledInt(400, 1000000)
```

Money is a whole number of a declared quantum in a declared currency. Values in
different currencies, quanta or scales do not combine; a float is refused
everywhere in the core.

## What it costs

From the measurements in the two package documents:

- **Agreement.** On 594 S&P 500 instruments, exact and float64 moments,
  covariances, betas and VaR scenarios agree to about 1e-13 and give the same
  rankings and decisions. The inputs, not the arithmetic, set the accuracy on
  such data.
- **Time.** Exact arithmetic costs one to three orders of magnitude against
  numpy, depending on the method, after the native kernels. An 80×80 exact solve
  takes about 23 times a float elimination in the same interpreter.
- **What is gained** is of a different kind: decisions in place of estimates
  with a tolerance, exact rank and definiteness with certificates, results that
  are identical on every backend and under every partition of the data, and
  undefined values that stay explicit.
- **As forecasting features**, the discrete statistics carry about the same
  information as their real-valued analogues.

## Layout

| Directory | Contents | Documentation |
|---|---|---|
| `discrete_quant/dcm/` | Discrete Computational Mathematics: the application-independent foundation (number systems, operators, certificates, probability, statistics, optimisation, learning). Standard library only. | [`dcm/README.md`](discrete_quant/dcm/README.md) |
| `discrete_quant/discrete/` | The finance package: exact returns, moments, dependence, risk, paths and dynamics on daily and tick data, with experiments. | [`discrete/README.md`](discrete_quant/discrete/README.md), [`discrete/REPORT.md`](discrete_quant/discrete/REPORT.md) |
| `discrete_quant/discrete/reference/` | The two working papers the code implements. | |
| `formal/` | Lean 4 proofs of the facts the Gram machinery rests on: additivity, the squared-error identity, congruence, positive semidefiniteness, the ridge error bound and the solution certificates. A specification of the mathematics, not a verified version of the code. | [`formal/README.md`](formal/README.md) |

`discrete` is built on `dcm`: its `Rational` is a strict subclass of the
foundation's `Fraction`, its errors and orderings are the foundation's, and its
linear algebra, rank statistics and graph operators call the foundation's
routines (`discrete_quant/discrete/tests/test_foundation.py`). `dcm` does not
import `discrete`.

## Getting started

The exact cores need no third-party packages and there is nothing to install:
run from the repository root. Use Python 3.12; the finance package does not run
on earlier versions.

```
python -m unittest discover -s discrete_quant/dcm/tests -t .
python -m unittest discover -s discrete_quant/discrete/tests -t .
```

Tests that need numpy, pandas or the native kernels are skipped when those are
absent.

### Continuous integration

`.github/workflows/ci.yml` runs on every push to `master` and every pull request. Its three jobs
establish different things and are reported separately:

| Job | What runs | What a pass means |
|---|---|---|
| `core` | Both suites with the standard library alone, on Linux and Windows, and the tests of the Lean audit script | The exact cores work with nothing installed; optional backends are skipped |
| `full` | Both suites with numpy and pandas installed and the native kernels built, then the quick benchmark plan | Every backend was exercised. The job lists the backends it had, and fails if a kernel did not build or any test was skipped |
| `lean` | `lake build` of `formal/` with the pinned Lean and Mathlib, then `formal/audit.py` | Every theorem and lemma stated in `formal/` is proved from Lean's three standard axioms, by Lean's own report: no unfinished proof, no added axiom |

The `lean` job checks mathematics. The Python implementation is tested, not
verified; [formal/README.md](formal/README.md) says which theorem each
contract relies on.

To run the same checks locally:

```
python -m unittest discover -s discrete_quant/dcm/tests -t .
python -m unittest discover -s discrete_quant/discrete/tests -t .
python -m unittest formal/test_audit.py
cd formal && lake exe cache get && lake build && python audit.py     # needs Lean (elan)
```

## Research environment

The experiments on market data, and the float baselines in the examples above,
need numpy and pandas. The compiled kernels are optional.

```
uv venv discrete_quant/discrete/.venv --python 3.12
uv pip install --python discrete_quant/discrete/.venv/bin/python -r discrete_quant/discrete/requirements-research.txt
bash discrete_quant/discrete/native/build.sh        # optional compiled kernels; needs g++, and GMP for one of them
```

On Windows the interpreter is `discrete_quant/discrete/.venv/Scripts/python.exe`,
and `build.sh` does not apply as written: it assumes Linux paths and linking.

Market data (`discrete_quant/discrete/data*`) is not tracked.
`discrete_quant/discrete/tools/*.R` fetches it and needs a Bloomberg terminal.
