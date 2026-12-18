# dcm — Discrete Computational Mathematics

A reference implementation of the foundation described in Working Paper 02
(`discrete_quant/discrete/reference/Discrete_Computational_Mathematics_Foundational_Specification.md`).
It provides exact counterparts of methods that are usually computed with real
numbers. The package does not depend on any application. It uses only the Python
standard library.

The package is an exploration of what the discrete forms look like and what they
cost. It is not a replacement for floating-point libraries and makes no claim
against them.

## What the package guarantees

- **Values are exact.** Inputs are integers, `fractions.Fraction`, or decimal
  strings. A `float` or a `bool` used as a number raises `StrictTypeError`.
  `core.from_float_exact` converts a float to the rational it stores, when that is
  what the caller wants.
- **Results say what was established.** A linear system returns `Unique`,
  `AffineFamily`, `Inconsistent` or `ResourceLimit`. A comparison returns `LESS`,
  `EQUAL`, `GREATER` or `UNDETERMINED`. No function returns a nearest value in
  place of an answer it could not establish.
- **Irrational values are enclosed.** A computable real gives a rational interval
  of any requested width that contains the true value. Algebraic numbers are
  compared exactly, including for equality.
- **Results carry certificates.** `dcm.certify.verify` checks a result against the
  problem using only multiplication and comparison. It shares no code with the
  solvers.
- **Work is bounded on request.** A `Budget(steps, bits, precision)` limits
  operations, the size of numbers, and the refinement of enclosures. When it runs
  out the result is `ResourceLimit` or `UNDETERMINED`.
- **Randomness is explicit.** Sampling consumes bits from a `BitSource`, which can
  be seeded, recorded and replayed.

## Layout

A module imports only from the layers below it.

| Layer | Package | Contents |
|---|---|---|
| L0 | `dcm.core` | Coercion (`Q`, `parse_decimal`), errors, `Ordering`, `Comparison`, `ResourceLimit`, `Budget`, `BitSource` |
| L1 | `dcm.scalar` | `interval`, `modular` (residues, primes, CRT, rational reconstruction, fixed point, checked machine integers), `qpoly` (rational polynomials, Sturm sequences, root isolation), `algebraic`, `computable` (exp, log, sqrt, sin, cos, pi), `symbolic`, `semiring` |
| L2 | `dcm.structure` | `tensor` (dense and sparse, named axes, contraction over a semiring), `graph` (incidence, Laplacian, gradient, divergence, energy), `polynomial` (polynomials, truncated series), `weighted` (`Distribution`, `Evidence`, `Cost`), `partition` (partitions, refinement hierarchies), `streams` (multisets, event streams) |
| L3 | `dcm.operators` | `linalg` (fraction-free elimination, solve, rank, determinant, inverse, null space, characteristic polynomial, definiteness, Smith invariants, semiring products and closures), `modsolve` (multi-modular and Dixon solvers), `spectral`, `calculus` (differences, summation, falling factorials, Newton interpolation), `transform` (Walsh–Hadamard, number-theoretic transform, exact convolution), `combinatorics`, `aggregate` |
| L3 | `dcm.certify` | `verify` for linear systems, definiteness, and linear programmes |
| L4 | `dcm.probability` | `space` (finite spaces, standard pmfs), `bayes` (`Belief`, `Urn`), `markov` (`Kernel`), `sampling` (exact uniform, Bernoulli, discrete sampling, shuffles), `inference` (factor elimination, most probable assignment, model counting, `BayesNet` with interventions) |
| L4 | `dcm.stats` | `schema` (`Schema`, `Field`: what the columns of a compiled statistic mean), `sufficient` (`Gram`, regression, correlation comparisons), `summary` (the contract a compiled summary meets, its laws, and instances other than the Gram), `rank` (Kendall, Spearman), `exact_tests` (binomial, sign, Fisher, permutation, Clopper–Pearson membership) |
| L4 | `dcm.information` | `entropy` (entropy, divergence, mutual information in exact form, with comparisons), `coding` (Huffman, Kraft sums, description length) |
| L4 | `dcm.optimise` | `lp` (exact simplex with dual, Farkas and ray certificates), `search` (integer programmes, knapsack, branch and bound, constraint problems), `qp` (equality-constrained quadratic programmes) |
| L4 | `dcm.geometry` | `predicates` (orientation, in-circle, intersection, hull, point location), `complex` (simplicial homology with torsion) |
| L4 | `dcm.dynamics` | `system` (orbits, cycles, basins, cellular automata), `decision` (finite-horizon and discounted decision processes) |
| L6 | `dcm.codec` | Canonical bytes for schemas, `Gram`, `QuadraticProblem`, linear systems and certificates; validated loading |
| L5 | `dcm.learn` | `quadratic` (`QuadraticProblem`: every squared-error model family fitted from compiled statistics), `linear` (least squares, ridge, certified acceptance of a float candidate), `lasso`, `tree` (trees and forests), `cluster`, `quantised` (lattice-constrained fits), `logistic` (naive Bayes, certified loss comparison) |

The package has about 12,900 lines of source and 5,600 lines of tests (343 tests; the integer-native `Gram` is also tested from the finance package).

## The five contracts

`dcm` exports the interface of section 3 of the specification.

```python
from fractions import Fraction as F
from discrete_quant import dcm
from discrete_quant.dcm import Ordering, Budget
from discrete_quant.dcm.scalar import computable, symbolic
from discrete_quant.dcm.scalar.algebraic import sqrt

# solve: every outcome is a distinct type
dcm.solve([[2, 1], [1, 3]], [1, 2])        # Unique(solution=(1/5, 3/5), prime=...)
dcm.solve([[1, 2], [2, 4]], [1, 2])        # AffineFamily(particular, basis, rank, prime)
dcm.solve([[1, 2], [2, 4]], [1, 3])        # Inconsistent(witness)

# compare: exact where the number system allows it
dcm.compare(sqrt(2) * sqrt(2), 2).ordering                 # Ordering.EQUAL
r = computable.sqrt(2)
dcm.compare(r * r, 2, Budget(precision=64)).ordering       # Ordering.UNDETERMINED

# refine: an enclosure of the width asked for
iv = dcm.refine(symbolic.sqrt(F(17, 23)), F(1, 10**12))    # iv.lo <= value <= iv.hi

# verify: an independent check of a result
from discrete_quant.dcm.certify import LinearSystem
dcm.verify(LinearSystem(((2, 1), (1, 3)), (1, 2)), dcm.solve([[2, 1], [1, 3]], [1, 2]))   # Valid()

# aggregate: statistics of disjoint data combine exactly
from discrete_quant.dcm.stats.sufficient import Gram
dcm.aggregate(Gram.of([[1, 2], [2, 4]]), Gram.of([[3, 7]])) == Gram.of([[1, 2], [2, 4], [3, 7]])
```

## Schemas

A `Gram` built from a `Schema` knows what its columns are. Statistics combine
only when their schemas are equal; the same shape is not enough.

```python
from discrete_quant.dcm.stats.schema import Field, Schema
from discrete_quant.dcm.stats.sufficient import Gram

bp = Schema((Field("spy", "return", 10**4), Field("tlt", "return", 10**4)), "integer",
            encoding="floor-v1", missing="complete", population="daily close to close")
a = Gram.of([[12, -3], [-7, 5]], bp)
b = Gram.of([[1200, -300]], bp.rescale({"spy": 10**6, "tlt": 10**6})[0])   # hundredths of a bp
a + b                                              # SchemaError: field 'spy' has scale 10000 against 1000000
a.rescale({"spy": 10**6, "tlt": 10**6}) + b        # exact
a.select(["tlt", "spy"])                           # reordered, with its schema
fit = a.regression("tlt", ["spy"])                 # fit.terms == ("(intercept)", "spy")
fit.in_units()                                     # coefficients for unscaled values
bp.to_dict(); bp.digest()                          # plain record, stable identifier
```

- A schema holds, per column, a name, a unit and a scale (a stored value `v`
  denotes `v / scale`), and for the object a scalar domain, an encoding label, a
  missing-data policy, a population label, a lineage (empty for measured
  columns; see "Transformations") and a format version.
- A `Gram` built from a bare column count has no schema. It combines only with
  others that have none; `declare` attaches a schema.
- `select`, `rescale`, `as_rational` and `affine` are the only conversions. In
  the integer domain a rescale must multiply by whole numbers.
- A schema says what the columns mean. It does not say which observations were
  compiled, so it cannot detect two overlapping datasets.
- A `Gram` holds Python ints while every observation is an integer and does no
  rational arithmetic until a non-integer value arrives. There is no overflow:
  Python ints are unbounded, and `Gram.bits()` reports the widest integer held.
  `Gram.of` accumulates an integer block column by column.

## Transformations

If each observation is replaced by an affine image of itself, the new statistics
follow from the old ones: `Z' = Z B` gives `Z'ᵗZ' = Bᵗ (ZᵗZ) B`. `Gram.transform`
applies any such map without reading an observation again.

```python
g = Gram.of(rows, schema)                      # fields a, b, c, y; compiled once
feats = g.transform(
    [{"a": 1, "b": -1}, {"a": 1, "b": 1, "c": 1}, {"y": 1}],   # spread, level, and y kept
    offsets=[0, -3, 0],
    fields=[Field("spread", "u", 100), Field("level", "u", 100), schema.fields[3]])
feats.regression("y", ["spread", "level"])     # equal to the fit on the transformed rows
feats.centre(["spread", "level"])              # means subtracted; same slopes
```

- `select` and `rescale` are special cases. The map may be rectangular or
  rank-deficient; the result is positive semidefinite because it is a congruence.
- The column of ones is always kept and is not a measured column. A response is
  an ordinary column: include it in the map to keep it.
- Only affine maps are available. The statistics of `x²` or `log x` are not
  functions of a `Gram`.

**A transformed column is identified by its map, not its name.** `a - b` and
`a + b` can both be called "spread". With a schema, `transform` writes a
*lineage* into the new schema: `affine-v1:` and the SHA-256 of the source
columns (names, units, scales, encoding, and the source's own lineage) with the
exact coefficients and offsets and the new fields in the order of the map's
rows, in canonical form. Including the new fields binds each name to its row:
within one lineage a field name stands for one row of the map, so `select`
cannot line up unlike columns.

```python
u = g.transform([{"a": 1, "b": -1}], fields=["spread"])
v = g.transform([{"a": 1, "b": 1}],  fields=["spread"])
u + v                                          # SchemaError: derived differently
```

| Operation | Lineage |
|---|---|
| The same map, with the same new fields, on two blocks with equal source schemas | Equal, so the blocks merge |
| A different coefficient, offset, source column, source scale or source encoding | Different, whatever the new fields are called |
| The same rows under different or swapped new names | Different: "spread" would be one row in one block and another in the other |
| `select`, `rescale`, `as_rational` | Unchanged: the columns are the same quantities |
| `centre` | An affine map with offsets `-mean`, so blocks centred on different means differ |
| Composition | A second map starts from the lineage of the first: the same sequence gives the same lineage |

- The lineage is conservative. Two different sequences of maps that compose to
  the same map get different lineages, and so does the identity map.
- `Gram.reinterpret(schema)` is the override: the caller asserts that the
  statistics are of the columns `schema` describes. Nothing checks that.
- The lineage is part of the schema's record, digest and serialised form.
  Schema records of version 1, which had none, load as measured columns.

## Compile once, fit many

The residual sum of squares of any coefficient vector is
`βᵗGβ − 2hᵗβ + q` with `G = XᵗX`, `h = Xᵗy`, `q = yᵗy`. A `QuadraticProblem`
holds those three with the observation count and the names of the coefficients.
Every model family whose data term is the squared error is fitted from it, and
the observations are not needed again.

```python
from discrete_quant.dcm.learn.quadratic import QuadraticProblem

prob = QuadraticProblem.from_gram(gram, "tlt", ["spy", "qqq"])     # or from_observations(xs, ys)

prob.objective([0, 1, "0.5"])                 # exact rss of any candidate
ols    = prob.ols()                           # result: linalg.Unique or AffineFamily
ridge  = prob.ridge("0.1", penalise_intercept=False)
lasso  = prob.lasso(5, penalise_intercept=False)                   # result: LassoSolution
enet   = prob.elastic_net(5, "0.5")
best2  = prob.best_subset(2)                  # result: SubsetFit, with ties
grid   = prob.lattice("0.25", 8)              # result: LatticeFit
cert   = prob.certify_ridge("0.1", float_candidate)                # result: CertifiedCandidate

ols.coefficients        # {"(intercept)": ..., "spy": ..., "qqq": ...}
ols.in_units()          # the same for unscaled values, from the schema
ols.rss, ols.r_squared, ols.unique
lasso.verify()          # True: nothing checked was wrong
lasso.check()           # Verification: what exactly was established
best2.check(exhaustive=True).has("global-optimum")    # enumerate again to prove it
```

- Each method returns a `Model`: the problem, the family, its parameters and
  `result`, which is the solver's own result object, unchanged.
- With an intercept its coefficient comes first. It is penalised like the others
  unless `penalise_intercept=False`, which exempts it from every penalty of the
  family: the ridge penalty, and both the L1 and the L2 penalty of the elastic
  net.
- Observations are read once, so `xs` and `ys` may be generators.

**Only a squared-error problem is fitted.** Not every `(G, h, q, n)` comes from
data. For `G = [[-1]]` the "solution" of `G b = h` is a maximum, not a fit. Every
model method first establishes that the numbers could be the statistics of a
least-squares problem, and raises `DomainError` otherwise:

| | Condition |
|---|---|
| V1 | `[[G, h], [hᵗ, q]]` is positive semidefinite |
| V2 | its rank is at most `n` |
| V3 | with `n = 0` everything is zero |
| V4 | with an intercept, `G[0][0] = n` and `h[0]` is the recorded sum of the response |
| V5 | without an intercept, `y_sum² ≤ n q` when the sum is recorded |

- These conditions are necessary. Over the reals V1 to V4 are also sufficient;
  for rational data they are not (one observation with `x² = 2`), and no such
  claim is made.
- What the model families rely on is V1. It makes the objective convex, so a
  stationary point is a global minimum.
- A problem compiled here from observations or from a `Gram` with evidence is
  not decided again. One built from bare matrices is decided once, before its
  first fit; the `Model` carries the validated problem.

**A check says what it established.** `Model.check()` examines a result again,
independently of the search and without relying on evidence, and returns a
`Verification`: the properties `established`, those the result asserts that
were left `unestablished` (with the reason), the `failures`, and the
`hypotheses` the conclusions rest on. `Model.verify()` is `bool(check())`.

| Family | Established by `check()` | Only with `exhaustive=True` |
|---|---|---|
| `ols`, `ridge` | feasible, objective, stationary, global optimum; unique for a `Unique` certificate | |
| `lasso`, `elastic-net` | feasible, objective, stationary, global optimum (uniqueness is not claimed) | |
| `ridge-candidate` | the error bound; global optimum and unique when the residual is zero | |
| `best-subset` | support of the right size with the intercept, least squares on it, stated rss, listed ties genuine | global optimum, ties complete |
| `lattice` | integer multiples within the bound, stated rss, listed ties genuine, no single-coefficient move better | global optimum, ties complete |

- A malformed result or parameter is a failure, never an exception and never a
  pass: an empty support offered for a best subset of size 1, a fractional
  lattice multiple, an `exact` flag that disagrees with the residual.
- A truthy `Verification` proves only what `established` lists. For a best
  subset that is not optimality unless the enumeration is repeated.
- `linear.ols(xs, ys)` compiles and delegates here. The functions that take
  `G` and `h` directly are unchanged.

## Summaries in general

The Gram is one case of a pattern: replace a dataset `D` by a state `T(D)` from
which a declared family of queries can still be answered, `f(D) = g_f(T(D))`.
`dcm.stats.summary` states that as a contract and tests instances against it.
The ideas are standard (sufficient statistics, monoid homomorphisms, mergeable
summaries); the module is an interface for them, not a new result.

```python
from discrete_quant.dcm.stats import summary as S

h = S.histogram()
state = h.merge([h.compile(block) for block in blocks])   # any partition, any order
h.query(state, "median")
h.query(state, "runs")                                    # UnsupportedQuery: order was not kept
S.check_laws(h, [data])                                   # [] when no law fails on this data
```

A `Summary` declares its observation type, `identity`, `lift`, `combine`,
optional removal (`remove`, or `remove_first` and `remove_last` for an ordered
summary), its queries (each with the same question asked of the raw data, as
the oracle), whether it is exact, whether it is ordered, and its cost.

| Law | Statement | Needed for |
|---|---|---|
| L1 identity | `combine(identity, s) = s = combine(s, identity)` | Empty blocks |
| L2 associativity | `combine(a, combine(b, c)) = combine(combine(a, b), c)` | Any grouping of blocks |
| L3 commutativity | `combine(a, b) = combine(b, a)` | Any arrival order. Not required of an ordered summary |
| L4 homomorphism | `T(A + B) = combine(T(A), T(B))` | Any partition of the data |
| L5 preservation | `answer(T(D)) = direct(D)` for each declared query | The summary being of use |
| L6 removal | `remove(T(A + {x}), x) = T(A)`; for an ordered summary, `remove_first` and `remove_last` at the two ends | Rolling windows; only where removal is declared |

`check_laws` tests these on datasets you give it. It is a finite test: a pass is
evidence on those datasets and not a proof.

- **What it could not test is listed, not passed.** The result is a list of
  violations with an `untested` attribute: queries that need arguments none
  were given for, associativity when no dataset has three observations,
  commutativity when none has two, every law when no dataset was given. The
  list covers the gaps the checker can see. It cannot say that the datasets
  were varied enough.
- **A refusal on one side only is a violation.** `answer` and `direct` are
  evaluated separately. If the state returns a value where the data has no
  answer, or refuses a question the data answers, L5 fails. When both refuse,
  the classes of the two errors are not compared.
- **Ordered removal is checked.** `remove_first` is compared with the state of
  the sequence without its first observation, and `remove_last` likewise.

| Instance | Kind | Queries | Removal |
|---|---|---|---|
| `gram(columns)` | Exact, unordered | First and second moments, and so every affine least-squares fit | Checked for consistency; catches some absent rows, not all |
| `histogram()` | Exact, unordered | Counts, quantiles, median, mode, extremes, distribution function, every moment | Exact, and refused when the value is absent |
| `power_sums(d)` | Exact, unordered | Raw and central moments up to order `d` | Cannot detect an absent value |
| `extremes()` | Exact, unordered | Count, minimum, maximum, range | None is possible |
| `transitions()` | Exact, **ordered** | Counts of consecutive pairs, runs, changes, first and last | None |
| `runs()` | Exact, **ordered** | The run-length encoding: every query about order, such as the longest run or the i-th observation | At either end, exact, and refused when the value is not the one there |
| `float_moments()` | **Approximate** | Mean and variance in float64 | None |

- **Ordered summaries.** `transitions` treats the data as a sequence:
  `combine(a, b)` means "a, then b", it does not commute, and the state carries
  the first and last observation so the junction between blocks is counted.
  It cannot remove: the state does not hold what the next boundary would be.
  `runs` keeps the whole sequence as runs, so it can remove at either end, and
  is compact only when values repeat.
- **Approximate summaries.** `float_moments` is the contrast case. Float
  addition is not associative, so its state depends on order and partition, and
  `check_laws` reports the violations.
- **Mergeable is not invertible.** `extremes` merges and cannot remove: `{1, 2, 3}`
  and `{1, 3, 3}` have one state and different states once `1` is taken out.
  `power_sums` will remove a value that was never added and return the state of
  no dataset. Removing `2` from the Gram of `{1, 5, 6}` returns exactly the
  Gram of `{3, 7}`, so no check can object.

**Dataset equivalence.** A summary makes two datasets equivalent when their
states are equal, and every declared query is constant on a class. A query that
differs on two equivalent datasets is therefore not a function of the state,
and cannot be added. The tests carry such witnesses:

| Summary | Equivalent datasets | Query that tells them apart |
|---|---|---|
| Gram, one column | `{1, 5, 6}` and `{2, 3, 7}` (same count, sum and sum of squares) | Median (5 and 3), third moment, minimum, maximum |
| Histogram | `0, 1, 0, 1` and `0, 0, 1, 1` | Number of runs (4 and 2) |
| Transitions | `a b a c a` and `a c a b a` | Occurrences of `b a c` (1 and 0) |

`separates` checks a witness and `refines` tests on given datasets whether one
summary remembers at least as much as another. No claim is made that any state
here is the smallest that preserves its queries.

## Serialisation

`dcm.codec` writes a compiled object as canonical bytes and reads it back,
validated, without the observations it came from.

```python
from discrete_quant.dcm import codec

data = codec.dumps(gram)                 # bytes; equal objects give equal bytes
codec.digest(gram)                       # SHA-256 of those bytes
back = codec.loads(data)                 # checked on the way in; evidence VERIFIED
back + other                             # merges like any Gram, if the schemas are equal

claim = codec.Claim(LinearSystem(a, h), dcm.solve(a, h))
codec.loads(codec.dumps(claim))          # the certificate is verified against its problem
```

- **Kinds:** `Schema`, `Gram`, `QuadraticProblem`, `LinearSystem`,
  `SymmetricMatrix`, the certificates `Unique`, `AffineFamily`, `Inconsistent`,
  `IntegerSolution` and `PsdResult`, and `Claim` (a problem with its certificate).
- **Numbers are strings.** An integer is its decimal digits and a rational is
  `n/d` in lowest terms, so no JSON reader can round a large value. JSON numbers
  appear only for structure, such as the format version.
- **One encoding per object.** Keys are sorted, there is no whitespace, a
  symmetric matrix is written as its upper triangle, and an int and an equal
  `Fraction` give the same bytes. `loads` accepts only that form: it re-encodes
  what it read and compares.
- **Nothing is believed beyond the numbers.** Evidence is not written. A `Gram`
  or `QuadraticProblem` is checked on load and a `Claim` is run through
  `certify.verify`; `verify=False` skips that and returns the object with no
  evidence. A certificate loaded on its own is data until it is verified against
  a problem.
- **Versions.** The envelope carries a format version, now 2. A reader refuses
  versions it does not know, and reads older ones through the functions
  registered in `codec.MIGRATIONS`. `dumps` writes the current version only.
  Version 2 added the lineage of a schema; version 1 bytes still load.
- The finance accumulators are written through `to_gram()` and read back with
  `from_gram()`.
- Only the kinds listed are serialised. The other summaries of
  `dcm.stats.summary` have no encoding yet.

## Number systems

| Type | Equality | Order | Notes |
|---|---|---|---|
| `int`, `Fraction` | exact | exact | The strict profile. |
| `modular.Mod`, `modular.Fixed` | exact | `Fixed` only | `Fixed` states its scale and rounding rule; `checked` arithmetic raises `Overflow` and never wraps. |
| `algebraic.Algebraic` | exact | exact | A square-free polynomial and an isolating interval. Closed under `+ − × ÷` and roots. |
| `computable.Real` | undecidable | by refinement | `enclose(k)` returns an interval of width at most 2⁻ᵏ. `==` raises; use `compare`. |
| `symbolic.Expr` | structural | via `evaluate` | Evaluates to the most specific of the types above. |

Two algebraic numbers are equal exactly when the greatest common divisor of their
polynomials has a root in the overlap of their intervals. The test needs no
resultant.

Symbolic rewrites keep domain restrictions. `sqrt(x) − sqrt(x)` is stored as
`0·sqrt(x)` and raises `DomainError` at `x = −1`. `sqrt(2) − sqrt(2)` is defined,
so it reduces to `0`. Where a factor is a computable real, definedness is checked
to 64 bits and the product stays lazy; a violation smaller than that surfaces
only when the result is refined.

## Discrete counterparts

| Real-valued method | Discrete form in the package |
|---|---|
| Linear solve | Fraction-free elimination; solution as an integer vector over one denominator (`solve_integer`); a prime that witnesses the rank |
| Determinant, rank, inverse | Bareiss elimination; rank modulo a prime as a certified lower bound |
| Positive definiteness | `psd_check`: a congruence `T M Tᵗ = D` with rational `T`, or an integer vector `v` with `vᵗMv < 0`. `psd_decide`: the decision alone, by fraction-free symmetric elimination, about 25 times cheaper |
| Eigenvalues | The characteristic polynomial; eigenvalues as algebraic numbers; the spectral gap compared exactly |
| Derivative, integral | Difference and summation operators; falling-factorial basis; discrete product rule |
| Fourier transform, convolution | Walsh–Hadamard and number-theoretic transforms; convolution exact by CRT |
| Probability | Integer weights over a finite space; conditioning as restriction |
| Bayes' rule | Multiplication of integer weights; normalisation deferred |
| Markov chain | Integer kernel with a common row total; `t` steps give weights over `dᵗ` |
| Sampling | Exact uniform by rejection; discrete sampling by fast loaded dice; entropy consumption counted |
| Entropy, divergence | A rational `r` and integer `w` with `H = log₂(r) / w`; comparisons by integer powers |
| Correlation threshold | `25 C² > 16 A B` with integer scatter sums, for `ρ > 4/5` |
| Hypothesis tests | Exact tail sums; exhaustive or exactly sampled permutation tests |
| Linear programme | Simplex over rationals with Bland's rule; optimal dual, Farkas vector, or unbounded ray |
| Ridge regression | Exact solve; a float candidate is accepted with the bound `‖β̂ − β‖² ≤ rᵗr / μ²`, after `G + λP − μI` has been verified symmetric positive semidefinite (`μ = λ` by default when every coordinate is penalised) |
| Lasso | Active-set search; the result is accepted only when the optimality conditions hold exactly |
| Logistic loss | Loss as an enclosure; two models compared, or `UNDETERMINED` |
| Decision tree, k-means, nearest neighbours | Integer impurity and squared distances; ties broken by a stated rule |
| Geometry | Orientation and in-circle predicates as integer determinants |
| Topology | Boundary matrices; Betti numbers and torsion from Smith invariants |
| Multiscale limit | A hierarchy of partitions with exact coarsening; refinement by apportionment |

## Certificates

| Claim | Certificate | Check |
|---|---|---|
| `A x = h` has the unique solution `x` | `x`, and a prime `p` with `rank(A mod p)` equal to the column count | One product; one elimination modulo `p` |
| The solutions are `x₀ + span(B)` | `x₀`, `B`, and a prime that witnesses both `rank(A)` and the independence of `B` | Products; two eliminations modulo `p` |
| `A x = h` has no solution | `y` with `yᵗA = 0` and `yᵗh ≠ 0` | Two products |
| `M` is positive semidefinite | `T`, `D` with `T M Tᵗ = D`, `D` diagonal and non-negative, `T` unit triangular after a permutation | Matrix products |
| `M` is not positive semidefinite | `v` with `vᵗ M v < 0` | One quadratic form |
| `A x = h` has the unique solution `b / D` | Integer `b`, positive integer `D`, and a prime witnessing full column rank | `A b = D h` in integers; one elimination modulo `p` |
| An LP optimum | Primal `x`, dual `y`, equal objective values | Feasibility of both |
| An LP is infeasible or unbounded | Farkas vector, or a feasible point and an improving ray | Products and signs |

A rank computed modulo a prime never exceeds the rational rank. The certificate
therefore proves a lower bound, and the solution proves the matching upper bound.

### Evidence carried by objects

A certificate answers one question about one result. Some facts are needed
again and again about an object, above all that a moment matrix is positive
semidefinite. `Gram` and `QuadraticProblem` carry a `certify.PsdEvidence` saying
on what grounds that holds:

| Evidence | Meaning | How an object gets it |
|---|---|---|
| `NONE` | Nothing is established | Statistics supplied as numbers (`Gram.untrusted`, an unpickled object, a `QuadraticProblem` built from matrices), an observation removed with a negative weight, anything combined with such an object |
| `CONSTRUCTED` | Built here as a sum of outer products, and changed only by operations that preserve that | `Gram.of`, `Gram.add`, `QuadraticProblem.from_observations`; kept by `+`, `transform`, `select`, `rescale`, `centre` |
| `VERIFIED` | Decided exactly for the present numbers | `check()`, `establish_psd()`, and `a - b`, which checks before it returns |

- An object made from two has the weaker of their evidence.
- `CONSTRUCTED` is provenance, not proof. It holds if the constructing code is
  correct. `VERIFIED` is a computation on the numbers.
- **Evidence cannot be supplied, and cannot go stale.**
  - On a `Gram`, `n`, `sums`, `cross`, `schema` and `evidence` are read-only,
    and `sums` and `cross` are tuples. The numbers change only through `add`,
    the arithmetic and the conversions, each of which sets the evidence that is
    true of its result. Numbers from anywhere else enter through
    `Gram.untrusted` with `NONE`.
  - On a `QuadraticProblem`, `evidence` is not a constructor argument.
    `dataclasses.replace`, a pickle and a copy all give a problem with `NONE`.
    The values are immutable.
  - Neither class can be subclassed, so `evidence` cannot be redefined.
  - Python cannot stop code that writes to private attributes. That is outside
    the contract, and the independent checks below still catch it.
- Evidence saves repeated work where it is sound to. For a `QuadraticProblem` it
  covers the conditions V1 to V5 of "Compile once, fit many", so a problem that
  has it is fitted without a further decision, and `certify_ridge` gives the
  default bound without deciding definiteness again. A problem built from bare
  matrices has none, so the decision is made first. `discrete/BACKENDS.md`
  measures the difference.
- Independent checks ignore evidence. `Gram.check()` always computes, and
  `Model.check()` decides everything from the numbers.
- A check that stops at a `Budget` returns `ResourceLimit`. That establishes
  nothing, and the object keeps the evidence it had.
- Evidence does not cross a boundary the process does not control: pickles load
  at `NONE`. It is not part of equality.

## Measured cost

`python -m discrete_quant.dcm.bench` prints these tables. The float column is Gaussian
elimination in plain Python, so both columns run in the same interpreter.

| Task | `solve` | Dixon | Multi-modular | Float | Check | Solution bits | Float error |
|---|---|---|---|---|---|---|---|
| solve 10×10, entries < 100 | 0.5 ms | 0.7 ms | 1.5 ms | 0.0 ms | 0.4 ms | 69 | 1.3e-15 |
| solve 20×20 | 2.3 ms | 3.1 ms | 15 ms | 0.1 ms | 1.8 ms | 149 | 1.2e-15 |
| solve 40×40 | 14 ms | 19 ms | 207 ms | 0.7 ms | 10 ms | 314 | 1.8e-14 |
| solve 80×80 | 111 ms | 143 ms | 3,309 ms | 4.8 ms | 70 ms | 666 | 2.0e-14 |
| Hilbert 6×6 | 0.2 ms | | | 0.0 ms | | 13 | 1.9e-10 relative |
| Hilbert 10×10 | 0.4 ms | | | 0.0 ms | | 23 | 1.9e-04 relative |
| Hilbert 14×14 | 0.8 ms | | | 0.1 ms | | 33 | 11 relative |

`solve` eliminates a square system fraction-free on integers and falls back to
rational elimination only when the matrix is singular. Rational elimination on
the same 80×80 system takes about 2,800 ms.

| Task | Time | Size |
|---|---|---|
| Definiteness certificate, 20×20 | 11 ms (check 15 ms) | 45,941 bits |
| Definiteness certificate, 40×40 | 118 ms (check 157 ms) | 409,661 bits |
| Convolution, length 256, 100-bit entries | direct 5 ms, transform 24 ms | 204 bits per entry |
| Convolution, length 2048, 100-bit entries | direct 370 ms, transform 235 ms | 205 bits per entry |
| Lasso, 6 / 12 / 24 coefficients | 2 / 13 / 228 ms | 540 / 2,337 / 11,316 bits |

- Solution size grows roughly linearly with dimension for bounded integer entries:
  about 8 bits per row.
- At 80×80 the fraction-free `solve` costs about 23 times the float elimination and
  Dixon lifting about 30 times. Rational elimination costs about 600 times.
- Checking a linear certificate costs 2–20% of producing it. Checking a
  definiteness certificate costs more than producing it, because the check
  multiplies full rational matrices.
- On well-conditioned integer systems the float solution agrees with the exact one
  to about 10⁻¹⁴. On the Hilbert matrices the two diverge as the dimension grows;
  the exact solution stays small (33 bits at 14×14).

## Testing and review

```
python3 -m unittest discover -s discrete_quant/dcm/tests -t .
```

| Test file | Subject |
|---|---|
| `test_scalar.py` | Number systems, enclosures, semiring laws |
| `test_structure.py` | Tensors, graphs, polynomials, weights, partitions |
| `test_operators.py` | Linear algebra against brute force, certificates, transforms, combinatorial identities |
| `test_optimise.py` | LP against vertex enumeration, integer programmes against exhaustive search, QP |
| `test_probability.py` | Spaces, Bayes, kernels, exact sampling distributions, inference against enumeration |
| `test_stats_information.py` | Sufficient statistics, rank statistics, exact tests, entropy forms, codes |
| `test_geometry_dynamics.py` | Predicates, homology of standard complexes, orbits, decision processes |
| `test_learn.py` | Regression, ridge bound, lasso against enumeration, trees, clustering, lattices |
| `test_schema.py` | Schemas: refused combinations, exact `select` and `rescale`, schema carried through fits, pickles and dict records |
| `test_transform.py` | Affine maps of a `Gram` against recompiled rows: rectangular, rank-deficient, composed, centred; fitting in a new feature space |
| `test_quadratic.py` | Compiled problems against raw-data objectives and the solvers: OLS, ridge, lasso, elastic net, best subset, lattice; rank deficiency, intercepts, metadata |
| `test_evidence.py` | Evidence of definiteness: trusted constructors, propagation, invalidation, untrusted inputs, resource limits; the integer-solution certificate |
| `test_summary.py` | The summary contract: laws on every instance, partition and merge invariance, counterexamples for unsupported queries and for removal, dataset equivalence |
| `test_codec.py` | Canonical bytes: exact round trips, one encoding per object, malformed and non-canonical input, claims verified on load, versions |
| `test_spec_examples.py` | Every worked example in the specification |
| `test_review.py` | A regression test for each defect found in review |
| `test_second_review.py` | The second review, by issue: single-pass inputs, the elastic-net intercept, squared-error validity, forged evidence, forged results and what a check establishes, the lineage of transformed schemas, asymmetric matrices in the codec, one-sided refusals and ordered removal in the law checker |

## Review record

Codex reviewed the package three times with instructions to construct failing inputs.
Every finding was reproduced, fixed, and given a regression test in
`test_review.py`.

| Round | Findings | Kinds |
|---|---|---|
| 1 | 25 | Two false certificates accepted by the checker (an unbounded LP as optimal; contradictory definiteness flags). A ridge bound smaller than the true error when flags came from an iterator. A convex QP reported as unbounded. A search bound lost when a callback exhausted the budget. A wrong quantile of a mapped variable. Integer division in the rational semiring returning a float. A wrong lasso objective with unpenalised coefficients. The rest: missing validation, budget paths, hash-order dependence |
| 2 | 20 | No wrong value in the linear algebra, optimisation, number-system or certificate code. One symbolic domain restriction still lost through a lazy real. Iterator inputs read twice in four functions. Bit and step budgets not enforced in six places. The rest: ragged or mismatched inputs, floats accepted at remaining entry points, raw Python exceptions |

| 3 | 4 | A check of the round 2 fixes only: integer division in a user-defined field, a square-root domain hidden by a coarse enclosure, and two inputs that the new validation refused wrongly (algebraic logarithm bases, `range` as tensor data) |

| 4 | 3 | GitHub issues 1–3, on revision `874ed18`. A ridge error bound issued for an indefinite matrix, because the Gram matrix was assumed positive semidefinite. A difference of two `Gram` objects with a negative variance. A negative column index in `Gram.regression` selecting the intercept as the response |

Round 2 confirmed the round 1 fixes as sound, including the gcd-based equality
test for algebraic numbers and the rank witnesses without a cut-off.

Separately, a fuzz run compared about 146,000 algebraic-number results and 7,600
computable-real enclosures with 80-digit decimal arithmetic. It found no wrong
value. It did find two cost problems, both fixed: comparison of algebraic numbers
built a high-degree difference polynomial, and polynomial remainder sequences
grew without bound.

## Limits

Some of the mathematics behind the `Gram`, the ridge bound and the solution
certificates is proved in Lean; see [`formal/README.md`](../../formal/README.md)
for the theorems, how each maps to a contract here, and what is not proved.

- **Speed.** The implementation is pure Python. It is a reference for semantics
  and certificates, not for throughput.
- **Algebraic numbers of high degree.** Sums and products are built from
  resultants, so the degree multiplies. A sum of four square roots (degree 16)
  takes about 10 ms. Degree above about 60 takes minutes.
- **Eigenvectors** are returned only for rational eigenvalues. Other eigenvalues
  are available as algebraic numbers.
- **Polynomials** are univariate. There are no multivariate polynomials or
  Gröbner bases.
- **Primality** is decided below 3.3 × 10²⁴. Above that `is_prime` raises
  `DomainError`; it does not return a probable answer.
- **Budgets** bound steps and number size at the public solvers listed above. They
  are not threaded through every helper; a function without a `budget` argument
  runs to completion.
- **Lasso.** The active-set search falls back to enumeration when it stalls.
  Enumeration covers at most 12 penalised coefficients; beyond that the result is
  `ResourceLimit`.
- **Lattice fits.** `coordinate_search` returns a local optimum. `exhaustive`
  proves a global one on small problems.
- **Logistic regression** is present as a certified comparison of losses and as
  gradient enclosures. There is no certified optimiser.
- **Quadratic programmes** take equality constraints only.
- **Removal from a `Gram`.** `a - b` is returned only if it passes the necessary
  conditions for being the statistics of a dataset (non-negative count, symmetry,
  positive semidefinite with rank at most the count). Whether the removed
  observations were present is the caller's claim and cannot be checked from the
  statistics.
- **Computable reals** cannot decide equality. A comparison of equal values
  returns `UNDETERMINED` when the budget ends.
- **Formal proof.** No part is machine-checked. The certificates are checked by
  independent code, which is a weaker guarantee.
- **The `discrete` finance package** uses `dcm` for its number type, errors,
  linear solves, definiteness, rank statistics, correlation and mutual-information
  comparisons, and graph and matrix operators. Its integer accumulators, price
  ladders, clocks and path statistics are its own; `dcm` has no counterpart for
  them. `dcm` never imports it.

## Specification workstreams

| Workstream | State |
|---|---|
| F1 Core contracts and number hierarchy | Implemented: `core`, `scalar` |
| F2 Structures and operators | Implemented: `structure`, `operators`. Multivariate polynomials are absent |
| F3 Certified linear algebra | Implemented: Bareiss, multi-modular, Dixon, certificates, independent checker |
| F4 Probability, statistics, information | Implemented, finite spaces only |
| F5 Optimisation and learning | Implemented with the limits listed above |
| F6 Cost measurement | `dcm.bench` reports time, bit growth and certificate size |
| Formal verification | Not started |
| Compiled kernels | Not started |
