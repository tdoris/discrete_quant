# Formal specification

Machine-checked proofs, in Lean 4 with Mathlib, of the mathematical facts the
exact Gram machinery rests on. This is a specification of the mathematics. It
is not a verified version of the Python code: the link between a theorem and
the code that relies on it is the table below, which a person has to read.

Everything is over the rationals, with finite index types.

## Checking it

```
cd formal
lake exe cache get        # downloads prebuilt Mathlib; a few GB, once
lake build                # checks every proof
lake env lean Audit.lean  # prints the axioms each theorem depends on
python audit.py           # the same, with a verdict; exit status 1 on failure
```

`audit.py` (standard library only) runs `Audit.lean` and fails if

- a theorem named there has no result, so its proof was not checked;
- a `theorem` or `lemma` stated under `DiscreteQuant/` is not named there, so
  the audit would not reach it;
- a theorem depends on `sorryAx` (an unfinished proof) or on any axiom other
  than the three standard ones;
- a source file contains the word `sorry`, `sorryAx`, `admit`, `native_decide`
  or `axiom` outside comments and string literals.

The first three are the decisive check: Lean's kernel reports the axioms of
every theorem and lemma in the sources. The scan of the text is a second,
cruder net; it is strict rather than clever and is not a parser of Lean.

The standard axioms in use are reported separately from the verdict, because
they are expected. `test_audit.py` checks that the script rejects each of those
cases; it needs no Lean.

- **Toolchain:** Lean `v4.37.1` and Mathlib `v4.37.1`, pinned in
  `lean-toolchain`, `lakefile.toml` and `lake-manifest.json`.
- **Status:** `lake build` succeeds with no errors. The sources contain no
  `sorry`, no `admit`, no `axiom` declaration and no `native_decide`.
- **Axioms:** `Audit.lean` reports, for each of the 23 theorems listed here
  and the 12 supporting lemmas they use (35 statements, all there are),
  exactly `propext`, `Classical.choice` and `Quot.sound`. These are the three
  axioms of Lean's standard classical logic, which Mathlib uses throughout.
- **Continuous integration.** The `lean` job of `.github/workflows/ci.yml`
  builds the proofs with the pinned toolchain and Mathlib (from Mathlib's build
  cache) and runs `audit.py` on every push to `master` and every pull request. A proof that stops
  checking, an unfinished proof or a new axiom fails the job. The table of
  theorems and axioms is written to the job summary.
- A green `lean` job means the statements here are proved. It does not mean the
  Python code is verified: that link is still the tables below and the tests.

## What is proved

### Gram matrices (`DiscreteQuant/Gram.lean`)

`gram Z = Zᵀ Z`, where each row of `Z` is an observation. `gramOf s` is the same
thing for a multiset of observations, as a sum of outer products.

| Theorem | Statement | Implementation contract |
|---|---|---|
| `gram_fromRows` | The Gram of two stacked tables is the sum of their Grams | `Gram.__add__`, `Gram.of` on blocks |
| `gramOf_add` | The Gram of a multiset union is the sum of the Grams | Merging in any order and partition; law L4 of `dcm.stats.summary` |
| `gram_eq_gramOf` | The table form and the multiset form agree | `Gram.of` against repeated `Gram.add` |
| `sq_error_identity` | `‖y − Xβ‖² = q − 2 β·h + β·Gβ` with `G = XᵀX`, `h = Xᵀy`, `q = y·y` | `QuadraticProblem.objective`, `rss` |
| `sq_error_augmented` | With `Z = [X \| y]` and `u = (β, −1)`: `‖Xβ − y‖² = u·(ZᵀZ)u` | One augmented Gram answers every such objective |
| `gram_mul` | `gram (Z A) = Aᵀ (gram Z) A` | `Gram.transform`, `select`, `rescale`, `centre` |

Affine maps are covered by `gram_mul`: with a column of ones among the
variables, the offsets are the coefficients of that column.

### Positive semidefiniteness (`DiscreteQuant/Psd.lean`)

`IsPSD M` means `M` is symmetric and `x·Mx ≥ 0` for every rational `x`.

| Theorem | Statement | Implementation contract |
|---|---|---|
| `gram_isPSD` | Every Gram matrix is positive semidefinite | Evidence `CONSTRUCTED` on `Gram.of`, `Gram.add` |
| `gramOf_isPSD` | Every sum of outer products is positive semidefinite | The same, for any multiset |
| `IsPSD.add` | Sums preserve it | Evidence kept by `+` |
| `IsPSD.congr` | `Aᵀ M A` is positive semidefinite when `M` is, for any `A` | Evidence kept by `transform`, `select`, `rescale`, `centre` |
| `sub_not_isPSD` | A difference need not be positive semidefinite | Evidence dropped to `NONE` on removal; `a - b` re-checks |

### The ridge bound (`DiscreteQuant/Ridge.lean`)

`BoundedBelow A μ` means `x·Ax ≥ μ ‖x‖²` for every `x`. For symmetric `A` this
says every eigenvalue is at least `μ`. It is stated without eigenvalues so that
the whole argument stays in the rationals.

| Theorem | Statement | Implementation contract |
|---|---|---|
| `boundedBelow_of_isPSD_sub` | If `A − μI` is positive semidefinite then `A` is bounded below by `μ` | The decision `certify_ridge` makes with `psd_decide` |
| `ridge_boundedBelow` | `G + λI` is bounded below by `λ` when `G` is positive semidefinite | Why the default bound is the penalty |
| `residual_bound` | If `A` is bounded below by `μ > 0` and `A βs = h`, then `μ² ‖β − βs‖² ≤ ‖Aβ − h‖²` for every `β` | `CertifiedCandidate.error_bound_squared` |
| `existsUnique_solution` | Under the same hypothesis `A β = h` has exactly one solution | The point the bound refers to exists |
| `ridge_bound_of_data` | For `A = XᵀX + λI` with `λ > 0`, both hold with no further hypothesis | `QuadraticProblem.certify_ridge` on a problem with evidence |
| `bound_fails_without_hypothesis` | With `G = −1/2`, `λ = 1` the bound with `μ = 1` is false | The counterexample of issue 1: the check cannot be skipped for a bare matrix |

The hypotheses of `residual_bound` are explicit: `μ > 0`, `A` bounded below by
`μ`, and `βs` an exact solution. Symmetry of `A` is not used.

### Solution certificates (`DiscreteQuant/Certificate.lean`)

| Theorem | Statement | Implementation contract |
|---|---|---|
| `solution_of_integer_identity` | `A b = d h` with `d ≠ 0` gives the solution `b / d` | Existence half of `IntegerSolution` |
| `solution_unique_of_injective` | A matrix with trivial kernel admits at most one solution | Uniqueness half of `Unique`, `IntegerSolution` |
| `existence_without_uniqueness` | `x + 2y = 1, 2x + 4y = 2` has two solutions | Why checking `A x = h` alone is not enough |
| `uniqueness_without_existence` | A system with trivial kernel and no solution | Why a rank certificate alone is not enough |
| `no_solution_of_witness` | `wᵀA = 0` and `w·h ≠ 0` prove there is no solution | `Inconsistent` |
| `det_ne_zero_of_mod` | A determinant that is nonzero modulo `p` is nonzero | The prime in `Unique` and `IntegerSolution` |
| `integer_certificate` | For a square integer system, `A b = d h`, `d ≠ 0` and `det A ≠ 0 mod p` prove `b / d` is the one solution | `IntegerSolution` as a whole, square case |

Existence and uniqueness are separate theorems with separate evidence, and the
two counterexamples show that neither implies the other.

## What is not proved

- **The code.** Nothing here is about Python. A bug in `Gram.transform` is not
  excluded by `gram_mul`; the property tests are what connect the two.
- **Algorithms.** The correctness of fraction-free elimination, of
  `psd_decide` and `psd_check`, of Dixon lifting and of the multimodular solver
  is not formalised. Only what their outputs certify is.
- **Rectangular rank certificates.** `det_ne_zero_of_mod` and
  `integer_certificate` cover square systems, which is the case of every Gram
  and ridge system. The implementation also certifies full column rank of a
  rectangular system by elimination modulo a prime; that statement is not
  formalised.
- **`AffineFamily`.** The certificate for a system with many solutions is not
  formalised.
- **Mathlib's own definition.** `IsPSD` is defined here. It is not proved
  equivalent to `Matrix.PosSemidef`.
- **Integer and rational representations.** The theorems are about rationals.
  That an integer-native `Gram` equals its rational reading is tested, not
  proved.
- Schemas, serialisation, budgets and everything in the finance package.
