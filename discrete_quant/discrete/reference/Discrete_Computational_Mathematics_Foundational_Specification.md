RESEARCH PROGRAMME / WORKING PAPER 02

Discrete Computational  
Mathematics

Foundations, architecture and research programme

Companion to Discrete Market Geometry \| Version 0.1 \| 17 December 2026

A general computational framework for exact, symbolic, certified and native discrete mathematics. This specification consolidates the foundational ideas developed through the study of market geometry, probability and statistical learning into a shared architecture that is independent of any particular application.

## Executive proposition

Mathematical computations should preserve the structure and information content of their objects; use exact representations when practical; and introduce approximation through explicit, controlled and verifiable operations. Continuous mathematics remains available as an analytic language, a symbolic representation and a limiting case of discrete systems.

## The programme in three tracks

| **Track**              | **Purpose**                                                                                                                                 |
|------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| Exact equivalence      | Reproduce established estimators and mathematical operations without floating-point rounding.                                               |
| Certified computation  | Represent non-rational quantities and expensive operations with symbolic values, rigorous enclosures or independently checked certificates. |
| Native discrete models | Investigate representations, algorithms and theories whose state spaces or parameters are intrinsically discrete.                           |

## Reading map

| **Pages** | **Subject**                                                     |
|-----------|-----------------------------------------------------------------|
| 2–5       | Principles; architecture; logic, computation and arithmetic     |
| 6–9       | Structures, operators, spectral methods and refinement          |
| 10–12     | Probability, statistics, information, optimisation and learning |
| 13–15     | Interfaces, verification, research roadmap and references       |

Status: foundational design proposal. Established identities are distinguished from architectural choices and untested research hypotheses. No new mathematical theorem or empirical advantage is claimed.

FOUNDATIONAL SPECIFICATION / 01

# Purpose and research principles

## 1.1 Motivation

The original financial observation was that an admissible exchange price is a state in an ordered, rule-defined ladder, while most analytical machinery treats prices and returns as real-valued quantities. That observation prompted a more general question: when do continuous representations add useful mathematical structure, and when do they introduce unnecessary numerical approximation or suppress meaningful discrete structure?

The answer depends on the problem. Rational regression can be solved exactly; a finite probability distribution can be encoded by integer weights; a graph can be intrinsically discrete; a Gaussian integral may need a certified approximation. These examples are manifestations of a common computational problem, not reasons to discard analysis or conventional mathematics.

## 1.2 Design principles

| **Principle**                   | **Consequence**                                                                                                           |
|---------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| Explicit representation         | Define the mathematical object, its encoding, units, invariants and supported operations.                                 |
| Minimal sufficient domain       | Use natural numbers, integers or rationals when closed under the required operations; promote explicitly when necessary.  |
| Preserve structure              | Protect algebraic identities, ordering, conservation laws and topology where relevant.                                    |
| Separate semantics and encoding | Observation counts are not interchangeable with projective probability weights; an integer label need not be a magnitude. |
| Resolution is explicit          | Quantisation, discretisation and refinement carry a defined meaning and error contract.                                   |
| Proof and complexity            | State what is verifiable, decidable and tractable; record resource limits and failure modes.                              |

## 1.3 Scope and non-goals

The initial scope is finite or finitely described mathematical objects and algorithms for them. Arbitrary real-valued functions, uncomputable quantities and unbounded exact inference are outside the executable core. The framework is not a proposal to replace all mathematics, prohibit continuous modelling, build a new general-purpose computer algebra system or assert superiority over mature numerical libraries.

A strict integer-only execution profile is useful for foundational experiments. A separate certified hybrid profile may use fast approximate solvers as candidate generators, provided the correctness of accepted results does not rely on unverified floating-point output.

FOUNDATIONAL SPECIFICATION / 02

# Layered mathematical architecture

The architecture is a dependency hierarchy for a computational library, not an axiomatic ordering of all mathematics. Disciplines at the same layer may depend on one another through explicit interfaces. A dependency should represent an actual requirement, rather than force one domain to own another.

| **Layer**                   | **Responsibility**             | **Representative objects and operations**                                         |
|-----------------------------|--------------------------------|-----------------------------------------------------------------------------------|
| L6 Applications             | Domain semantics               | Market geometry, engineering, simulation, robotics                                |
| L5 Learning & decisions     | Construction and use of models | Regression, classification, causal inference, control, planning                   |
| L4 Mathematical disciplines | Domain-specific mathematics    | Probability, statistics, information, optimisation, geometry, dynamics            |
| L3 Operators                | Generic reusable algorithms    | Linear systems, tensor contraction, convolution, discrete differences, transforms |
| L2 Structures               | Typed mathematical objects     | Sets, multisets, graphs, tensors, polynomials, partitions, complexes              |
| L1 Arithmetic & algebra     | Scalar domains and laws        | Integers, rationals, finite fields, semirings, algebraic and computable numbers   |
| L0 Logic & computation      | Meaning and contracts          | Types, equality, order, functions, recursion, proof, randomness                   |

## Cross-cutting capabilities

Verification, complexity accounting, provenance, representation resolution, uncertainty and approximation contracts are not separate upper layers. Every public operation should expose the applicable guarantees. In practice, some verification services will be implemented as shared infrastructure rather than imported by all modules.

## Dependency rules

Core arithmetic and operators must not depend on applications. Descriptive statistics can be implemented using weighted sums and algebraic operations without a probability model; inferential statistics imports probability assumptions explicitly. Learning algorithms depend on statistics, optimisation and possibly probability or information theory. Geometry and dynamics may use common graph and operator modules. The refinement and computable-analysis service spans L1–L4.

Combinatorics, number theory, numerical analysis and computability are foundational subjects across L0–L3. They should not disappear merely because they are not exposed as end-user modules.

FOUNDATIONAL SPECIFICATION / 03

# L0 — Logic, computation and contracts

## 3.1 Computational objects

An executable object has a finite encoding or a finite description of a procedure. Its semantics specify the mathematical object it denotes. Different encodings may denote the same object. An operation is defined by its domain, preconditions, result type and correctness relation; a finite description alone does not imply that every desired operation is computable.

The core includes natural-number indexing, finite collections, recursive constructions, relations, typed functions, propositional logic, predicates and proof objects. Unbiased random bits form an explicit external input for stochastic algorithms; deterministic execution should accept a recorded bit stream or seed for reproducibility.

## 3.2 Equality and decidability

| **Domain**             | **Equality / comparison contract**                                                                                  |
|------------------------|---------------------------------------------------------------------------------------------------------------------|
| Integers, rationals    | Total and decidable with sufficient resources.                                                                      |
| Finite fields          | Equality is decidable; no compatible ordered-field structure.                                                       |
| Real algebraic numbers | Exact equality and order via algebraic algorithms and root isolation.                                               |
| Computable reals       | General equality and non-strict ordering are not decidable. Strict separation can often be witnessed by refinement. |
| Symbolic expressions   | Syntactic equality is easy; semantic equality depends on the language and may be undecidable.                       |

## 3.3 Result and failure semantics

A core operation must not silently substitute a rounded value, truncate an integer or choose a branch on an unresolved comparison. Results can be exact, symbolic, enclosed, or unresolved. A resource-limit result is distinct from a mathematical nonexistence result. Division by zero, inconsistent dimensions, infeasible constraints and missing evidence are explicit cases.

Representative interface: compare(a, b, budget) returns Less, Equal, Greater, or Undetermined, together with evidence where available. A solver returns Unique, AffineFamily, Inconsistent, or ResourceLimit, rather than assuming nonsingularity.

## 3.4 Specification and implementation

Lean and mathlib are candidate formal specification environments. Use existing mathematical definitions where available; do not require the runtime to be written in Lean. A small checker can verify certificates generated by Python, Rust or C++ code. Formal proofs of an algorithm and verification of individual output certificates are complementary strategies. The proposed programme does not yet contain machine-checked proofs.

FOUNDATIONAL SPECIFICATION / 04

# L1 — Arithmetic and algebra

The scalar hierarchy should be extensible without automatically promoting every computation to the most expressive domain. Each type declares its laws, supported operations, canonicalisation and resource characteristics.

| **Domain**             | **Representation / role**                         | **Limits**                                         |
|------------------------|---------------------------------------------------|----------------------------------------------------|
| Natural / integer      | Exact counts, signed quantities, accumulators     | Division not closed                                |
| Rational               | Reduced pair (a,b), b \> 0; or shared denominator | Bit growth under repeated operations               |
| Fixed point / dyadic   | Integer plus declared scale                       | Quantisation on rescaling                          |
| Finite field / modular | Residue plus modulus                              | No ordinary order; inverses may not exist          |
| Real algebraic         | Polynomial and isolated real root                 | Potentially expensive degree growth                |
| Computable real        | Algorithm supplying certified rational enclosures | Equality may not terminate                         |
| Symbolic expression    | Typed expression DAG with domain restrictions     | Simplification is not a general decision procedure |
| Interval / enclosure   | Rational bounds with validity contract            | Dependency and enclosure widening                  |

## 4.1 Algebraic interfaces

Organise reusable operations around capabilities such as additive monoid, semiring, ring, field, ordered field, Euclidean domain and exact division. Require only the laws actually used. For example, tensor contraction over a semiring uses addition and multiplication but does not need subtraction or division. Least-squares normal equations need an ordered inner-product setting, not just any semiring.

| **Semiring**         | **Combine alternatives** | **Compose along a path** |
|----------------------|--------------------------|--------------------------|
| Counting ℕ           | Addition                 | Multiplication           |
| Boolean              | OR                       | AND                      |
| Min-plus             | Minimum                  | Addition                 |
| Nonnegative rational | Addition                 | Multiplication           |
| Max-product          | Maximum                  | Multiplication           |

## 4.2 Representation policies

Canonical rationals use gcd reduction and a positive denominator; projective vectors use a common positive scaling convention only when magnitude is immaterial. Modular reconstruction requires suitable moduli and validated uniqueness or a final exact certificate. Checked bounded integers may fall back to arbitrary precision; overflow is never accepted silently. External decimal values are parsed exactly from text or a declared scale, not via an intermediate binary float.

FOUNDATIONAL SPECIFICATION / 05

# L2 — Mathematical structures and semantics

The same physical data structure may support several mathematical objects. Preserve semantic types separately from storage layouts, so that operations cannot accidentally erase information or introduce invalid assumptions.

| **Structure**            | **Semantic distinctions and invariants**                                                 |
|--------------------------|------------------------------------------------------------------------------------------|
| Finite set / multiset    | Membership versus multiplicity; explicit universe when required.                         |
| Sequence / event stream  | Order, time basis, identity, missing observations and replay semantics.                  |
| Vector / matrix / tensor | Axis labels, shape, domain, sparse or dense representation; exact scale metadata.        |
| Graph / complex          | Directedness, edge weights, incidence, orientation, allowed loops and topology.          |
| Polynomial / series      | Coefficient ring, indeterminates, degree, truncation and formal versus analytic meaning. |
| Partition / hierarchy    | Disjoint cells, cover, parent maps, domain resolution and provenance.                    |
| Weighted space           | Nonnegative mass, support, normaliser and finite additivity.                             |
| Function / relation      | Domain, codomain, totality, deterministic versus stochastic mapping.                     |

## 5.1 Typed weights: a critical distinction

A probability distribution on a finite support can be encoded by a nonzero vector w of nonnegative integers. Multiplication of all entries by a positive integer leaves the distribution unchanged. An evidence vector e records actual sample counts and must not be normalised in that way. A cost vector, in turn, is neither an evidence object nor a probability.

Distribution(7,3) = Distribution(7000,3000); Evidence(7,3) ≠ Evidence(7000,3000).

The same distinction applies to a price-ladder index and its monetary embedding: equality, order and distance have different semantics. Units and coordinate transforms are part of the data contract.

## 5.2 Representation independence

A tensor should support dense arrays, sparse maps and factored representations with the same abstract contraction semantics. Equality of factored representations may be expensive; storage equality is not mathematical equality. A graph can be stored as adjacency lists or incidence matrices; conversions must state whether they preserve edge identity and multiplicity. Shared scale factors can simplify exact matrix arithmetic, but may be inappropriate for independent rational entries with large unrelated denominators.

FOUNDATIONAL SPECIFICATION / 06

# L3 — Core operators and discrete calculus

| **Operator family** | **Core contract**                                                              |
|---------------------|--------------------------------------------------------------------------------|
| Aggregation         | Sum, product, count, minimum, maximum; identity for empty inputs.              |
| Linear algebra      | Rank, determinant, solve, matrix products; domain and singularity conditions.  |
| Tensor algebra      | Contraction, product, slicing, axis permutation and marginalisation.           |
| Combinatorics       | Counting, enumeration, combinations, generating functions and recurrences.     |
| Discrete calculus   | Difference, summation, incidence, boundary and coboundary.                     |
| Symbolic algebra    | Substitution, formal differentiation, factorisation and polynomial operations. |
| Transforms          | Exact or certified convolution, Walsh–Hadamard and modular transforms.         |
| Search / comparison | Exact predicates, branching, dynamic programming and constraint propagation.   |

## 6.1 One algorithm, multiple algebras

C\[i,j\] = ⊕ₖ A\[i,k\] ⊗ B\[k,j\]

Generalised matrix multiplication computes length-two weighted walks when the matrix is a graph adjacency operator. Over Boolean algebra it computes reachability in two steps; over natural numbers it counts walks; over min-plus it computes minimum two-step cost. General reachability or shortest paths require suitable closure or iteration. With rational stochastic weights the same operation propagates distributions.

## 6.2 Discrete difference operators

Δf(k) = f(k+1) − f(k); Δ²f(k) = Δf(k+1) − Δf(k).

For f(k)=k², the first difference is 2k+1 and the second difference is 2. The falling-factorial basis k(k−1)…(k−r+1) has difference r times the falling factorial of order r−1. Finite summation is the corresponding inverse, up to a boundary constant. The product rule has a shifted factor: Δ(fg)(k)=f(k+1)Δg(k)+g(k)Δf(k). It is not identical to the differential product rule.

On an irregular grid, an ordinary forward difference measures state displacement, whereas the divided difference uses the actual interval width. On a graph, incidence maps define edge differences and discrete divergence; on oriented complexes the boundary maps satisfy ∂∘∂=0. Metric-dependent operators need additional weights and geometry. Discrete exterior calculus provides an established precedent \[3\].

FOUNDATIONAL SPECIFICATION / 07

# L3 — Exact linear algebra and spectral methods

## 7.1 Linear systems

For nonsingular integer A and integer h, the solution x is rational. Represent x as b/D with D\>0 and check Ab=Dh. A complete uniqueness certificate additionally establishes that A is nonsingular. For singular systems return a particular solution and nullspace description or a certificate of inconsistency.

Initial algorithms: fraction-free Bareiss elimination, modular elimination and rational reconstruction, with established libraries as backends. Dixon lifting solves modulo powers of a suitable prime; independent modular solves can be combined through the Chinese remainder theorem. Use exact verification after reconstruction \[4,5\].

## 7.2 Spectral and transform roadmap

| **Method**                      | **Representation and conditions**                                                                                  |
|---------------------------------|--------------------------------------------------------------------------------------------------------------------|
| Walsh–Hadamard                  | Integer sum/difference transform; inverse includes the dimension normaliser.                                       |
| Number-theoretic transform      | Finite-field roots of unity; modulus supports transform length; reconstruction needs bounds or enough moduli.      |
| Characteristic polynomial       | Exact coefficients over integers or rationals; roots represented algebraically.                                    |
| Graph Laplacian                 | Signed incidence and weights; positive-semidefinite energy for symmetric nonnegative weights.                      |
| Fourier / orthogonal transforms | Symbolic roots of unity or certified numerical enclosures; not generally rational.                                 |
| PCA / spectral clustering       | Algebraic eigenstructure or certified subspaces; repeated eigenvalues and spectral gaps require explicit handling. |

## 7.3 Worked graph example

For the path 1–2–3, orient the edges 1→2 and 2→3. The incidence operator B applied to f=(2,5,4) gives edge differences (3,−1). Its unweighted quadratic energy is 3²+(−1)²=10. The Laplacian L=BᵀB satisfies fᵀLf=10 and L1=0 exactly. This links graph calculus, linear algebra, spectral theory and optimisation without a continuous embedding.

## 7.4 Complexity boundaries

Exactness is not free. Determinants, fractions and symbolic eigenvalues may grow in bit complexity. Exact spectral decomposition or polynomial factorisation is not the first implementation priority. Benchmark against stable numerical methods such as QR and SVD; use certificates or exact predicates where full reconstruction is unnecessarily costly.

FOUNDATIONAL SPECIFICATION / 08

# Refinement, approximation and continuous limits

## 8.1 Four distinct relationships

| **Relationship**      | **Example**            | **Required claim**                                               |
|-----------------------|------------------------|------------------------------------------------------------------|
| Exact equivalence     | Rational least squares | Same solution under specified assumptions                        |
| Discretisation        | Grid solution of a PDE | Error bound or convergence to target                             |
| Continuous limit      | Scaled random walk     | Topology and mode of convergence                                 |
| Native discrete model | Graph geometry         | Independent semantics and empirical or theoretical justification |

## 8.2 Refinement systems

Let S₀,S₁,… be finite state spaces at increasing resolution, with coarsening maps π from fine to coarse. For weighted spaces, push forward weights by summing over the fibres of π. Consistent refinements preserve coarse mass; finer information cannot generally be recovered from the coarse representation without additional observations or modelling assumptions.

W₀ = (60,40); W₁ = (35,25,15,25); W₂ = (20,15,10,15,7,8,10,15).

All levels have mass 100. Each adjacent pair in W₂ aggregates to one entry in W₁; each adjacent pair in W₁ aggregates to one entry in W₀. A refinement may return a family of compatible finer objects rather than a unique answer. Coarsen(refine(x))=x holds only for refinements constructed to preserve x.

## 8.3 Three numerical execution regimes

| **Regime**          | **Example**                          | **Guarantee**                           |
|---------------------|--------------------------------------|-----------------------------------------|
| Exact               | 3/7 + 2/9 = 41/63                    | Algebraic equality                      |
| Symbolic            | √(17/23)                             | Exact denotation with a domain contract |
| Certified enclosure | 8597/10000 \< √(17/23) \< 8598/10000 | Provable bounds; refine if needed       |

A computable real can be supplied as a procedure that returns nested or otherwise consistent rational enclosures of arbitrarily small width. Do not assume equality is decidable. For an irrational value the interval can often be refined until a threshold is separated; if it is exactly equal or too close, the operation may remain unresolved within its budget \[1\].

## 8.4 Convergence and resolution

A convergence result must specify a topology or metric, assumptions and rate where available. For example, scaled independent symmetric random walks converge weakly to Brownian motion under functional central-limit scaling. That does not make an arbitrary finite path a Brownian path. Resolution is both an approximation parameter and, in native discrete models, a modelling choice.

FOUNDATIONAL SPECIFICATION / 09

# L4 — Probability and uncertainty

## 9.1 Weighted finite spaces

For a finite outcome set Ω, nonnegative integer weights w with W=Σw\>0 represent a rational distribution P(A)=W(A)/W, where W(A) is the sum of weights over A. Conditional probability restricts the weights to an event of positive mass; independent composition uses tensor products; marginalisation sums over axes. Test independence exactly by comparing W(A∩B)W to W(A)W(B).

A Bayesian update multiplies prior weights by likelihood weights with a common denominator and defers normalisation. Prior (1,9) with likelihood ratio 8:1 becomes (8,9); a second conditionally independent observation with the same likelihood ratio gives (64,9). The exact posterior is 64/73. Preserve evidence separately: repeated observations may be dependent.

## 9.2 Generative and temporal structure

Positive integer beta prior parameters and Bernoulli observations admit a Pólya-urn predictive representation: increment the corresponding success or failure count. This reproduces the beta-Bernoulli predictive process, without storing a continuous latent probability. A finite-state Markov kernel can be represented as integer matrix M with common row sum D; the distribution after t steps is vMᵗ/Dᵗ for a one-hot start v. Different row normalisers require a common denominator or rational operations.

## 9.3 Inference and randomness

Weighted model counting and factor graphs use sums of products; semiring abstraction allows other interpretations of the same circuit \[2\]. Exact random sampling can draw a uniform integer in \[0,W) using unbiased bits and rejection, then locate its cumulative-weight interval. No floating-point uniform variate is required; efficient exact random-bit samplers are established \[7\]. Exact inference can still be exponential in model size; compile or factor where structure permits.

## 9.4 Uncertainty types

| **Type**                | **Representation / handling**                                               |
|-------------------------|-----------------------------------------------------------------------------|
| Arithmetic uncertainty  | Certified enclosures and explicit precision                                 |
| Observation uncertainty | Measurement intervals, censoring and provenance                             |
| Statistical uncertainty | Sampling model, dependence assumptions and confidence or credible sets      |
| Model uncertainty       | Alternative models, parameter sets, sensitivity and imprecise probabilities |

Finite rational spaces are closed under the core probability operations when denominators are nonzero. General measures on infinite spaces are not exhausted by this representation; computable measures and certified integration belong in later analysis modules.

FOUNDATIONAL SPECIFICATION / 10

# L4 — Statistics and information theory

## 10.1 Sufficient statistics and aggregation

For fixed integer-encoded data with n rows, design matrix X and target y, define the augmented matrix Z=\[1,X,y\]. The symmetric Gram matrix T=ZᵀZ stores counts, first moments and cross-products. For disjoint datasets with the same encoding and compatible missing-data policies, T(A∪B)=T(A)+T(B). Deletion is subtraction of a known contribution. Arbitrary transformations, nonlinear diagnostics and heteroskedastic residual analysis may need the original observations.

A=nΣx²−(Σx)²; B=nΣy²−(Σy)²; C=nΣxy−ΣxΣy.

Pearson correlation is C/√(AB) for A,B\>0. To test whether correlation exceeds 4/5, require C\>0 and 25C²\>16AB. Compare ranks and exact tests using combinatorial counts where possible. The exact Gram matrix is positive semidefinite; inconsistent pairwise missing-data treatment can invalidate that guarantee.

## 10.2 Exact versus inferential statistics

Means, variance, covariance, squared error, rank metrics and many finite-sample test statistics are rational. Exact binomial, hypergeometric and permutation probabilities are counts or sums of rational weights. Statistical validity remains conditional on sampling and dependence assumptions. Exact arithmetic does not eliminate estimation error, selection bias or model misspecification.

## 10.3 Information and representation cost

For weights w_i with sum W, Shannon entropy can be represented symbolically as (1/W) log(W^W / ∏ w_i^w_i), omitting zero entries. This does not imply that evaluating the entropy is rational or that constructing the powers is efficient. Collision probability Σw_i²/W² and the effective number of states W²/Σw_i² are rational alternatives with different semantics.

Minimum description length and finite model classes provide a way to assess the cost of numerical resolution. A class with m coefficients taking K values has at most K^m members; a uniform index needs about m log₂K bits. A real coding scheme must also account for scales, model structure, feature definitions and the data or residual code. Choosing resolution by predictive performance and coding cost is a proposed research direction, not an established benefit of integer arithmetic.

FOUNDATIONAL SPECIFICATION / 11

# L4–L5 — Optimisation, learning and dynamics

## 11.1 Optimisation and certificates

Represent feasible sets and objectives with explicit domains. Rational linear and convex quadratic programmes may admit rational optima; integer restrictions turn many problems into combinatorial optimisation. Search, dynamic programming, branch-and-bound and constraint propagation need precise termination and optimality conditions. A solver may return feasible candidates and certified lower and upper objective bounds rather than an exact optimum.

## 11.2 Statistical learning from shared operators

| **Method**                   | **Foundational formulation**                                                                   |
|------------------------------|------------------------------------------------------------------------------------------------|
| OLS / ridge                  | G=XᵀX, h=Xᵀy; ridge with λ=a/b solves (bG+aI)β=bh.                                             |
| Lasso / elastic net          | Rational active-set equations and exact KKT optimality checks, with rational penalties.        |
| Trees / random forests       | Integer class counts, rational impurity, exact split comparisons, deterministic tie rules.     |
| K-means / nearest neighbours | Rational centroids, exact squared distances, explicit ties and empty-cluster policy.           |
| Logistic / nonlinear kernels | Transcendental functions may need certified approximations or a modified rational-odds model.  |
| Quantised learning           | Integer coefficient lattice, exact loss differences, discrete search and explicit code budget. |

For ridge with positive λ and all coordinates penalised, the system is positive definite. A candidate β̃ with exact residual r=(G+λI)β̃−h has squared coefficient error at most rᵀr/λ². For an unpenalised intercept or general penalty, use an appropriate proven positive lower eigenvalue bound instead. This is a useful example of certified hybrid computation.

## 11.3 Dynamics, decision and control

A discrete dynamical system consists of a state space, update rule and time index. Stochastic transitions extend this to probability kernels. Fixed points, periodicity, stability, reachability and conservation laws become explicit computational questions. Decision theory adds utilities and constraints; finite-horizon rational expected-utility problems can be solved through weighted sums and dynamic programming. Causal inference adds intervention semantics beyond statistical association. Continuous-time control, general equilibrium and differential equations are later extensions requiring additional analysis.

## 11.4 Additional disciplines and extension priorities

Geometry and topology warrant their own interfaces: metric and neighbourhood spaces, graph and simplicial complexes, boundary maps, homology and exact geometric predicates \[6\]. Signal processing reuses convolution, transforms and multiresolution operators. Game theory extends constrained decisions to interacting agents. Category theory may clarify composition and abstraction across domains, but is not an initial runtime dependency. Coding theory, formal languages and automata connect arithmetic, information and logic. Prioritise computable analysis, combinatorics and complexity in the kernel; develop these higher-level extensions only when their dependencies are stable.

FOUNDATIONAL SPECIFICATION / 12

# Implementation architecture and verification

## 12.1 Proposed module structure

| **Package**              | **Core responsibilities and dependency boundary**                                |
|--------------------------|----------------------------------------------------------------------------------|
| foundation / scalar      | Types, contracts, arithmetic, exact and certified comparisons.                   |
| structure                | Typed arrays, graphs, polynomials, weighted spaces and partitions.               |
| operator                 | Generic algebra, linear solvers, transforms, convolution and finite differences. |
| refine / certify         | Enclosures, resource budgets, proof objects, independent checkers.               |
| probability / statistics | Distributions, evidence, sufficient statistics, sampling and estimation.         |
| information / optimise   | Scoring, coding, constraints and bounded search.                                 |
| geometry / dynamics      | Incidence, metrics, state evolution and stability.                               |
| learn / applications     | Models and domain adapters; never imported by the core.                          |

## 12.2 Interface contracts (illustrative pseudocode)

solve(A, h, domain, budget) → ExactSolution \| AffineFamily \| Inconsistent \| ResourceLimit  
compare(a, b, budget) → Less \| Equal \| Greater \| Undetermined  
refine(value, tolerance, budget) → CertifiedEnclosure \| ResourceLimit  
aggregate(stats_a, stats_b) → Stats \[compatible, disjoint inputs\]  
verify(problem, candidate, certificate) → Valid \| Invalid

## 12.3 Verification strategy

Use Python arbitrary-precision integers and Fraction as a small reference implementation; evaluate GMP/FLINT for scalable integer and rational operations. Lean/mathlib is a candidate for selected core theorems and certificate checkers. No dependence on a particular accelerator is required in the specification. A faster backend may use checked machine integers, modular arithmetic or certified approximate methods.

Each operation needs preconditions, postconditions, domain laws and property tests. Validate canonicalisation, dimension and unit consistency, overflow, zero denominators, singularity, null support and ties. Include adversarial inputs, order-independent merging and known analytic examples. Compare exact and approximate implementations on the same encoded inputs, separating input quantisation from arithmetic error. Measure bit lengths, runtime, memory and certificate size; exactness alone is not an acceptance criterion.

FOUNDATIONAL SPECIFICATION / 13

# Research programme and initial milestones

The first phase should establish a small coherent kernel and demonstrate it across disciplines. The following sequence is a proposed order of work, not a committed delivery schedule.

| **Workstream**           | **Deliverable**                                                                    | **Acceptance evidence**                           |
|--------------------------|------------------------------------------------------------------------------------|---------------------------------------------------|
| F1 Formal semantics      | Domain hierarchy and result contracts; core arithmetic laws                        | Reviewed types, edge cases and proof sketches     |
| F2 Representations       | Tensor, weighted space, graph and partition interfaces                             | Round-trip, unit, mass and aggregation invariants |
| F3 Operators             | Exact linear algebra, generic semiring products, finite differences and transforms | Reference tests, verified solve certificates      |
| F4 Resolution            | Coarsening, refinement, symbolic values and rational enclosures                    | Mass preservation and rigorous error bounds       |
| F5 Demonstrators         | Exact probability, regression and graph dynamics                                   | Independent cross-checks against baselines        |
| F6 Complexity and review | Performance envelope, literature map and revised scope                             | Benchmarks, limitations and go/no-go decisions    |

## 13.1 Research questions and experiments

Representability: which useful mathematical operations are closed over integers, rationals or symbolic objects? Equivalence: when does the discrete formulation reproduce a conventional model exactly? Complexity: what are the time, memory and bit-growth costs? Convergence: which refinement schemes have useful bounds? Resolution: can a model allocate precision adaptively using information or predictive value?

Use synthetic, non-financial test cases first: exact linear systems with controlled conditioning; finite Bayesian networks; integer polynomial convolutions; graph flows; multiscale partitions; discrete coefficient regression. Compare with appropriate established algorithms. Test for exact equivalence before investigating genuinely different models. Record all failed hypotheses and cases in which floating-point numerical methods remain preferable.

## 13.2 First review decisions

Agree the strict and certified execution profiles; scalar-domain priorities; minimum supported structures; reference implementation and proof scope; benchmarks and resource limits. Defer large-scale spectral decomposition, neural-network training and continuous PDE solvers until the kernel has demonstrated useful coverage. Treat theory and implementation as separate outputs; new theorem claims require proof and independent review.

FOUNDATIONAL SPECIFICATION / 14

# Integration with prior work and references

## 14.1 Relationship to Discrete Market Geometry

Working Paper 01, Discrete Market Geometry (17 December 2026), remains the domain-specific technical reference. This document supplies the underlying mathematical architecture. It does not replace the price-ladder, return, microstructure, portfolio and experiment specifications in that paper. Discrete Probability Algebra and Discrete Statistical Learning become shared discipline modules rather than separate application-driven foundations.

| **Existing finance component**  | **Shared foundation**                                        |
|---------------------------------|--------------------------------------------------------------|
| Price state and tick ladder     | Ordered set, graph, monetary embedding                       |
| Exact returns and covariance    | Rational arithmetic, sufficient statistics, exact predicates |
| Volatility / transition spectra | Discrete calculus, graph dynamics and refinement             |
| Probability-of-outcome models   | Weighted spaces, evidence and inference                      |
| Risk and regression             | Linear algebra, optimisation and certificates                |

## 14.2 Selected references and precedents

\[1\] Brattka, V. and Hertling, P. (eds.), Handbook of Computability and Complexity in Analysis (2021). https://doi.org/10.1007/978-3-030-59234-9

\[2\] Kimmig, A., Van den Broeck, G. and De Raedt, L., Algebraic Model Counting, Journal of Applied Logic 22 (2017), 46–62. https://doi.org/10.1016/j.jal.2016.11.031

\[3\] Desbrun, M., Hirani, A. N., Leok, M. and Marsden, J. E., Discrete Exterior Calculus (2005). https://arxiv.org/abs/math/0508341

\[4\] Bareiss, E. H., Sylvester’s Identity and Multistep Integer-Preserving Gaussian Elimination, Mathematics of Computation 22 (1968), 565–578.

\[5\] FLINT documentation, Multimodular and p-adic linear algebra over the integers. https://flintlib.org/doc/algorithms/linear-algebra/multimodular.html

\[6\] CGAL, Exact predicates and exact constructions kernel. https://doc.cgal.org/latest/Kernel_23/index.html

\[7\] Saad, F. A. et al., The Fast Loaded Dice Roller, AISTATS (2020). https://proceedings.mlr.press/v108/saad20a.html

\[8\] Lean and mathlib documentation. https://lean-lang.org/ \| https://leanprover-community.github.io/

\[9\] Working Paper 01, Discrete Market Geometry: Technical Reference and Research Kickoff, v0.1 (17 December 2026).

Bibliography is a starting map of established work, not an exhaustive novelty review. The architecture, module names and milestones are provisional. No benchmarks or formal proofs were executed for this specification.
