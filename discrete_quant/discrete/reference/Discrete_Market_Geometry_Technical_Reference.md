<!-- Plain-text conversion of the .docx beside it, for grep and terminal reading. The .docx is the original; figures are not included here. -->

RESEARCH PROGRAMME / WORKING PAPER 01

Discrete Market Geometry

An integer-native framework for quantitative finance

Technical reference and project kickoff \| Version 0.1 \| 17 December
2026

This project investigates whether financial markets can be modelled more
effectively as discrete, ordered, event-driven systems, using integer
and rational arithmetic where possible. It separates exact
implementation of established financial statistics from the scientific
question of whether native discrete representations contain useful
information that conventional continuous models obscure.

## Core proposition

The observable market is a collection of exchange-defined price states,
quantities, events and cash-flow obligations. A real-number price
process is one possible representation of these observations. Other
representations preserve exchange topology, ordering, transitions and
path structure directly.

  -----------------------------------------------------------------------
  **Track**     **Objective**               **Success criterion**
  ------------- --------------------------- -----------------------------
  A Exact       Reproduce conventional      Exact reference agreement;
  arithmetic    returns, risk and           deterministic results;
                statistics without binary   bounded resource use.
                floating point in the core. 

  B Native      Construct new features and  Incremental out-of-sample
  discrete      estimators from price       information or risk stability
  models        states, event sequences and against strong baselines.
                count tensors.              
  -----------------------------------------------------------------------

## Initial scope and decision

Begin with listed equities and equity relative-value research. Build the
reference arithmetic and daily-data experiments first; add order-book
and event-time research when historical tick rules and event data are
available. The working name is provisional. No investment or production
deployment is authorised by this document.

## Reading map

  -----------------------------------------------------------------------
  **Foundations**         **Methods**             **Execution**
  ----------------------- ----------------------- -----------------------
  01--03 Motivation,      04--07 Statistics,      10--12 Architecture,
  states, returns         dependence, volatility, experiments, kickoff
                          clocks                  

                          08--09 Discrete models, 13--14 Verification and
                          portfolio risk          references
  -----------------------------------------------------------------------

Status: technical proposal, not a report of empirical results. Examples
are synthetic. Mathematical identities are derived from standard
definitions; research hypotheses remain untested.

TECHNICAL REFERENCE / 01

# Motivation and scope

## The representation question

The project originates in a simple observation: a valid exchange limit
price belongs to a rule-defined ladder. Many venues use increments that
depend on price, instrument, liquidity class or time. Japan Exchange
Group publishes such schedules \[1\]. Adjacent states need not have
equal monetary distances. Treating all prices as points in a uniform
real metric discards this operational structure, although the monetary
mapping is essential for economic comparisons.

The intellectual precedent is W. Daniel Hillis's account of Richard
Feynman's work on the Connection Machine \[2\]. Feynman used
differential equations to approximate message routing, while the
engineering team used discrete arguments. His analysis suggested five
buffers per chip rather than seven; the eventual five-buffer design
worked. The lesson is to choose the representation that exposes the
relevant structure, not to assume one mathematical domain is universally
superior.

## Research questions

• Representation: what is lost when raw price states are converted to
real-valued returns, interpolated paths or sampled bars?

• Numerics: which operations can be computed exactly from finite market
data, and at what time and memory cost?

• Statistics: can order-, count- or event-based dependence and risk
measures be more robust to tick granularity, tails, asynchronous updates
and regime shifts?

• Economics: do new features add predictive value after controlling for
conventional returns, volatility, liquidity and costs?

## Definitions of exactness

  -----------------------------------------------------------------------
  **Category**    **Meaning**
  --------------- -------------------------------------------------------
  Exact           Integer/rational or symbolic result equals the stated
                  mathematical quantity on the input data.

  Quantised       An intentionally coarser integer representation;
                  approximation error is explicitly bounded.

  Certified       A comparison or interval is proven correct even if the
                  exact value is irrational.

  Statistical     An estimate from finite observations. Arithmetic
                  exactness does not imply estimator accuracy.
  -----------------------------------------------------------------------

Integer arithmetic, discrete states, discrete time and finite-state
models are separate design choices. Rational numbers are dense, but a
finite rational data representation can be manipulated with integer
operations. Real-valued latent fair prices and continuous-time limits
may remain valuable benchmark models.

Non-goals: replacing every continuous model, proving alpha before
testing, or treating a market price as devoid of monetary meaning. The
project is independent of claims in recent mathematical research; no
unverified theorem is required.

TECHNICAL REFERENCE / 02

# Price states and market geometry

For each instrument, venue and effective rule interval, let L = {P(k) :
k ∈ I}, where I is an ordered subset of the integers and P is strictly
increasing. P(k) is stored as an integer number of a declared monetary
quantum u (e.g. 0.0001 currency units). A tick identifier k is a
coordinate local to that ladder version, not a globally comparable
identifier.

  -----------------------------------------------------------------------
  **State k**   **Money P(k)**            **Step from preceding state**
  ------------- ------------------------- -------------------------------
  98            \$0.98                    ---

  99            \$0.99                    \$0.01

  100           \$1.00                    \$0.01

  101           \$1.05                    \$0.05

  102           \$1.10                    \$0.05
  -----------------------------------------------------------------------

Illustrative ladder only; the labels and boundary conventions are
invented for this example.

## Three compatible geometries

Tick distance: dₜ(i,j) = \|j − i\|

Monetary distance: dₘ(i,j) = u · \|P(j) − P(i)\|

Gross economic displacement: G(i,j) = P(j) / P(i), for P(i) \> 0

The ladder is a path graph with edges between consecutive valid states.
Edge weights are the monetary increment. The signed tick displacement is
additive; the money displacement is a telescoping sum of edge weights.
The relative transformation is multiplicative. A symmetric economic
metric, if required, can use \|log G\| conceptually or compare max(G,
1/G) exactly without evaluating logs.

## Rules and data constraints

• Construct ladders from authoritative effective-dated schedules,
including inclusivity, offsets, price bands, instrument classification
and venue-specific exceptions. Validate every boundary and round-trip
mapping.

• Use an ordered segment table and prefix counts for encode/decode in
O(log B) for B price bands. Do not materialise a potentially enormous
ladder.

• Distinguish order-valid price, execution price, consolidated bid/ask,
midpoint, auction print, adjusted price and synthetic spread. A midpoint
or price-improved trade may be off the order ladder.

• Treat corporate actions, currency changes, halts and rule changes as
explicit events. Never interpret a change in ladder identifier across
versions as a market return.

## Broader state space

A market state can include bid and ask tick coordinates, queues, spread,
trade sign, quantity, timestamp and session. The state graph then has
multiple transition types. Missing or invalid observations are explicit
tagged states, never silently encoded as zero.

TECHNICAL REFERENCE / 03

# Returns and discrete log coordinates

## Exact gross and net returns

Gₜ = Pₜ / Pₜ₋₁ rₜ = (Pₜ − Pₜ₋₁) / Pₜ₋₁

Store a rational as a signed numerator and positive denominator, with
optional gcd reduction. For positive prices, G(a,b)G(b,c) = G(a,c). This
telescoping identity is exact for unadjusted price-only returns on a
consistent scale. Total returns require a separately specified
distribution, reinvestment and corporate-action convention.

A: 100.03 → 100.07: r = 4/10003; B: 50.02 → 50.04: r = 2/5002

4 × 5002 = 20008 \> 20006 = 2 × 10003; therefore r(A) \> r(B).

Sorting, signs, thresholds and cross-sectional ranks can be computed by
cross-products. No division is needed. Pair relative performance has an
exact gross factor G(A)/G(B), and chains across intervals. A
prime-exponent representation of positive rational factors is additive
under composition, but factorisation cost makes it an exploratory
mathematical representation rather than the default implementation.

## Fixed-point return representation

xₜ = round(S · (Pₜ − Pₜ₋₁)/Pₜ₋₁), \|xₜ/S − rₜ\| ≤ 1/(2S)

Choose an integer scale S, implement nearest-even rounding by quotient
and remainder, and specify ties for negative inputs. For S = 10⁶, one
unit is 0.01 basis points. Record S in the type; never mix scales
silently. Quantisation is intentional and must be compared to the exact
rational baseline.

## Discrete logarithmic coordinates

q = a/b \> 1; L(G) = k where qᵏ ≤ G \< qᵏ⁺¹

For example q = 10001/10000. Binary search and integer power comparisons
determine the bin, including negative k by taking reciprocals. The
approximation Ĝ = qᵏ satisfies 1 ≤ G/Ĝ \< q. Unlike exact logarithms,
floor bins are only approximately additive: L(GH) − L(G) − L(H) is
either 0 or 1. Anchor a log-state series to a reference price and
difference the integer states to obtain telescoping state changes; do
not sum independently rounded returns without tracking drift.

Direct powers of near-unity rationals can become huge. Use cached
thresholds, certified intervals or a coarse-to-fine comparison with
exact fallback. Benchmark against fixed-point returns. Zero and negative
prices require a different signed-money model; they are excluded from
multiplicative primitives.

TECHNICAL REFERENCE / 04

# Exact moments and correlation

For aligned integer observations xᵢ and yᵢ, i = 1,...,n, accumulate sums
sₓ, sᵧ, qₓ = Σxᵢ², qᵧ = Σyᵢ², and qₓᵧ = Σxᵢyᵢ. All operations are
integer addition and multiplication. Define:

A = n qₓ − sₓ²; B = n qᵧ − sᵧ²; C = n qₓᵧ − sₓ sᵧ

Mean = sₓ/n; sample variance = A/\[n(n−1)\]; covariance = C/\[n(n−1)\]

Pearson correlation ρ = C/√(AB); OLS slope of y on x = C/A

Apply scale factors separately: if x encodes return at scale Sₓ,
variance is divided by Sₓ² and covariance by SₓSᵧ. Correlation is
scale-invariant for positive scales. n ≥ 2 is required, and zero
variance makes correlation undefined. Symbolic radicals can be retained
exactly; output decimal values only at an interface with a documented
rounding policy.

## Example and exact threshold predicate

For x = (1,2,3,4,5) and y = (1,3,4,4,5), n = 5, sₓ = 15, sᵧ = 17, qₓ =
55, qᵧ = 67 and qₓᵧ = 60. Thus A = 50, B = 46 and C = 45. (The exact
correlation is 45/√2300.)

For 0 ≤ a/b ≤ 1: ρ \> a/b iff C \> 0 and b²C² \> a²AB.

For threshold 4/5, 25 × 2025 = 50625 \> 16 × 2300 = 36800. Correlation
exceeds 0.8. For negative thresholds handle signs before squaring;
equality and undefined variance need explicit branches. To compare two
nonnegative correlations, cross-multiply their squared expressions.
Reverse the magnitude comparison when both are negative.

## Bounds, merging and numerical baselines

If \|x\|,\|y\| ≤ M, raw second-order terms can reach n²M² and
squared-correlation cross-products can be much wider. Size accumulators
using proven input bounds; use checked 128-bit or arbitrary precision
and widen before multiplication. Maintain the raw sufficient statistics,
not rounded covariance. Rolling windows add a new observation and
subtract the expired one; merge disjoint blocks by addition. These
operations are associative and deterministic if overflow is impossible.

A fair baseline must use stable floating-point variance algorithms (e.g.
Chan--Golub--LeVeque \[3\]), not only the unstable naive one-pass
identity. Exact arithmetic removes roundoff, not sampling uncertainty or
ill-conditioning. For arbitrary rational returns, exact moments are also
rational, but denominator growth can dominate memory and runtime.

TECHNICAL REFERENCE / 05

# Native discrete dependence

## Joint observations as a count tensor

Define a symbol map f from an observation to a finite alphabet. A
minimal alphabet is {down, unchanged, up}; richer alphabets include
rational magnitude bands, volume rank, market direction and lag. On a
declared alignment clock, count Nᵢⱼ = #{t : f(Xₜ)=i, f(Yₜ)=j}. Missing
observations are excluded or explicitly classified according to a
versioned policy.

  -----------------------------------------------------------------------
  **X / Y**         **Down**          **Unchanged**     **Up**
  ----------------- ----------------- ----------------- -----------------
  Down              240               40                40

  Unchanged         40                180               40

  Up                40                40                340
  -----------------------------------------------------------------------

For the synthetic table (1,000 observations), same nonzero directions
occur 580 times and opposite directions 80 times. Conditional
directional agreement is D = (580−80)/(580+80) = 25/33. Report coverage
(660/1000) and the full marginal distributions; high agreement may arise
from a common drift or factor exposure rather than useful dependence.

P(Y = j \| X = i) = Nᵢⱼ / ΣⱼNᵢⱼ

Departure from independence: Rᵢⱼ = N · Nᵢⱼ − Nᵢ· · N·ⱼ

A rational total-variation dependence statistic compares the empirical
joint distribution to the product of marginals: TV = Σᵢⱼ \|Rᵢⱼ\| /
(2N²). It is zero exactly for empirical independence, and bounded by
one. Pearson chi-squared is likewise rational when expected counts are
positive; significance levels require distributional or permutation
procedures. Mutual information usually requires logs; retain exact
counts or use certified approximation rather than claim it is
integer-valued.

## Ordinal dependence

Kendall's tau \[4\] is based on concordant and discordant observation
pairs. With ties, use tau-b = (C−D)/√\[(C+D+Tₓ)(C+D+Tᵧ)\], where Tₓ and
Tᵧ count ties only in one coordinate. Both-tied pairs are excluded. Rank
simple, gross or log returns equivalently for positive gross returns;
exact ordering uses rational cross-products. Efficient sorting/counting
avoids quadratic enumeration.

## Conditional and lagged structures

Use N(i,j,regime,lag,liquidity) as a sparse count tensor; calculate
row-normalised probabilities and shrink toward a pooled rational prior,
e.g. (Nᵢⱼ+α)/(Nᵢ·+Kα). Store counts separately from smoothing. Compare
regimes only with sufficient coverage, use predeclared bins, and avoid
look-ahead in labels. For paired trades, evaluate asymmetry, tail
co-occurrence and stability conditional on sector and market moves.

TECHNICAL REFERENCE / 06

# Path statistics and volatility

Let k₀,...,kₙ be observed price-state coordinates on one ladder version;
Δkₜ = kₜ−kₜ₋₁. Distinguish an observed jump from the unobserved sequence
of intermediate ticks. A path traversing eight ticks in one print is not
equivalent to eight observed one-tick transitions.

V₁ = Σ\|Δkₜ\|; V₂ = Σ(Δkₜ)²; E = \|kₙ−k₀\|/V₁

R = reversals among successive nonzero signs / (number of nonzero
moves−1)

E is undefined when V₁ = 0; R is undefined for fewer than two nonzero
moves. Retain jump magnitude histogram, signed movement, maximum jump,
duration at each state and drawdown as separate statistics.

![](media/image1.png){width="6.5in" height="2.4607141294838146in"}

Figure 1. Three synthetic paths with distinct transition structure.

  ------------------------------------------------------------------------
  **Statistic**                  **A**         **B**         **C**
  ------------------------------ ------------- ------------- -------------
  Net displacement               8             0             8

  Total variation V₁             8             16            8

  Quadratic variation V₂         8             32            64

  Directional efficiency E       1             0             1

  Reversals                      0             7             0

  Maximum jump                   1             2             8
  ------------------------------------------------------------------------

These metrics depend on the observation clock and tick scale. Compute
counterparts in money and quantised relative coordinates. Quadratic
variation in tick space is not conventional annualised volatility. Use
matching sampling grids and conventional realised-variance benchmarks,
including noise-robust alternatives \[5,6\]. Bid--ask bounce, stale
prints and changes in tick size can dominate the observed path.

TECHNICAL REFERENCE / 07

# Event time and multiscale analysis

A clock can advance on trades, quotes, volume buckets, price-state
crossings or directional changes. Event-based FX analysis has documented
empirical scaling relationships across movement thresholds \[7\]. This
is a useful precedent, not proof of analogous effects in equities.

## Deterministic threshold operators

Define a displacement clock with anchor a and threshold h \> 0. At each
observation, emit one event if \|k−a\| ≥ h, record sign, jump size and
elapsed time, then set a=k. This observed-event convention does not
fabricate intermediate crossings. An alternative virtual-crossing clock
may emit floor(\|k−a\|/h) events and carry a residual; treat it as a
different statistic.

For a directional-change clock, track the running extreme in the current
trend direction. Confirm a reversal once displacement from that extreme
is at least h. Set the new direction and initialise its extreme from the
observed crossing. Store confirmation time, extreme time, overshoot and
jump handling. Never timestamp a confirmed reversal retrospectively at
its extreme in a live feature.

## Multiscale event spectrum

h ∈ {1,2,4,8,16,32,64}; V = (N₁,N₂,N₄,N₈,N₁₆,N₃₂,N₆₄)

Illustrative counts (not empirical data): 4096, 1024, 256, 64, 16, 4, 1.
The ratio Nₕ/N₂ₕ is 4 at each adjacent scale in this example. In a
diffusion approximation, crossing counts often scale roughly as h⁻²;
this is a benchmark, not a universal law. Finite observation frequency,
jumps, liquidity and boundary effects change the relationship.

![](media/image2.png){width="6.3in" height="1.7930774278215222in"}

Figure 2. Synthetic event spectrum; log axes used for display only.

## Cross-asset and calendar controls

Compare counts at identical rational return thresholds or discrete-log
increments. Report exposure time, censoring, number of eligible
observations and session boundaries. For pairs, use a common exogenous
grid or a joint clock triggered by either leg; an asset-specific event
index cannot simply be aligned with another asset's index. Record
event-time and wall-clock durations, and evaluate predictability in
economically comparable holding periods.

TECHNICAL REFERENCE / 08

# Discrete dynamics and spectral extensions

## Finite-state dynamics

A discrete model starts from a declared state alphabet, such as price
direction, jump class, spread band, queue imbalance and regime. Count
transitions Mᵢⱼ between successive states; a first-order Markov estimate
is Tᵢⱼ = Mᵢⱼ/ΣⱼMᵢⱼ. The matrix contains rational probabilities, and
finite-horizon transition probabilities follow from matrix powers. Exact
arithmetic is feasible for small state spaces, but denominators grow
quickly.

A practical baseline stores counts, evaluates one-step probabilities
exactly and uses controlled fixed-point arithmetic or certified
intervals for longer horizons. Compare first-order models against
higher-order, semi-Markov and ordinary time-series models. Holding-time
histograms are necessary when event counts do not represent equal
calendar durations. Cont and de Larrard \[8\] demonstrate the usefulness
of queue-based models and continuous diffusion limits in the same
framework.

## Graph operators

A graph on admissible price states supports a discrete gradient. For a
function f on the vertices, the oriented edge difference is f(k+1)−f(k).
A graph Laplacian can be formed from an incidence matrix B: L = BᵀWB for
integer or rational edge weights W. With unit weights, the interior
action is 2f(k)−f(k−1)−f(k+1). Boundary conditions, graph normalisation
and edge weighting are modelling choices.

The graph may represent market rules, empirical transitions or both.
Distinguish the deterministic ladder graph from the learned transition
graph. Matrix products and quadratic forms can be exact. Eigenvalues,
eigenvectors and normalised spectral embeddings are generally algebraic
or require approximations. Integer polynomial filters in L and
random-walk counts are alternative ways to extract multiscale graph
features without eigendecomposition.

## Path words and higher-order counts

For a symbol stream s₁,...,sₙ, count consecutive words of length m or
nonconsecutive ordered motifs. An incremental update for ordered
subsequence counts is C(new prefix + symbol) += C(old prefix),
processing lengths in descending order to prevent double counting. This
retains selected path-order information and is related to combinatorial
sequence features. A tensor of joint symbols can be sparse and
versioned.

Example: two paths with the same up/down counts can have different
counts of alternating motifs UD and DU. Define whether a motif is
consecutive or a subsequence; the counts differ. Control combinatorial
expansion by depth, alphabet size and sparse storage. Compare against
simple momentum, reversal and realised-variation features; more
complicated representations need to demonstrate incremental value.

## Research boundary

The project does not presume that spectral tensor machinery from number
theory transfers directly to finance. Count tensors, graph operators and
rational composition provide independently testable starting points.
More advanced algebraic or spectral structures should be introduced only
if a concrete problem warrants them.

TECHNICAL REFERENCE / 09

# Portfolio risk and exact optimisation

Let X be an n × m integer return matrix with common aligned observations
and common scale S. Let s = Xᵀ1. The sample covariance numerator is an
integer Gram expression:

K = nXᵀX − ssᵀ; Σ = K/\[n(n−1)S²\]

wᵀKw = nΣₜ(zₜ²) − (Σₜzₜ)² ≥ 0, where zₜ = (Xw)ₜ

The last inequality is Cauchy--Schwarz; exact K is positive
semidefinite. Equivalently K = Σᵢ\<ⱼ (xᵢ−xⱼ)(xᵢ−xⱼ)ᵀ for observation
rows xᵢ. Pairwise deletion with different samples can break PSD
regardless of arithmetic. Require common aligned rows, a consistent
missing-data model or a separately specified PSD estimator.

For rational portfolio weights w = v/W with integer v and positive W,
portfolio variance is vᵀKv/\[n(n−1)S²W²\]. Different return scales can
be handled with a diagonal scale matrix or common rescaling. Integer
portfolio variance comparisons and risk-budget predicates avoid square
roots. Rational shrinkage toward a PSD target preserves PSD when the
shrinkage weight is in \[0,1\].

## Other exact or certified portfolio operations

  -----------------------------------------------------------------------
  **Operation**         **Representation / qualification**
  --------------------- -------------------------------------------------
  Historical scenario   Integer money × integer quantity; rational FX,
  P&L                   multipliers and financing where applicable.

  Historical VaR / ES   Sort exact scenario losses; specify
                        order-statistic convention and fractional
                        boundary weight for ES.

  Beta / OLS            Solve rational normal equations when full rank;
                        prefer fraction-free elimination for reference.

  Hedge residual        For rational hedge h=a/b, represent b·x−a·y with
                        its scale; exact comparisons.

  Optimisation          Integer lots and rational constraints; integer
                        quadratic objective after scaling; solver
                        internals separately audited.
  -----------------------------------------------------------------------

The framework can support integer linear or mixed-integer quadratic
optimisation, but exact solution algorithms may be much slower than
floating-point solvers. A practical approach is to generate candidates
with a conventional optimiser and verify feasibility and objective
comparisons with exact arithmetic; this does not certify global
optimality unless the solver also supplies a verifiable bound.

Annualisation, Sharpe ratios and standard deviations may be symbolic
radicals. Use integer square root or rational brackets when a decimal or
bound is needed. Options pricing, implied volatility, matrix
exponentials and transcendental models are outside the initial exact
core; certified approximations are a separate extension.

TECHNICAL REFERENCE / 10

# Architecture and data contracts

Implement a small deterministic core with explicit numeric types, then
expose feature operators to existing research tooling. Begin in Python
with arbitrary-precision int and fractions.Fraction as an oracle.
Profile before moving hot kernels to checked C++/Rust or specialised
multiprecision routines. Production interfaces must not silently coerce
values to binary floats.

  -----------------------------------------------------------------------
  **Layer**         **Contract**
  ----------------- -----------------------------------------------------
  Raw data          Preserve source integer/decimal encodings, venue,
                    instrument, sequence number, timestamps, flags and
                    source provenance.

  Rules registry    Effective-dated ladder segments, money quantum, lot
                    size, rounding conventions, currency and corporate
                    actions.

  Exact numeric     Money, TickState, Rational, ScaledInt, RadicalRatio;
  core              checked operations, canonical comparison, explicit
                    undefined states.

  Event engine      Deterministic event ordering, clock specification,
                    threshold semantics, path and count operators.

  Statistics        Mergeable moment accumulators, dependence tables,
                    risk forms and rank operators; separately labelled
                    approximations.

  Research adapter  Versioned outputs, feature availability timestamps,
                    train/test manifests, optional float conversion at ML
                    or reporting boundary.
  -----------------------------------------------------------------------

## Reference interfaces

encode_price(price: Money, rules: Ladder) -\> TickState

decode_price(state: TickState) -\> Money

gross_return(a: Money, b: Money) -\> Rational

compare_rational(a: Rational, b: Rational) -\> Ordering

quantise_return(r: Rational, scale: int) -\> ScaledInt

moments.update(x: int, y: int); moments.merge(other)

correlation_above(moments, threshold: Rational) -\> bool

event_stream(path, clock_spec) -\> Iterator\[Event\]

## Storage and deterministic execution

Store fixed-width integers with scale metadata in columnar tables; use
big integers or canonical numerator/denominator bytes when required. Do
not rely on a decimal type whose precision silently truncates
intermediate arithmetic. Serialize undefined values separately. Record
dataset hash, rules version, feature specification, code commit,
time-zone/session handling and partition scheme for every run.

Define a strict mode that rejects float inputs and intermediates within
the core; a hybrid mode may use a floating-point approximation only with
exact verification or an explicit error contract. ML model training,
reporting and visualisation may use floats outside the strict boundary.
Benchmark throughput and peak memory at both instrument and portfolio
scale.

TECHNICAL REFERENCE / 11

# Experiment design and evaluation

The first empirical objective is to separate arithmetic effects from
representation effects. Use the same data, timestamps, universe,
economic outcomes and splits across variants. Proposed experiments below
are hypotheses; all thresholds and success criteria must be frozen
before the final holdout.

  -------------------------------------------------------------------------
  **ID /             **Baseline and intervention**  **Primary evaluation**
  hypothesis**                                      
  ------------------ ------------------------------ -----------------------
  A1 Arithmetic      Stable float64 vs exact        Exact agreement,
  parity             rational and quantised integer threshold
                     moments.                       disagreements, runtime,
                                                    memory, overflow.

  B1 Pair dependence Pearson, rank correlation and  Future-window
                     factor-adjusted residual       dependence stability;
                     correlation vs count and       pair-selection
                     conditional dependence.        precision; coverage.

  B2 Path            Realised vol, absolute         Incremental
  decomposition      returns, trend and reversal    out-of-sample loss or
                     baselines vs V₁, V₂,           rank IC; turnover and
                     efficiency and jump            liquidity controls.
                     histograms.                    

  B3                 Calendar bars vs threshold     Future risk forecast
  Multiscale/event   clocks on common observations. loss; mean-reversion
  time                                              timing in wall-clock
                                                    days; costs.

  B4 Relative        Standard pair returns, hedge   Future relative return
  geometry           residuals and z-scores vs      rank IC, calibrated
                     exact relative factors and     directional
                     discrete log-state distances.  probability, net
                                                    returns.

  B5 Portfolio risk  Stable covariance/shrinkage vs Risk forecast loss, PSD
                     exact covariance and discrete  checks, calibration and
                     scenario models.               stress coverage.
  -------------------------------------------------------------------------

## Design controls

• Daily research: point-in-time equity universe, delistings, corporate
actions and dividends, benchmark factors and sector metadata. Intraday
research: historical rule schedules, quotes/trades and sequence
ordering; obtain data rights first.

• Use chronological train/validation/holdout partitions with purging of
overlapping forward labels and an embargo where appropriate. Fit bins,
normalisation, pair selection and hyperparameters only on training data.

• Compare on identical forecast horizons and sample coverage; use block
bootstrap or suitable clustered inference for dependent observations.
Predefine primary endpoints, report confidence intervals and account for
multiple tests.

• Ablate numeric backend, coordinate system, sampling clock and feature
family independently. Report missingness, tick-size/liquidity
stratification, turnover, spreads, execution assumptions and performance
across regimes.

For equity relative value, use forward relative return and future pair
stability as initial labels; compare at 20-, 40- and 60-trading-day
horizons as provisional choices. Event-time labels should also report
equivalent elapsed calendar time. No claims of predictive value until
untouched holdout results exist.

TECHNICAL REFERENCE / 12

# Kickoff and delivery plan

Proposed eight-week pilot, subject to team capacity and data
availability. Workstream ownership is role-based; no named staffing or
budget is assumed. The arithmetic library and daily-data studies are the
critical path; intraday event research can proceed in parallel once
licensed data is accessible.

  -----------------------------------------------------------------------
  **Stage**    **Deliverables**                 **Exit gate**
  ------------ -------------------------------- -------------------------
  W1 Scope &   Project repository, data         Sponsor confirms scope;
  data         inventory, baseline definitions, data provenance and
               rule model, experiment register. access documented.

  W2--3 Exact  Python oracle, integer           All reference and
  core         price/return types, moment       invariant tests pass; no
               accumulator, checked             implicit float in strict
               comparisons, property tests.     mode.

  W3--4        Stable float64 comparisons,      Parity and error report;
  Baselines    synthetic stress suite, daily    scale/overflow policy
               feature dataset, performance     approved.
               profile.                         

  W4--6        Count tensors, path operators,   Reproducible walk-forward
  Discrete     rational bins, rank comparisons, results, matched baseline
  features     pair research.                   and ablations.

  W6--7        Ladder validation, crossing      Coverage and rule audit;
  Intraday     clocks and multiscale features   event replay tests; no
  pilot        for a small liquid universe.     off-ladder coercion.

  W8 Review    Technical memo, benchmarks,      Continue, narrow, or stop
               holdout findings, next-phase     based on predeclared
               decision.                        evidence.
  -----------------------------------------------------------------------

## Roles and governance

Research lead: hypotheses, baselines, statistical design and result
interpretation. Quant developer: core types, operators, testing and
profiling. Data engineer: market-data ingestion and point-in-time
rule/metadata lineage. Independent reviewer: numerical correctness,
leakage audit and reproducibility. Sponsor: scope, resourcing and
acceptance gates. One person may cover multiple roles in a small pilot.

## Kickoff agenda and decisions

• Agree the strict integer-only boundary versus hybrid extensions;
freeze scale candidates, data conventions and initial equity universe.

• Identify available raw and adjusted data, exchange rules and
quote/trade history. Confirm whether historical pairs research can be
reused without leakage.

• Approve comparison baselines, primary endpoints, holdout protocol,
resource limits and the minimum commercially relevant effect size.

• Assign owners and select repository, test harness and experiment
registry. Schedule the first design review after oracle and
rule-contract completion.

TECHNICAL REFERENCE / 13

# Verification, risks and acceptance criteria

## Mandatory numerical and property tests

  -----------------------------------------------------------------------
  **Property**       **Test / expected result**
  ------------------ ----------------------------------------------------
  Ladder mapping     Encode/decode round-trip; both sides of every
                     boundary; invalid prices rejected; version changes
                     explicit.

  Rational algebra   Canonical sign, zero denominator rejection, exact
                     ordering, composition, negative numerator, G=1.

  Quantisation       Half-even ties, negative values, bound ≤ 1/(2S), no
                     scale mixing; floor-log composition defect in {0,1}.

  Moment algebra     Match Fraction oracle; merge and rolling
                     equivalence; constant series undefined correlation;
                     C²≤AB.

  Risk               K symmetric and PSD on common rows; exact quadratic
                     forms match direct portfolio returns.

  Event semantics    Gaps, zero moves, repeated timestamps, jump
                     crossings, reversal confirmation, session resets.

  Determinism        Identical results for partition order and parallel
                     reduction; checked overflow or explicit fallback.
  -----------------------------------------------------------------------

## Illustrative accumulator capacity

For S=10⁶ and \|r\|≤2 (a declared bound, not a universal market limit),
M=2×10⁶. At n=10⁶, n²M²≤4×10²⁴, so terms need about 83 magnitude bits;
64-bit integers are insufficient. A signed 128-bit accumulator can hold
these terms under this bound, but C² can require about 164 magnitude
bits before threshold factors. Always widen predicates separately.
Actual instrument limits, exposures and horizon determine the bound.

## Risk register

Data validity: tick rules may be incomplete, and adjusted series do not
represent actual order ladders. Mitigate with explicit coordinate types
and venue-rule audits. Computational cost: rational denominators and
exact linear algebra may grow excessively; use oracle, fixed-point
candidates and checked fallbacks. Statistical overfitting: large tensors
encourage sparse cells and selection bias; use regularisation,
predeclared bins, holdouts and minimum support. Economic interpretation:
tick activity may proxy for price level, liquidity or venue changes;
control for these variables and transaction costs.

## Acceptance and stopping rules

Track A passes only if the oracle suite is exact, resource limits are
met on agreed workloads, and quantisation error is measured. Track B
advances only if at least one preregistered feature family demonstrates
reproducible incremental value with uncertainty estimates, robust
controls and acceptable costs. Exactness alone is a valid engineering
outcome, but is not evidence of alpha. If native features add no value,
retain useful arithmetic components and stop or narrow that workstream.

TECHNICAL REFERENCE / 14

# References and open questions

The references below establish relevant prior art. They are selected
starting points, not an exhaustive literature review or a claim of
novelty. All links point to public publisher, exchange or institutional
pages.

\[1\] Japan Exchange Group. Trading Rules of Domestic Stocks: Tick Size.

https://www.jpx.co.jp/english/equities/trading/domestic/07.html

\[2\] Hillis, W. D. (1989). Richard Feynman and the Connection Machine.
Physics Today.

https://doi.org/10.1063/1.881196

\[3\] Chan, T. F., Golub, G. H., & LeVeque, R. J. (1983). Algorithms for
Computing the Sample Variance: Analysis and Recommendations. The
American Statistician 37(3), 242--247.

https://doi.org/10.1080/00031305.1983.10483115

\[4\] Kendall, M. G. (1938). A New Measure of Rank Correlation.
Biometrika 30, 81--93.

https://doi.org/10.1093/biomet/30.1-2.81

\[5\] Zhang, L., Mykland, P. A., & Aït-Sahalia, Y. (2005). A Tale of Two
Time Scales: Determining Integrated Volatility With Noisy High-Frequency
Data. JASA 100, 1394--1411.

https://www.nber.org/papers/w10111

\[6\] Xiao, X., & Yamamoto, R. (2024). Realized volatility, price
informativeness, and tick size: A market microstructure approach.
International Review of Economics & Finance, 410--426.

https://doi.org/10.1016/j.iref.2023.07.109

\[7\] Glattfelder, J. B., Dupuis, A., & Olsen, R. B. (2011). Patterns in
high-frequency FX data: discovery of 12 empirical scaling laws.
Quantitative Finance.

https://www.sg.ethz.ch/publications/2011/glattfelder2011patterns-in-high-frequency/

\[8\] Cont, R., & de Larrard, A. (2013). Price Dynamics in a Markovian
Limit Order Market. SIAM Journal on Financial Mathematics.

https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1735338

## Open questions for the first research review

• What is the minimum return resolution needed for stable pair selection
and portfolio risk rankings?

• Which discrete features retain genuine path information after
controlling for ordinary returns and liquidity?

• Which market clocks are comparable across assets, and when do their
benefits survive transaction costs?

• Can exact arithmetic provide a reproducibility advantage at acceptable
throughput on the actual research universe?

Version 0.1. The proposal includes provisional research choices and
synthetic examples; no empirical backtest or production benchmark has
yet been run.
