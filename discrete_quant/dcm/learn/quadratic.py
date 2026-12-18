"""Compiled least-squares problems: compile once, fit many models.

For a design matrix X and a response y, the residual sum of squares of any
coefficient vector b is a function of three compiled quantities,

    rss(b) = b^t G b - 2 h^t b + q,      G = X^t X,  h = X^t y,  q = y^t y.

A ``QuadraticProblem`` holds G, h, q, the observation count and the meaning
of the coefficients. Every model family whose data term is the squared
error is fitted from it, without the observations:

    ols             G b = h
    ridge           (G + lam P) b = h
    lasso           minimise rss(b) / 2 + lam * |b|_1            (penalised part)
    elastic_net     lasso with an added (lam2 / 2) b^t b         (penalised part)
    best_subset     least squares on the best k of the regressors
    lattice         least squares over a lattice of coefficients
    certify_ridge   an error bound for a proposed ridge solution

The families differ in penalties and constraints only. Each method returns
a ``Model``: the problem, the family and its parameters, and ``result``,
which is the solver's own result object, unchanged (``linalg.Unique`` or
``AffineFamily``, ``LassoSolution``, ``LatticeFit``, ``SubsetFit``,
``CertifiedCandidate``, or ``ResourceLimit``). ``Model.verify`` checks the
result against the problem again.

Conventions. With an intercept its coefficient comes first and is named
``INTERCEPT``; the other coefficients follow in the order of the
regressors. The intercept is penalised like any other coefficient unless
``penalise_intercept=False`` is passed, which is the convention of the
functions these methods delegate to. ``penalise_intercept=False`` exempts
the intercept from every penalty of the family: the ridge penalty, and
both the L1 and the L2 penalty of the elastic net. The lasso objective
above is half the rss plus the penalty, as in ``learn.lasso``.

A problem is compiled from a ``Gram`` (``from_gram``), which carries the
schema along, or from observations (``from_observations``). The raw-data
entry points of ``learn.linear`` compile and then delegate here.

Validity. Not every (G, h, q, n) is a squared-error problem. For data X, y
with n rows the matrix M = [[G, h], [h^t, q]] is [X y]^t [X y], and so

    V1  M is positive semidefinite (in particular G is, and q >= 0);
    V2  rank(M) <= n;
    V3  with n = 0, everything is zero;
    V4  with an intercept, G[0][0] = n and, if the sum of the response is
        recorded, h[0] = y_sum;
    V5  without an intercept, y_sum^2 <= n q when y_sum is recorded.

These are necessary. Over the reals V1 to V4 are also sufficient: some
real data has exactly these statistics. They are not sufficient for
rational data (q = 2 with n = 1 needs y = sqrt 2), and nothing here claims
that. What the model families need is V1: with G positive semidefinite
the objective is convex and bounded below, a stationary point is a global
minimum, and the optimality conditions of the lasso are sufficient.
Without it "the solution of G b = h" can be a saddle or a maximum, as for
G = [[-1]].

Every model method therefore establishes V1 to V5 before it fits
(``establish_psd``), and raises ``DomainError`` for a problem that fails.
The decision is made once: the problem a ``Model`` carries is the
validated one, and fitting it again costs nothing more.

Evidence. ``evidence`` (a ``certify.PsdEvidence``) records that the
conditions hold and on what grounds: taken over from the ``Gram`` in
``from_gram``, CONSTRUCTED in ``from_observations``, kept by ``select``,
and VERIFIED once ``establish_psd`` has decided them. It cannot be
supplied: it is not a constructor argument, ``dataclasses.replace`` gives
a problem with evidence NONE, and so does a pickle or a copy; the class
cannot be subclassed, so the attribute cannot be redefined. A problem
built from bare matrices starts at NONE and is decided before its first
fit. The values a problem holds are immutable, so evidence once
established stays true of them.

Verification. ``Model.check`` examines a result again, independently of
the search that produced it and without relying on evidence: it decides
V1 to V5 from the numbers and then checks the family's own conditions. It
returns a ``Verification`` that says which properties were established
(feasibility, the stated objective, stationarity, a local or the global
optimum, uniqueness, an error bound), which the result asserts but the
check did not establish, and on what hypotheses. ``Model.verify`` is the
same check as a single boolean.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
from math import comb

from ..certify import LinearSystem, PsdEvidence, verify
from ..core import DimensionError, DomainError, Q, ResourceLimit, is_int, require_int
from ..operators import linalg
from ..stats.schema import Schema, SchemaError
from ..stats.sufficient import INTERCEPT, Gram
from . import lasso as lasso_mod
from . import linear, quantised


@dataclass(frozen=True)
class SubsetFit:
    """Least squares restricted to ``support`` (indices into the terms).
    ``ties`` lists every support of the same size with the same rss."""

    support: tuple
    beta: tuple            # full length, zero off the support
    rss: Fraction
    ties: tuple = ()


def unrealisable(g, h, q, n, intercept=False, y_sum=None, budget=None):
    """Why (G, h, q, n) cannot be the statistics of a least-squares
    problem: a sentence naming the first of the conditions V1 to V5 of the
    module documentation that fails, None when all hold, or the
    ``ResourceLimit`` that stopped the decision. The conditions are
    necessary, not sufficient."""
    p = len(h)
    if n == 0 and (any(h) or q or any(any(r) for r in g) or y_sum):
        return "there are no observations, and the statistics are not all zero"
    if intercept and g[0][0] != n:
        return f"the intercept's diagonal entry is {g[0][0]}, not the observation count {n}"
    if intercept and y_sum is not None and h[0] != y_sum:
        return f"the intercept's entry of h is {h[0]}, not the sum of the response {y_sum}"
    if q < 0:
        return "q, a sum of squares, is negative"
    if y_sum is not None and y_sum * y_sum > n * q:
        return "the sum of the response is too large for its sum of squares"
    full = [list(g[i]) + [h[i]] for i in range(p)] + [list(h) + [q]]
    decision = linalg.psd_decide(full, budget)
    if isinstance(decision, ResourceLimit):
        return decision
    if not decision.is_psd:
        return "[[G, h], [h^t, q]] is not positive semidefinite"
    if decision.rank > n:
        return (f"[[G, h], [h^t, q]] has rank {decision.rank}, more than the {n} observations "
                "can produce")
    return None


def _sealed(problem, evidence):
    """Record evidence on a problem. Private to this module: the only
    callers are the paths that established it."""
    object.__setattr__(problem, "evidence", evidence)
    return problem


@dataclass(frozen=True)
class QuadraticProblem:
    g: tuple
    h: tuple
    q: Fraction
    n: int
    terms: tuple                     # one label per coefficient
    response: object = None
    y_sum: Fraction = None           # sum of the response, when known
    schema: Schema = None
    intercept: bool = field(default=False)
    # not an argument and not part of equality: see "Evidence" in the module documentation
    evidence: PsdEvidence = field(default=PsdEvidence.NONE, init=False, compare=False)

    def __post_init__(self):
        g = tuple(tuple(r) for r in linalg.matrix(self.g))
        h = tuple(linalg.vector(self.h))
        p = len(h)
        if p == 0:
            raise DimensionError("a problem needs at least one coefficient")
        if linalg.shape(g) != (p, p):
            raise DimensionError("G must be square and match h")
        if any(g[i][j] != g[j][i] for i in range(p) for j in range(i)):
            raise DomainError("G must be symmetric")
        terms = tuple(self.terms)
        if len(terms) != p or len(set(terms)) != p:
            raise DimensionError("one distinct term per coefficient is required")
        require_int(self.n, "n")
        if self.n < 0:
            raise DomainError("the observation count cannot be negative")
        if not isinstance(self.intercept, bool):
            raise DomainError("intercept is True or False")
        if self.intercept and terms[0] != INTERCEPT:
            raise DomainError("an intercept is the first term")
        for name, value in (("g", g), ("h", h), ("q", Q(self.q)), ("terms", terms),
                            ("y_sum", None if self.y_sum is None else Q(self.y_sum))):
            object.__setattr__(self, name, value)

    def __init_subclass__(cls, **kwargs):
        """Not subclassable: a subclass could redefine ``evidence`` or the
        methods that consult it, and with them what a fit may assume."""
        raise TypeError("QuadraticProblem cannot be subclassed")

    def _values(self):
        return (self.g, self.h, self.q, self.n, self.terms, self.response, self.y_sum,
                self.schema, self.intercept)

    def __reduce__(self):
        """Pickles and copies are rebuilt from the values, so they start
        with evidence NONE whatever the bytes say."""
        return (QuadraticProblem, self._values())

    # -- compilation ----------------------------------------------------------

    @classmethod
    def from_gram(cls, gram, y, xs, intercept=True):
        """The problem of regressing column ``y`` of a ``Gram`` on columns
        ``xs`` (indices or field names). The schema travels with it."""
        if not isinstance(gram, Gram):
            raise DimensionError("from_gram expects a Gram")
        xs = [gram._col(i, "regressor") for i in xs]
        y = gram._col(y, "response")
        if y in xs:
            raise DomainError("the response cannot also be a regressor")
        if len(set(xs)) != len(xs):
            raise DomainError("a regressor is listed twice")
        z = gram.matrix()
        cols = ([0] if intercept else []) + [i + 1 for i in xs]
        label = (lambda i: i) if gram.schema is None else (lambda i: gram.schema.names[i])
        out = cls([[z[a][b] for b in cols] for a in cols], [z[a][y + 1] for a in cols],
                  z[y + 1][y + 1], gram.n,
                  ((INTERCEPT,) if intercept else ()) + tuple(label(i) for i in xs),
                  label(y), gram.sums[y], gram.schema, intercept)
        return _sealed(out, gram.evidence)       # a principal submatrix of the Gram's Z^t Z

    @classmethod
    def from_observations(cls, xs, ys, intercept=True, names=None):
        """Compile observations: rows ``xs`` of regressors and responses
        ``ys``. ``names`` labels the regressors (default: their indices)."""
        ys = [Q(v) for v in ys]                  # read once: either may be an iterator
        g, h, q = linear.normal_equations(xs, ys, intercept)
        width = len(h) - int(intercept)
        names = tuple(range(width)) if names is None else tuple(names)
        if len(names) != width:
            raise DimensionError("one name per regressor is required")
        out = cls(g, h, q, len(ys), ((INTERCEPT,) if intercept else ()) + names, None,
                  sum(ys, Fraction(0)), None, intercept)
        return _sealed(out, PsdEvidence.CONSTRUCTED)

    def select(self, terms):
        """The problem restricted to some of the terms, in the order given:
        the coefficients of the others are fixed at zero."""
        idx = [self.index(t) for t in terms]
        if not idx or len(set(idx)) != len(idx):
            raise DimensionError("select needs distinct terms")
        keeps = self.intercept and idx[0] == 0
        out = QuadraticProblem([[self.g[a][b] for b in idx] for a in idx],
                               [self.h[a] for a in idx], self.q, self.n,
                               tuple(self.terms[a] for a in idx), self.response, self.y_sum,
                               self.schema, keeps)
        return _sealed(out, self.evidence)       # a principal submatrix, same count and sums

    def establish_psd(self, budget=None):
        """This problem with evidence that it is a squared-error problem:
        itself if it has some, otherwise a copy marked VERIFIED after
        deciding the conditions V1 to V5 of the module documentation
        (positive semidefiniteness of [[G, h], [h^t, q]] among them).
        Raises ``DomainError`` if one fails; returns ``ResourceLimit`` if
        ``budget`` runs out, which establishes nothing."""
        if self.evidence.established:
            return self
        reason = unrealisable(self.g, self.h, self.q, self.n, self.intercept, self.y_sum, budget)
        if isinstance(reason, ResourceLimit):
            return reason
        if reason is not None:
            raise DomainError("G, h, q and n are not the statistics of a least-squares problem: "
                              + reason)
        return _sealed(QuadraticProblem(*self._values()), PsdEvidence.VERIFIED)

    # -- reading --------------------------------------------------------------

    def __len__(self):
        return len(self.h)

    def index(self, term):
        try:
            return self.terms.index(term)
        except ValueError:
            raise DimensionError(f"no term {term!r}; the terms are {list(self.terms)}") from None

    def _beta(self, beta):
        beta = linalg.vector(beta)
        if len(beta) != len(self.h):
            raise DimensionError("one coefficient per term is required")
        return beta

    def objective(self, beta):
        """The residual sum of squares of ``beta``: b^t G b - 2 h^t b + q."""
        beta = self._beta(beta)
        return self.q - 2 * linalg.dot(self.h, beta) + linalg.quadratic_form(self.g, beta)

    rss = objective

    def gradient(self, beta):
        """The gradient of the objective, 2 (G b - h)."""
        beta = self._beta(beta)
        return [2 * (a - b) for a, b in zip(linalg.matvec(self.g, beta), self.h)]

    @property
    def tss(self):
        """Total sum of squares of the response: about its mean when the
        problem has an intercept, about zero otherwise."""
        if not self.intercept:
            return self.q
        if self.y_sum is None or self.n == 0:
            raise DomainError("the sum of the response is not known")
        return self.q - self.y_sum ** 2 / self.n

    def _flags(self, penalise_intercept):
        return [not (self.intercept and i == 0 and not penalise_intercept)
                for i in range(len(self.h))]

    def _free(self, penalise_intercept):
        return [0] if self.intercept and not penalise_intercept else []

    # -- model families -------------------------------------------------------

    def _fit(self, family, parameters, solve, budget=None):
        """Establish that this is a squared-error problem, then fit. The
        model carries the validated problem."""
        problem = self.establish_psd(budget)
        if isinstance(problem, ResourceLimit):
            return Model(self, family, parameters, problem)
        return Model(problem, family, parameters, solve(problem))

    def ols(self, budget=None):
        return self._fit("ols", {}, lambda p: linalg.solve(p.g, p.h, budget), budget)

    def ridge(self, lam, penalise_intercept=True):
        flags = self._flags(penalise_intercept)
        return self._fit("ridge", {"lam": Q(lam), "penalise": tuple(flags)},
                         lambda p: linear.ridge(p.g, p.h, lam, flags))

    def certify_ridge(self, lam, candidate, penalise_intercept=True, mu=None):
        """A proven bound on the distance of ``candidate`` from the exact
        ridge solution; see ``linear.certify_ridge``. The bound needs
        G + lam P - mu I positive semidefinite. With every coordinate
        penalised and the default mu = lam that matrix is G, which the
        problem's validity already covers; otherwise it is decided here.
        ``parameters["psd"]`` says which: the problem's evidence
        ("constructed" or "verified"), or "decided"."""
        flags = self._flags(penalise_intercept)
        params = {"lam": Q(lam), "penalise": tuple(flags), "psd": "decided"}

        def bound(p):
            if mu is None and all(flags) and Q(lam) > 0:
                a, rhs = linear.ridge_system(p.g, p.h, lam, flags)
                beta = linear.exact_candidate(candidate)
                if len(beta) != len(rhs):
                    raise DimensionError("candidate has the wrong length")
                params["psd"] = p.evidence.name.lower()
                return linear.residual_bound(a, rhs, beta, Q(lam))
            return linear.certify_ridge(p.g, p.h, lam, candidate, flags, mu)

        return self._fit("ridge-candidate", params, bound)

    def lasso(self, lam, penalise_intercept=True, budget=None):
        return self.elastic_net(lam, 0, penalise_intercept, budget, "lasso")

    def elastic_net(self, lam, lam2, penalise_intercept=True, budget=None, family="elastic-net"):
        """Minimise rss(b) / 2 + lam * sum |b_j| + (lam2 / 2) sum b_j^2, the
        sums running over the penalised coefficients: all of them, or all
        but the intercept with ``penalise_intercept=False``."""
        free = self._free(penalise_intercept)
        params = {"lam": Q(lam), "lam2": Q(lam2), "free": tuple(free)}
        return self._fit(family, params,
                         lambda p: lasso_mod.lasso(p.g, p.h, lam, lam2, free, budget), budget)

    def _supports(self, size):
        """For best subset: the indices kept in every support (the
        intercept), the number of supports with ``size`` regressors, and
        an iterator over them as index tuples."""
        fixed = (0,) if self.intercept else ()
        pool = [i for i in range(len(self.h)) if i not in fixed]
        if not is_int(size) or not 0 <= size <= len(pool):
            raise DomainError(f"size must be an int between 0 and {len(pool)}")
        return fixed, comb(len(pool), size), (fixed + c for c in combinations(pool, size))

    def _restricted(self, idx):
        """Least squares with the coefficients outside ``idx`` fixed at
        zero: (beta, rss)."""
        beta = [Fraction(0)] * len(self.h)
        if idx:
            res = linalg.solve([[self.g[a][b] for b in idx] for a in idx], [self.h[a] for a in idx])
            if isinstance(res, linalg.Inconsistent):
                raise DomainError("normal equations are inconsistent: G and h are not the "
                                  "statistics of a least-squares problem")
            values = res.solution if isinstance(res, linalg.Unique) else res.particular
            for a, v in zip(idx, values):
                beta[a] = v
        return tuple(beta), self.objective(beta)

    def best_subset(self, size, limit=200000):
        """Least squares on the ``size`` regressors with the smallest rss,
        by exact enumeration. An intercept is always included and does not
        count toward ``size``. ``ResourceLimit`` when there are more than
        ``limit`` subsets."""
        count = self._supports(size)[1]

        def search(p):
            if count > limit:
                return ResourceLimit(f"{count} subsets exceed the limit {limit}")
            best, ties = None, []
            for idx in p._supports(size)[2]:
                beta, loss = p._restricted(idx)
                if best is None or loss < best.rss:
                    best, ties = SubsetFit(idx, beta, loss), [idx]
                elif loss == best.rss:
                    ties.append(idx)
            return SubsetFit(best.support, best.beta, best.rss, tuple(ties))

        return self._fit("best-subset", {"size": size}, search)

    def lattice(self, step, bound, exhaustive=False, **options):
        """Coefficients restricted to step * {-bound, ..., bound}:
        ``quantised.coordinate_search`` (a local optimum) or, with
        ``exhaustive``, ``quantised.exhaustive`` (the global one)."""
        search = quantised.exhaustive if exhaustive else quantised.coordinate_search
        params = {"step": Q(step), "bound": bound, "exhaustive": bool(exhaustive)}
        return self._fit("lattice", params,
                         lambda p: search(p.g, p.h, p.q, step, bound, **options))


# ---- what a check of a result established -----------------------------------

PROBLEM = "problem"                  # V1 to V5: possible statistics of a least-squares problem
FEASIBLE = "feasible"                # well formed, and within the family's constraints
OBJECTIVE = "objective"              # every stated value (rss, objective, residual) is as computed
STATIONARY = "stationary"            # the family's first-order conditions hold exactly
LOCAL_OPTIMUM = "local-optimum"      # no single-coefficient lattice move improves
GLOBAL_OPTIMUM = "global-optimum"    # a minimiser of the family's whole problem
UNIQUE = "unique"                    # the only minimiser
ERROR_BOUND = "error-bound"          # the stated bound on the distance to the solution holds
TIES = "ties"                        # the listed ties are all the tied optima

PROPERTIES = (PROBLEM, FEASIBLE, OBJECTIVE, STATIONARY, LOCAL_OPTIMUM, GLOBAL_OPTIMUM, UNIQUE,
              ERROR_BOUND, TIES)

_CONVEX = ("G is positive semidefinite (condition V1, decided here from the numbers), so the "
           "objective is convex and its first-order conditions are sufficient for a global minimum")


@dataclass(frozen=True)
class Verification:
    """The outcome of ``Model.check``.

    ``established``    the properties (constants of this module) that the
                       check proved for this result
    ``unestablished``  (property, reason) for what the result asserts, or
                       its family aims at, that the check did not decide
    ``failures``       what was found wrong; empty when nothing was
    ``hypotheses``     what the established properties rest on

    Truthy when there are no failures; nothing is established when there
    are some. A truthy verification establishes exactly what
    ``established`` lists, which for some families is less than
    optimality: read it, or use ``has``."""

    family: str
    established: tuple = ()
    unestablished: tuple = ()
    failures: tuple = ()
    hypotheses: tuple = ()

    def __bool__(self):
        return not self.failures

    def has(self, *properties):
        """Whether the check succeeded and established all of these."""
        unknown = [x for x in properties if x not in PROPERTIES]
        if unknown:
            raise DomainError(f"not a property: {unknown}; the properties are {list(PROPERTIES)}")
        return not self.failures and all(x in self.established for x in properties)


class _Notes:
    """Collects the findings of one check."""

    def __init__(self, family):
        self.family, self.ok, self.open, self.bad, self.given = family, [], [], [], []

    def need(self, condition, failure):
        if not condition:
            self.bad.append(failure)
        return bool(condition)

    def result(self):
        if self.bad:
            return Verification(self.family, failures=tuple(self.bad))
        return Verification(self.family, tuple(x for x in PROPERTIES if x in self.ok),
                            tuple(self.open), (), tuple(dict.fromkeys(self.given)))


@dataclass(frozen=True)
class Model:
    """A fitted model: the problem, the family, its parameters, and the
    solver's own ``result``."""

    problem: QuadraticProblem
    family: str
    parameters: dict
    result: object

    @property
    def solved(self):
        """False when the solver stopped at a resource limit."""
        return not isinstance(self.result, ResourceLimit)

    @property
    def unique(self):
        """Whether the coefficients are the only minimiser the solver's
        result establishes. A linear system says so itself; the other
        families do not claim uniqueness."""
        return isinstance(self.result, linalg.Unique)

    @property
    def beta(self):
        r = self.result
        if isinstance(r, ResourceLimit):
            raise DomainError(f"no coefficients: {r}")
        if isinstance(r, linalg.Unique):
            return tuple(r.solution)
        if isinstance(r, linalg.AffineFamily):
            return tuple(r.particular)
        if isinstance(r, linalg.Inconsistent):
            raise DomainError("the equations are inconsistent: G and h are not the statistics "
                              "of a least-squares problem")
        return tuple(r.beta)

    @property
    def coefficients(self):
        """The coefficients by term."""
        return dict(zip(self.problem.terms, self.beta))

    @property
    def rss(self):
        return self.problem.objective(self.beta)

    @property
    def r_squared(self):
        tss = self.problem.tss
        if tss == 0:
            raise DomainError("the response has no variation")
        return 1 - self.rss / tss

    def in_units(self):
        """The coefficients by term for values in the fields' units instead
        of stored values: a slope b becomes b * s_x / s_y and the intercept
        b / s_y, with s the schema's scales."""
        schema = self.problem.schema
        if schema is None:
            raise SchemaError("a problem without a schema has no scales")
        scale = dict(zip(schema.names, schema.scales))
        try:
            sy = scale[self.problem.response]
            return {t: b / sy if t == INTERCEPT else b * scale[t] / sy
                    for t, b in self.coefficients.items()}
        except KeyError as exc:
            raise SchemaError(f"term {exc.args[0]!r} is not a field of the schema") from None

    # -- verification ---------------------------------------------------------

    def verify(self, exhaustive=False, limit=200000):
        """``bool(self.check(...))``: True when the check found nothing
        wrong. What that establishes depends on the family; ``check`` says
        exactly what."""
        return bool(self.check(exhaustive, limit))

    def check(self, exhaustive=False, limit=200000):
        """Check the result against the problem again, independently of the
        search that produced it and of any evidence the problem carries.
        Returns a ``Verification``. A malformed result or parameter is a
        failure, never an exception.

        First the problem itself: the conditions V1 to V5 of the module
        documentation, decided from the numbers. Then, by family:

          ols, ridge       the linear-system certificate (``certify.verify``):
                           stationary, hence a global optimum; unique when
                           the certificate is ``Unique``. For an
                           ``AffineFamily`` the minimisers are exactly the
                           family.
          ridge-candidate  the residual, the bound r.r / mu^2, the ``exact``
                           flag, and G + lam P - mu I positive semidefinite:
                           the error bound.
          lasso, elastic-net  the optimality conditions, the support and the
                           stated objective: a global optimum. Uniqueness
                           is not claimed.
          best-subset      the support has the required size, is in range
                           and holds the intercept; the coefficients vanish
                           off it and are least squares on it; the rss is
                           as stated; every listed tie is a support of the
                           same kind with the same rss. That no other
                           support is better, and that the list of ties is
                           complete, is established only with
                           ``exhaustive=True``, by enumerating again.
          lattice          integer multiples within the bound, coefficients
                           step * multiples, the rss as stated, listed ties
                           genuine, and no single-coefficient move better
                           (a local optimum). A claimed global optimum is
                           established only with ``exhaustive=True``.

        ``exhaustive`` repeats the enumeration when it has at most
        ``limit`` candidates and is otherwise reported as unestablished."""
        notes = _Notes(self.family)
        if not self.solved:
            notes.bad.append(f"the solver stopped at a resource limit: {self.result}")
            return notes.result()
        p = self.problem
        if not isinstance(p, QuadraticProblem):
            notes.bad.append("the model has no QuadraticProblem")
            return notes.result()
        reason = unrealisable(p.g, p.h, p.q, p.n, p.intercept, p.y_sum)
        if reason is not None:
            notes.bad.append("G, h, q and n are not the statistics of a least-squares problem: "
                             + reason)
            return notes.result()
        notes.ok.append(PROBLEM)
        notes.given.append("the conditions checked for the problem are necessary for it to "
                           "describe data, not sufficient")
        checker = _CHECKS.get(self.family) if isinstance(self.family, str) else None
        if checker is None:
            notes.bad.append(f"unknown model family {self.family!r}")
            return notes.result()
        try:
            checker(self, notes, exhaustive, limit)
        except Exception as exc:        # whatever a forged field does when compared or computed with
            notes.bad.append(f"malformed result or parameters: {type(exc).__name__}: {exc}")
        return notes.result()


def _vector(values, length, what, notes):
    """A tuple of exact numbers of the right length, or None with a failure."""
    values = tuple(values)
    if len(values) != length or any(isinstance(v, bool) or not isinstance(v, (int, Fraction))
                                    for v in values):
        notes.bad.append(f"{what} must be {length} exact numbers")
        return None
    return values


def _check_linear(model, notes, exhaustive, limit):
    p, r, par = model.problem, model.result, model.parameters
    if model.family == "ols":
        a, rhs = p.g, p.h
    else:
        a, rhs = linear.ridge_system(p.g, p.h, par["lam"], par["penalise"])
    if not notes.need(isinstance(r, (linalg.Unique, linalg.AffineFamily)),
                      f"a {type(r).__name__} is not a solution of the normal equations"):
        return
    verdict = verify(LinearSystem(tuple(map(tuple, a)), tuple(rhs)), r)
    if not notes.need(verdict, "the linear-system certificate is invalid: "
                               f"{getattr(verdict, 'reason', '')}"):
        return
    notes.ok += [FEASIBLE, OBJECTIVE, STATIONARY, GLOBAL_OPTIMUM]
    notes.given.append(_CONVEX)
    if isinstance(r, linalg.Unique):
        notes.ok.append(UNIQUE)


def _check_candidate(model, notes, exhaustive, limit):
    p, r, par = model.problem, model.result, model.parameters
    if not notes.need(isinstance(r, linear.CertifiedCandidate),
                      "the result is not a certified candidate"):
        return
    a, rhs = linear.ridge_system(p.g, p.h, par["lam"], par["penalise"])
    beta = _vector(r.beta, len(rhs), "the candidate", notes)
    if beta is None:
        return
    mu = Q(r.eigenvalue_bound)
    res = tuple(x - y for x, y in zip(linalg.matvec(a, list(beta)), rhs))
    exact = not any(res)
    if not notes.need(mu > 0, "the eigenvalue bound is not positive"):
        return
    notes.need(tuple(r.residual) == res, "the stated residual is not that of the candidate")
    notes.need(r.exact is exact, "the exact flag does not agree with the residual")
    notes.need(r.error_bound_squared == linalg.dot(res, res) / (mu * mu),
               "the stated bound is not r.r / mu^2")
    shifted = [[a[i][j] - (mu if i == j else 0) for j in range(len(a))] for i in range(len(a))]
    notes.need(linalg.psd_decide(shifted).is_psd,
               "G + lam P - mu I is not positive semidefinite, so mu bounds nothing")
    if notes.bad:
        return
    notes.ok += [FEASIBLE, OBJECTIVE, ERROR_BOUND]
    notes.given.append("G + lam P - mu I is positive semidefinite (decided here), so the ridge "
                       "system has one solution and |candidate - solution|^2 <= r.r / mu^2")
    if exact:
        notes.ok += [STATIONARY, GLOBAL_OPTIMUM, UNIQUE]


def _check_lasso(model, notes, exhaustive, limit):
    p, r, par = model.problem, model.result, model.parameters
    if not notes.need(isinstance(r, lasso_mod.LassoSolution), "the result is not a lasso solution"):
        return
    beta = _vector(r.beta, len(p), "the coefficients", notes)
    if beta is None:
        return
    lam, lam2, free = par["lam"], par["lam2"], par["free"]
    violated = lasso_mod.kkt_check(p.g, p.h, lam, beta, lam2, free)
    notes.need(not violated, f"the optimality conditions fail: {violated}")
    notes.need(tuple(r.support) == tuple(j for j, b in enumerate(beta) if b != 0),
               "the stated support is not where the coefficients are non-zero")
    notes.need(r.objective == lasso_mod.objective(p.g, p.h, lam, beta, lam2, free),
               "the stated objective is not that of the coefficients")
    if notes.bad:
        return
    notes.ok += [FEASIBLE, OBJECTIVE, STATIONARY, GLOBAL_OPTIMUM]
    notes.given += [_CONVEX, "the penalties are non-negative"]


def _check_subset(model, notes, exhaustive, limit):
    p, r, par = model.problem, model.result, model.parameters
    if not notes.need(isinstance(r, SubsetFit), "the result is not a subset fit"):
        return
    size = par["size"]
    fixed, count, _ = p._supports(size)

    def well_formed(support, what):
        return notes.need(
            isinstance(support, tuple) and all(is_int(i) and 0 <= i < len(p) for i in support)
            and len(set(support)) == len(support) == size + len(fixed)
            and all(i in support for i in fixed),
            f"{what} {support!r} is not {size} distinct regressors"
            + (" with the intercept" if fixed else ""))

    beta = _vector(r.beta, len(p), "the coefficients", notes)
    if beta is None or not well_formed(r.support, "the support"):
        return
    grad = p.gradient(beta)
    notes.need(all(b == 0 for i, b in enumerate(beta) if i not in r.support),
               "a coefficient off the support is not zero")
    notes.need(all(grad[i] == 0 for i in r.support),
               "the coefficients are not least squares on the support")
    notes.need(r.rss == p.objective(beta), "the stated rss is not that of the coefficients")
    ties = tuple(r.ties)
    if ties and all(well_formed(t, "the tie") for t in ties):
        notes.need(any(set(t) == set(r.support) for t in ties),
                   "the support is not among its own ties")
        for t in ties:
            notes.need(p._restricted(t)[1] == r.rss, f"the tie {t!r} does not have the stated rss")
    if notes.bad:
        return
    notes.ok += [FEASIBLE, OBJECTIVE, STATIONARY]
    notes.given.append(_CONVEX + " on the chosen support")
    if not exhaustive or count > limit:
        why = ("pass exhaustive=True to enumerate again" if not exhaustive
               else f"{count} supports exceed the limit {limit}")
        notes.open += [(GLOBAL_OPTIMUM, "that no other support of this size has a smaller rss "
                                        "was not checked: " + why),
                       (TIES, "that the listed ties are all of them was not checked: " + why)]
        return
    losses = {idx: p._restricted(idx)[1] for idx in p._supports(size)[2]}
    best = min(losses.values())
    if notes.need(r.rss == best, f"a support of this size has the smaller rss {best}"):
        notes.ok.append(GLOBAL_OPTIMUM)
        tied = {frozenset(idx) for idx, loss in losses.items() if loss == best}
        if notes.need({frozenset(t) for t in ties} == tied,
                      "the listed ties are not all the tied supports"):
            notes.ok.append(TIES)


def _check_lattice(model, notes, exhaustive, limit):
    p, r, par = model.problem, model.result, model.parameters
    if not notes.need(isinstance(r, quantised.LatticeFit), "the result is not a lattice fit"):
        return
    step, bound, n = Q(par["step"]), par["bound"], len(p)
    if not notes.need(step > 0 and is_int(bound) and bound >= 0,
                      "the step must be positive and the bound a non-negative int"):
        return

    def on_lattice(m):
        return isinstance(m, tuple) and len(m) == n and all(is_int(v) and abs(v) <= bound for v in m)

    def loss(m):
        return p.objective([step * v for v in m])

    if not notes.need(on_lattice(r.multiples), "the multiples are not integers within the bound, "
                                               "one per coefficient"):
        return
    notes.need(tuple(r.beta) == tuple(step * v for v in r.multiples),
               "the coefficients are not step * multiples")
    here = loss(r.multiples)
    notes.need(r.rss == here, "the stated rss is not that of the coefficients")
    notes.need(isinstance(r.global_optimum, bool) and r.global_optimum == bool(par["exhaustive"]),
               "the global-optimum flag does not agree with the search that was asked for")
    ties = tuple(r.ties)
    if ties:
        notes.need(r.multiples in ties, "the point is not among its own ties")
    for t in ties:
        notes.need(on_lattice(t) and loss(t) == here,
                   f"the tie {t!r} is not a lattice point with the stated rss")
    if notes.bad:
        return
    notes.ok += [FEASIBLE, OBJECTIVE]
    for j in range(n):                   # convex in each coordinate: the two neighbours decide it
        for move in (-1, 1):
            m = list(r.multiples)
            m[j] += move
            if abs(m[j]) <= bound and loss(m) < here:
                notes.bad.append(f"moving coefficient {j} by one step lowers the rss, so the "
                                 "point is not even a coordinate-wise optimum")
                return
    notes.ok.append(LOCAL_OPTIMUM)
    notes.given.append(_CONVEX + " along each coordinate")
    if not r.global_optimum:
        return
    size = (2 * bound + 1) ** n
    if not exhaustive or size > limit:
        why = ("pass exhaustive=True to enumerate again" if not exhaustive
               else f"{size} lattice points exceed the limit {limit}")
        notes.open += [(GLOBAL_OPTIMUM, "the result says it is the global optimum; that was not "
                                        "checked: " + why),
                       (TIES, "that the listed ties are all of them was not checked: " + why)]
        return
    again = quantised.exhaustive(p.g, p.h, p.q, step, bound, limit)
    if notes.need(again.rss == here, f"a lattice point has the smaller rss {again.rss}"):
        notes.ok.append(GLOBAL_OPTIMUM)
        if notes.need(set(ties) == set(again.ties), "the listed ties are not all the tied points"):
            notes.ok.append(TIES)


_CHECKS = {"ols": _check_linear, "ridge": _check_linear, "ridge-candidate": _check_candidate,
           "lasso": _check_lasso, "elastic-net": _check_lasso, "best-subset": _check_subset,
           "lattice": _check_lattice}
