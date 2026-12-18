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

Evidence. The matrix [[G, h], [h^t, q]] is positive semidefinite for every
dataset. ``evidence`` (a ``certify.PsdEvidence``) says on what grounds that
holds here: taken over from the ``Gram`` in ``from_gram``, CONSTRUCTED in
``from_observations``, kept by ``select``, and NONE for a problem built
from bare matrices until ``establish_psd`` decides it. ``certify_ridge``
uses it: with evidence, every coordinate penalised and the default bound,
G + lam I - lam I = G is already known positive semidefinite and is not
decided again. ``Model.verify`` never relies on evidence; it decides
everything from the numbers.
"""

from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations
from math import comb

from ..certify import LinearSystem, PsdEvidence, verify
from ..core import DimensionError, DomainError, Q, ResourceLimit, require_int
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
    evidence: PsdEvidence = field(default=PsdEvidence.NONE, compare=False)   # not part of equality

    def __post_init__(self):
        if not isinstance(self.evidence, PsdEvidence):
            raise DomainError("evidence must be a PsdEvidence")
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
        if self.intercept and terms[0] != INTERCEPT:
            raise DomainError("an intercept is the first term")
        for name, value in (("g", g), ("h", h), ("q", Q(self.q)), ("terms", terms),
                            ("y_sum", None if self.y_sum is None else Q(self.y_sum))):
            object.__setattr__(self, name, value)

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
        return cls([[z[a][b] for b in cols] for a in cols], [z[a][y + 1] for a in cols],
                   z[y + 1][y + 1], gram.n,
                   ((INTERCEPT,) if intercept else ()) + tuple(label(i) for i in xs),
                   label(y), gram.sums[y], gram.schema, intercept, gram.evidence)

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
        return cls(g, h, q, len(ys), ((INTERCEPT,) if intercept else ()) + names, None,
                   sum(ys, Fraction(0)), None, intercept, PsdEvidence.CONSTRUCTED)

    def select(self, terms):
        """The problem restricted to some of the terms, in the order given:
        the coefficients of the others are fixed at zero."""
        idx = [self.index(t) for t in terms]
        if not idx or len(set(idx)) != len(idx):
            raise DimensionError("select needs distinct terms")
        keeps = self.intercept and idx[0] == 0
        return QuadraticProblem([[self.g[a][b] for b in idx] for a in idx],
                                [self.h[a] for a in idx], self.q, self.n,
                                tuple(self.terms[a] for a in idx), self.response, self.y_sum,
                                self.schema, keeps, self.evidence)

    def establish_psd(self, budget=None):
        """This problem with evidence that [[G, h], [h^t, q]] is positive
        semidefinite: itself if it has some, otherwise a copy marked
        VERIFIED after deciding it. Raises ``DomainError`` if the matrix is
        not positive semidefinite (G, h, q are then not the statistics of
        any data); returns ``ResourceLimit`` if ``budget`` runs out."""
        if self.evidence.established:
            return self
        full = [list(row) + [self.h[i]] for i, row in enumerate(self.g)] + [list(self.h) + [self.q]]
        decision = linalg.psd_decide(full, budget)
        if isinstance(decision, ResourceLimit):
            return decision
        if not decision.is_psd:
            raise DomainError("G, h and q are not the statistics of a least-squares problem: "
                              "[[G, h], [h^t, q]] is not positive semidefinite")
        return replace(self, evidence=PsdEvidence.VERIFIED)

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

    def ols(self, budget=None):
        return Model(self, "ols", {}, linalg.solve(self.g, self.h, budget))

    def ridge(self, lam, penalise_intercept=True):
        flags = self._flags(penalise_intercept)
        return Model(self, "ridge", {"lam": Q(lam), "penalise": tuple(flags)},
                     linear.ridge(self.g, self.h, lam, flags))

    def certify_ridge(self, lam, candidate, penalise_intercept=True, mu=None):
        """A proven bound on the distance of ``candidate`` from the exact
        ridge solution; see ``linear.certify_ridge``."""
        flags = self._flags(penalise_intercept)
        params = {"lam": Q(lam), "penalise": tuple(flags), "psd": "decided"}
        if self.evidence.established and mu is None and all(flags) and Q(lam) > 0:
            # G is positive semidefinite on the problem's evidence, so lam bounds
            # the eigenvalues of G + lam I from below without a further decision
            a, rhs = linear.ridge_system(self.g, self.h, lam, flags)
            beta = linear.exact_candidate(candidate)
            if len(beta) != len(rhs):
                raise DimensionError("candidate has the wrong length")
            cert = linear.residual_bound(a, rhs, beta, Q(lam))
            params["psd"] = self.evidence.name.lower()
        else:
            cert = linear.certify_ridge(self.g, self.h, lam, candidate, flags, mu)
        return Model(self, "ridge-candidate", params, cert)

    def lasso(self, lam, penalise_intercept=True, budget=None):
        return self.elastic_net(lam, 0, penalise_intercept, budget, "lasso")

    def elastic_net(self, lam, lam2, penalise_intercept=True, budget=None, family="elastic-net"):
        """Minimise rss(b) / 2 + lam * sum |b_j| + (lam2 / 2) sum b_j^2, the
        sums running over the penalised coefficients: all of them, or all
        but the intercept with ``penalise_intercept=False``."""
        free = self._free(penalise_intercept)
        params = {"lam": Q(lam), "lam2": Q(lam2), "free": tuple(free)}
        return Model(self, family, params, lasso_mod.lasso(self.g, self.h, lam, lam2, free, budget))

    def best_subset(self, size, limit=200000):
        """Least squares on the ``size`` regressors with the smallest rss,
        by exact enumeration. An intercept is always included and does not
        count toward ``size``. ``ResourceLimit`` when there are more than
        ``limit`` subsets."""
        require_int(size, "size")
        fixed = [0] if self.intercept else []
        pool = [i for i in range(len(self.h)) if i not in fixed]
        if not 0 <= size <= len(pool):
            raise DomainError(f"size must be between 0 and {len(pool)}")
        params = {"size": size}
        if comb(len(pool), size) > limit:
            return Model(self, "best-subset", params,
                         ResourceLimit(f"{comb(len(pool), size)} subsets exceed the limit {limit}"))
        best, ties = None, []
        for chosen in combinations(pool, size):
            idx = fixed + list(chosen)
            beta = [Fraction(0)] * len(self.h)
            if idx:
                res = linalg.solve([[self.g[a][b] for b in idx] for a in idx],
                                   [self.h[a] for a in idx])
                if isinstance(res, linalg.Inconsistent):
                    raise DomainError("normal equations are inconsistent: G and h are not the "
                                      "statistics of a least-squares problem")
                values = res.solution if isinstance(res, linalg.Unique) else res.particular
                for a, v in zip(idx, values):
                    beta[a] = v
            loss = self.objective(beta)
            if best is None or loss < best.rss:
                best, ties = SubsetFit(tuple(idx), tuple(beta), loss), [tuple(idx)]
            elif loss == best.rss:
                ties.append(tuple(idx))
        return Model(self, "best-subset", params,
                     SubsetFit(best.support, best.beta, best.rss, tuple(ties)))

    def lattice(self, step, bound, exhaustive=False, **options):
        """Coefficients restricted to step * {-bound, ..., bound}:
        ``quantised.coordinate_search`` (a local optimum) or, with
        ``exhaustive``, ``quantised.exhaustive`` (the global one)."""
        search = quantised.exhaustive if exhaustive else quantised.coordinate_search
        params = {"step": Q(step), "bound": bound, "exhaustive": bool(exhaustive)}
        return Model(self, "lattice", params, search(self.g, self.h, self.q, step, bound, **options))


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

    def verify(self):
        """Check the result against the problem again, independently of
        the search that produced it. True means, by family:

          ols, ridge       the linear-system certificate is valid
                           (``certify.verify``)
          ridge-candidate  the stated bound equals r.r / mu^2 for the exact
                           residual, and G + lam P - mu I is positive
                           semidefinite
          lasso, elastic-net  the optimality conditions hold exactly
          best-subset      the coefficients vanish off the support, are
                           stationary on it, and the rss is as stated. That
                           no other support is better is not re-checked.
          lattice          the point is on the lattice and the rss is as
                           stated. Optimality is not re-checked.
        """
        if not self.solved:
            return False
        p, r, par = self.problem, self.result, self.parameters
        if self.family == "ols":
            return bool(verify(LinearSystem(p.g, p.h), r))
        if self.family == "ridge":
            a, rhs = linear.ridge_system(p.g, p.h, par["lam"], par["penalise"])
            return bool(verify(LinearSystem(tuple(map(tuple, a)), tuple(rhs)), r))
        if self.family == "ridge-candidate":
            a, rhs = linear.ridge_system(p.g, p.h, par["lam"], par["penalise"])
            mu = r.eigenvalue_bound
            res = [x - y for x, y in zip(linalg.matvec(a, list(r.beta)), rhs)]
            shifted = [[a[i][j] - (mu if i == j else 0) for j in range(len(a))] for i in range(len(a))]
            return (mu > 0 and tuple(res) == tuple(r.residual)
                    and r.error_bound_squared == linalg.dot(res, res) / (mu * mu)
                    and linalg.psd_decide(shifted).is_psd)
        if self.family in ("lasso", "elastic-net"):
            return not lasso_mod.kkt_check(p.g, p.h, par["lam"], r.beta, par["lam2"], par["free"])
        if self.family == "best-subset":
            grad = p.gradient(r.beta)
            return (all(b == 0 for i, b in enumerate(r.beta) if i not in r.support)
                    and all(grad[i] == 0 for i in r.support) and r.rss == p.objective(r.beta))
        if self.family == "lattice":
            step, bound = par["step"], par["bound"]
            return (all(abs(m) <= bound for m in r.multiples)
                    and tuple(step * m for m in r.multiples) == tuple(r.beta)
                    and r.rss == p.objective(r.beta))
        raise DomainError(f"unknown model family {self.family!r}")
