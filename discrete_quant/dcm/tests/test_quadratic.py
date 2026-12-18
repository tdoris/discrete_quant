"""Compiled quadratic problems (issue 5): every squared-error model family
fitted from G, h, q alone, in parity with the raw data and the solvers."""

import random
import unittest
from fractions import Fraction as F
from itertools import combinations, product

from discrete_quant.dcm.core import Budget, DimensionError, DomainError, ResourceLimit, StrictTypeError
from discrete_quant.dcm.learn import lasso, linear, quantised
from discrete_quant.dcm.learn.linear import CertifiedCandidate
from discrete_quant.dcm.learn.quadratic import Model, QuadraticProblem, SubsetFit
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.stats.schema import INTEGER, Field, Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import INTERCEPT, Gram


def make(seed, n=14, p=3, lo=-6, hi=6):
    rng = random.Random(seed)
    xs = [[rng.randint(lo, hi) for _ in range(p)] for _ in range(n)]
    ys = [rng.randint(-10, 10) for _ in range(n)]
    return xs, ys


def raw_rss(xs, ys, beta, intercept=True):
    rows = [([1] if intercept else []) + list(r) for r in xs]
    return sum((y - sum(F(b) * x for b, x in zip(beta, r))) ** 2 for r, y in zip(rows, ys))


class Compilation(unittest.TestCase):
    def test_objective_equals_the_raw_residual_sum_of_squares(self):
        rng = random.Random(1)
        for intercept in (True, False):
            xs, ys = make(2)
            prob = QuadraticProblem.from_observations(xs, ys, intercept)
            for _ in range(20):
                beta = [F(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(len(prob))]
                self.assertEqual(prob.objective(beta), raw_rss(xs, ys, beta, intercept))
                self.assertEqual(prob.rss(beta), prob.objective(beta))
                step = [F(rng.randint(-3, 3)) for _ in beta]          # gradient: exact directional derivative
                moved = [b + s for b, s in zip(beta, step)]
                self.assertEqual(prob.objective(moved) - prob.objective(beta),
                                 L.dot(prob.gradient(beta), step) + L.quadratic_form(prob.g, step))
        self.assertEqual(prob.objective([0] * len(prob)), sum(y * y for y in ys))

    def test_from_gram_and_from_observations_agree(self):
        xs, ys = make(3)
        g = Gram.of([x + [y] for x, y in zip(xs, ys)])
        for intercept in (True, False):
            a = QuadraticProblem.from_gram(g, 3, [0, 1, 2], intercept)
            b = QuadraticProblem.from_observations(xs, ys, intercept)
            self.assertEqual((a.g, a.h, a.q, a.n, a.terms, a.y_sum, a.intercept),
                             (b.g, b.h, b.q, b.n, b.terms, b.y_sum, b.intercept))
            self.assertEqual(a.tss, g.regression(3, [0, 1, 2], intercept).tss)
        self.assertEqual(a.terms, (0, 1, 2))
        self.assertEqual(QuadraticProblem.from_observations(xs, ys, names=["a", "b", "c"]).terms,
                         (INTERCEPT, "a", "b", "c"))
        merged = QuadraticProblem.from_gram(
            Gram.of([x + [y] for x, y in zip(xs[:5], ys[:5])])
            + Gram.of([x + [y] for x, y in zip(xs[5:], ys[5:])]), 3, [0, 1, 2])
        self.assertEqual(merged, QuadraticProblem.from_gram(g, 3, [0, 1, 2]))

    def test_validation(self):
        xs, ys = make(4)
        g = Gram.of([x + [y] for x, y in zip(xs, ys)])
        for call in (lambda: QuadraticProblem.from_gram(g, 3, [0, 3]), lambda: QuadraticProblem.from_gram(g, 3, [0, 0]),
                     lambda: QuadraticProblem([[1, 2], [3, 4]], [1, 1], 1, 2, ("a", "b")),
                     lambda: QuadraticProblem([[1]], [1], 1, -1, ("a",)),
                     lambda: QuadraticProblem([[1]], [1], 1, 1, ("a",), intercept=True)):
            with self.assertRaises(DomainError):
                call()
        for call in (lambda: QuadraticProblem.from_gram(g, 4, [0]), lambda: QuadraticProblem.from_gram(g, 3, [-1]),
                     lambda: QuadraticProblem([[1]], [1, 2], 1, 1, ("a",)),
                     lambda: QuadraticProblem([[1, 0], [0, 1]], [1, 2], 1, 1, ("a", "a")),
                     lambda: QuadraticProblem.from_observations(xs, ys, names=["a"]),
                     lambda: QuadraticProblem.from_observations(xs, ys).objective([1]),
                     lambda: QuadraticProblem.from_observations(xs, ys).select(["nope"])):
            with self.assertRaises(DimensionError):
                call()
        with self.assertRaises(StrictTypeError):
            QuadraticProblem.from_observations(xs, ys).objective([0.5, 0, 0, 0])
        with self.assertRaises(StrictTypeError):
            QuadraticProblem([[1.0]], [1], 1, 1, ("a",))


class Families(unittest.TestCase):
    def setUp(self):
        self.xs, self.ys = make(5, n=18, p=4)
        self.prob = QuadraticProblem.from_observations(self.xs, self.ys)   # compiled once
        self.g, self.h, self.q = linear.normal_equations(self.xs, self.ys)

    def test_ols_and_ridge_keep_the_solver_result_types(self):
        m = self.prob.ols()
        self.assertIsInstance(m, Model)
        self.assertIsInstance(m.result, L.Unique)
        self.assertEqual(m.result, L.solve(self.g, self.h))
        self.assertEqual(m.result, linear.ols(self.xs, self.ys))          # the raw entry point delegates
        self.assertEqual(m.rss, raw_rss(self.xs, self.ys, m.beta))
        self.assertTrue(m.unique and m.verify())
        self.assertEqual(list(m.coefficients), [INTERCEPT, 0, 1, 2, 3])
        gram_fit = Gram.of([x + [y] for x, y in zip(self.xs, self.ys)]).regression(4, [0, 1, 2, 3])
        self.assertEqual((m.beta, m.rss, m.r_squared), (gram_fit.coefficients, gram_fit.rss, gram_fit.r_squared))
        for lam in (F(1, 3), 2, 0):
            r = self.prob.ridge(lam)
            self.assertEqual(r.result, linear.ridge(self.g, self.h, lam))
            self.assertTrue(r.verify())
            free = self.prob.ridge(lam, penalise_intercept=False)
            self.assertEqual(free.result, linear.ridge(self.g, self.h, lam, [False, True, True, True, True]))
            self.assertTrue(free.verify())
            self.assertLessEqual(m.rss, r.rss)

    def test_rank_deficiency(self):
        xs = [[a, 2 * a, b] for a, b in ((1, 0), (2, 1), (3, 5), (4, 2), (5, 5))]
        ys = [1, 3, 2, 5, 4]
        prob = QuadraticProblem.from_observations(xs, ys)
        m = prob.ols()
        self.assertIsInstance(m.result, L.AffineFamily)
        self.assertFalse(m.unique)
        self.assertTrue(m.verify())
        self.assertEqual(m.rss, raw_rss(xs, ys, m.beta))
        other = [b + 3 * d for b, d in zip(m.beta, m.result.basis[0])]      # another minimiser, same rss
        self.assertEqual(prob.objective(other), m.rss)
        self.assertEqual(m.rss, prob.select([INTERCEPT, 0, 2]).ols().rss)
        self.assertTrue(prob.ridge(1).unique)                                # the penalty restores uniqueness
        sub = prob.best_subset(2)
        self.assertEqual(sub.result.rss, m.rss)
        self.assertEqual(set(sub.result.ties), {(0, 1, 3), (0, 2, 3)})

    def test_lasso_and_elastic_net(self):
        for lam, lam2 in ((2, 0), (F(7, 2), F(1, 2)), (40, 0)):
            for pen in (True, False):
                m = self.prob.elastic_net(lam, lam2, penalise_intercept=pen)
                free = [] if pen else [0]
                ref = lasso.lasso(self.g, self.h, lam, lam2, free)
                self.assertEqual(m.result, ref)
                self.assertIsInstance(m.result, lasso.LassoSolution)
                self.assertTrue(m.verify())
                # the lasso objective is half the rss plus the penalties, less the constant q / 2
                value = (self.prob.objective(m.beta) - self.q) / 2 \
                    + lam * sum(abs(b) for i, b in enumerate(m.beta) if i not in free) \
                    + F(lam2) / 2 * sum(b * b for j, b in enumerate(m.beta) if j not in free)
                self.assertEqual(value, lasso.objective(self.g, self.h, lam, m.beta, lam2, free))
        self.assertEqual(self.prob.lasso(2).result, self.prob.elastic_net(2, 0).result)
        self.assertEqual(self.prob.lasso(2).family, "lasso")
        big = self.prob.lasso(10 ** 6, penalise_intercept=False)
        self.assertEqual(big.beta[1:], (0, 0, 0, 0))
        self.assertEqual(big.beta[0], F(sum(self.ys), len(self.ys)))
        limited = self.prob.lasso(2, budget=Budget(steps=1))
        self.assertIsInstance(limited.result, ResourceLimit)
        self.assertFalse(limited.solved or limited.verify())
        with self.assertRaises(DomainError):
            limited.beta

    def test_best_subset_against_brute_force(self):
        for intercept in (True, False):
            prob = QuadraticProblem.from_observations(self.xs, self.ys, intercept)
            for size in range(0, 5):
                m = prob.best_subset(size)
                self.assertIsInstance(m.result, SubsetFit)
                best = None
                for cols in combinations(range(4), size):
                    sub = [[r[c] for c in cols] for r in self.xs]
                    if size or intercept:
                        res = linear.ols(sub, self.ys, intercept) if size else L.solve(
                            [[len(self.ys)]], [sum(self.ys)])
                        loss = raw_rss(sub, self.ys, res.solution, intercept)
                    else:
                        loss = sum(y * y for y in self.ys)
                    best = loss if best is None else min(best, loss)
                self.assertEqual(m.rss, best)
                self.assertEqual(m.rss, raw_rss(self.xs, self.ys, m.beta, intercept))
                self.assertEqual(len(m.result.support), size + int(intercept))
                self.assertTrue(m.verify())
            self.assertEqual(prob.best_subset(4).rss, prob.ols().rss)
        self.assertIsInstance(self.prob.best_subset(2, limit=3).result, ResourceLimit)
        with self.assertRaises(DomainError):
            self.prob.best_subset(5)

    def test_lattice(self):
        prob = QuadraticProblem.from_observations(self.xs, self.ys, intercept=False).select([0, 1, 2])
        g, h = [list(r) for r in prob.g], list(prob.h)
        full = prob.lattice(F(1, 2), 3, exhaustive=True)
        self.assertEqual(full.result, quantised.exhaustive(g, h, prob.q, F(1, 2), 3))
        self.assertIsInstance(full.result, quantised.LatticeFit)
        brute = min(prob.objective([F(m, 2) for m in ms]) for ms in product(range(-3, 4), repeat=3))
        self.assertEqual(full.rss, brute)
        local = prob.lattice(F(1, 2), 3)
        self.assertEqual(local.result, quantised.coordinate_search(g, h, prob.q, F(1, 2), 3))
        self.assertLessEqual(full.rss, local.rss)
        self.assertLessEqual(prob.ols().rss, full.rss)
        self.assertTrue(full.verify() and local.verify())

    def test_certified_candidate(self):
        lam = F(3, 2)
        exact = self.prob.ridge(lam)
        system, rhs = linear.ridge_system(self.g, self.h, lam)
        cand = linear.float_solve(system, rhs)
        m = self.prob.certify_ridge(lam, cand)
        self.assertIsInstance(m.result, CertifiedCandidate)
        self.assertEqual(m.result, linear.certify_ridge(self.g, self.h, lam, cand))
        self.assertLessEqual(sum((a - b) ** 2 for a, b in zip(m.beta, exact.beta)), m.result.error_bound_squared)
        self.assertTrue(m.verify())
        self.assertGreaterEqual(m.rss, self.prob.ols().rss)
        with self.assertRaises(DomainError):
            self.prob.certify_ridge(lam, cand, penalise_intercept=False)      # needs a proven mu

    def test_verify_rejects_a_tampered_result(self):
        m = self.prob.ols()
        wrong = L.Unique(tuple(b + 1 for b in m.beta), m.result.prime)
        self.assertFalse(Model(self.prob, "ols", {}, wrong).verify())
        las = self.prob.lasso(2)
        bad = lasso.LassoSolution(tuple(b + 1 for b in las.beta), las.result.support, las.result.objective, "x")
        self.assertFalse(Model(self.prob, "lasso", las.parameters, bad).verify())
        sub = self.prob.best_subset(2)
        bad = SubsetFit(sub.result.support, sub.result.beta, sub.result.rss - 1)
        self.assertFalse(Model(self.prob, "best-subset", sub.parameters, bad).verify())
        cert = self.prob.certify_ridge(1, [0, 0, 0, 0, 0])
        bad = CertifiedCandidate(cert.result.beta, cert.result.residual, F(0), False, cert.result.eigenvalue_bound)
        self.assertFalse(Model(self.prob, "ridge-candidate", cert.parameters, bad).verify())
        unknown = Model(self.prob, "spline", {}, m.result).check()      # a failure, not an exception
        self.assertFalse(unknown)
        self.assertIn("unknown model family", unknown.failures[0])


class Metadata(unittest.TestCase):
    def test_schema_terms_and_units_are_carried(self):
        schema = Schema((Field("spy", "return", 10 ** 4), Field("qqq", "return", 10 ** 6),
                         Field("tlt", "return", 10 ** 4)), INTEGER, population="daily")
        rng = random.Random(9)
        rows = [[rng.randint(-90, 90), rng.randint(-9000, 9000), rng.randint(-90, 90)] for _ in range(20)]
        gram = Gram.of(rows, schema)
        prob = QuadraticProblem.from_gram(gram, "tlt", ["spy", "qqq"])
        self.assertEqual((prob.terms, prob.response, prob.schema), ((INTERCEPT, "spy", "qqq"), "tlt", schema))
        m = prob.ols()
        fit = gram.regression("tlt", ["spy", "qqq"])
        self.assertEqual(m.coefficients, dict(zip(fit.terms, fit.coefficients)))
        self.assertEqual(tuple(m.in_units().values()), fit.in_units())
        unit = QuadraticProblem.from_observations(
            [[F(r[0], 10 ** 4), F(r[1], 10 ** 6)] for r in rows], [F(r[2], 10 ** 4) for r in rows])
        self.assertEqual(tuple(m.in_units().values()), unit.ols().beta)
        for model in (prob.ridge(1), prob.lasso(5), prob.best_subset(1), prob.select([INTERCEPT, "qqq"]).ols()):
            self.assertIs(model.problem.schema, schema)
            self.assertEqual(model.problem.response, "tlt")
            self.assertEqual(set(model.in_units()), set(model.problem.terms))
        self.assertEqual(prob.select(["qqq", "spy"]).terms, ("qqq", "spy"))
        self.assertFalse(prob.select(["qqq", "spy"]).intercept)
        with self.assertRaises(SchemaError):
            QuadraticProblem.from_observations([[1], [2]], [1, 3]).ols().in_units()

    def test_compile_once_fit_many(self):
        xs, ys = make(11, n=40, p=5)
        prob = QuadraticProblem.from_observations(xs, ys)
        models = [prob.ols()] + [prob.ridge(lam) for lam in (F(1, 10), 1, 10)] \
            + [prob.lasso(lam, penalise_intercept=False) for lam in (1, 5, 25)] \
            + [prob.best_subset(k) for k in (1, 2, 3)]
        self.assertTrue(all(m.verify() for m in models))
        self.assertEqual([m.rss for m in models], [raw_rss(xs, ys, m.beta) for m in models])
        self.assertEqual(min(m.rss for m in models), models[0].rss)
        ridge = [m.rss for m in models[1:4]]
        self.assertEqual(ridge, sorted(ridge))                       # more penalty, more residual
        subset = [m.rss for m in models[7:]]
        self.assertEqual(subset, sorted(subset, reverse=True))       # more regressors, less residual


if __name__ == "__main__":
    unittest.main()
