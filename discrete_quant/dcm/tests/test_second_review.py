"""Regression tests for the second review (issues 17 to 25), by issue."""

import dataclasses
import pickle
import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm import codec
from discrete_quant.dcm.certify import PsdEvidence, SymmetricMatrix
from discrete_quant.dcm.core import (Budget, DimensionError, DomainError, ResourceLimit,
                                     StrictTypeError)
from discrete_quant.dcm.learn import lasso, linear
from discrete_quant.dcm.learn import quadratic as Q
from discrete_quant.dcm.learn.linear import CertifiedCandidate
from discrete_quant.dcm.learn.quadratic import Model, QuadraticProblem, SubsetFit, unrealisable
from discrete_quant.dcm.learn.quantised import LatticeFit
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.stats import summary as S
from discrete_quant.dcm.stats.schema import Field, Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import INTERCEPT, Gram

XS = [[1, 4], [2, -1], [3, 5], [5, 2], [8, -3], [9, 7]]
YS = [3, 1, 7, 6, 2, 11]


class SinglePassInputs(unittest.TestCase):
    """Issue 20: observations are read once."""

    def test_lists_generators_and_iterators_compile_to_the_same_problem(self):
        for intercept in (True, False):
            ref = QuadraticProblem.from_observations(XS, YS, intercept)
            self.assertEqual((ref.n, ref.y_sum), (6, 30))
            shapes = [
                (iter(XS), iter(YS)),
                ((list(r) for r in XS), (y for y in YS)),
                (map(tuple, XS), tuple(YS)),
                (XS, iter(YS)),
            ]
            for xs, ys in shapes:
                got = QuadraticProblem.from_observations(xs, ys, intercept)
                self.assertEqual(got, ref)
                self.assertEqual(got.tss, ref.tss)
                self.assertEqual(got.ols().result, ref.ols().result)

    def test_the_example_of_the_issue(self):
        p = QuadraticProblem.from_observations([[1], [2], [3]], iter([2, 4, 6]))
        self.assertEqual((p.n, p.y_sum, p.tss), (3, 12, 8))
        self.assertEqual(p.ols().r_squared, 1)

    def test_mismatched_lengths_are_refused_for_iterators_too(self):
        for intercept in (True, False):
            for xs, ys in ((XS, YS[:-1]), (XS[:-1], YS), (XS, [])):
                with self.assertRaises(DimensionError):
                    QuadraticProblem.from_observations(iter(xs), iter(ys), intercept)

    def test_raw_data_entry_points_accept_iterators(self):
        self.assertEqual(linear.ols(iter(XS), iter(YS)), linear.ols(XS, YS))
        self.assertEqual(linear.normal_equations(iter(XS), iter(YS)), linear.normal_equations(XS, YS))


class ElasticNetIntercept(unittest.TestCase):
    """Issue 21: an unpenalised intercept carries neither penalty."""

    def test_intercept_only(self):
        p = QuadraticProblem.from_observations([[], []], [2, 2])
        free = p.elastic_net(1, 2, penalise_intercept=False)
        self.assertEqual(free.beta, (2,))                       # the unpenalised optimum
        self.assertTrue(free.verify())
        # penalised: minimise (2 b^2 - 8 b) / 2 + |b| + b^2, so 4 b - 4 + 1 = 0
        pen = p.elastic_net(1, 2)
        self.assertEqual(pen.beta, (F(3, 4),))
        self.assertTrue(pen.verify())

    def test_without_l1_it_is_ridge_with_the_same_exemption(self):
        p = QuadraticProblem.from_observations(XS, YS)
        for lam2 in (F(1, 3), 2, 7):
            for pen in (True, False):
                net = p.elastic_net(0, lam2, penalise_intercept=pen)
                ridge = p.ridge(lam2, penalise_intercept=pen)
                self.assertEqual(net.beta, ridge.beta)
                # and directly against the normal equations (G + lam2 P) b = h
                a = [list(r) for r in p.g]
                for i in range(len(a)):
                    if pen or i:
                        a[i][i] += F(lam2)
                self.assertEqual(L.matvec(a, list(net.beta)), list(p.h))
                self.assertTrue(net.verify())

    def test_objective_conditions_and_enumeration_agree(self):
        p = QuadraticProblem.from_observations(XS, YS)
        lam, lam2 = F(5, 2), F(3, 4)
        m = p.elastic_net(lam, lam2, penalise_intercept=False)
        ref = lasso.lasso_enumerate(p.g, p.h, lam, lam2, [0])
        self.assertEqual(m.beta, ref.beta)
        self.assertEqual(lasso.kkt_check(p.g, p.h, lam, m.beta, lam2, [0]), [])
        # the objective charges the intercept nothing
        b = m.beta
        by_hand = p.objective(b) / 2 + lam * sum(abs(v) for v in b[1:]) \
            + lam2 / 2 * sum(v * v for v in b[1:])
        self.assertEqual(lasso.objective(p.g, p.h, lam, b, lam2, [0]), by_hand - p.q / 2)
        self.assertEqual(m.result.objective, by_hand - p.q / 2)
        # the gradient of the data term vanishes on the intercept: no shrinkage there
        self.assertEqual(p.gradient(b)[0], 0)
        # the solution that also shrinks the intercept is a different one and fails here
        shrunk = lasso.lasso(p.g, p.h, lam, lam2).beta
        self.assertNotEqual(shrunk, b)
        self.assertNotEqual(lasso.kkt_check(p.g, p.h, lam, shrunk, lam2, [0]), [])

    def test_free_indices_are_validated(self):
        p = QuadraticProblem.from_observations(XS, YS)
        for free in ([3], [-1], ["a"], [True]):
            with self.assertRaises(DimensionError):
                lasso.lasso(p.g, p.h, 1, 1, free)


def bare(prob, **changes):
    """The same numbers as a problem built from bare matrices (no evidence)."""
    values = dict(g=prob.g, h=prob.h, q=prob.q, n=prob.n, terms=prob.terms, response=prob.response,
                  y_sum=prob.y_sum, schema=prob.schema, intercept=prob.intercept)
    values.update(changes)
    return QuadraticProblem(**values)


def too_small(prob):
    """A q below h^t G^+ h and still positive: no data has it with this G and h."""
    q = prob.q - prob.ols().rss - 1
    assert q > 0
    return q


FITS = {
    "ols": lambda p: p.ols(),
    "ridge": lambda p: p.ridge(1),
    "lasso": lambda p: p.lasso(1),
    "elastic-net": lambda p: p.elastic_net(1, 1),
    "best-subset": lambda p: p.best_subset(1),
    "lattice": lambda p: p.lattice(1, 2),
    "lattice-exhaustive": lambda p: p.lattice(1, 1, exhaustive=True),
    "ridge-candidate": lambda p: p.certify_ridge(1, [0] * len(p)),
}


class SquaredErrorValidity(unittest.TestCase):
    """Issue 17: only a squared-error problem is fitted or verified."""

    def refused(self, problem, fragment):
        for name, fit in FITS.items():
            with self.assertRaises(DomainError, msg=name) as caught:
                fit(problem)
            self.assertIn(fragment, str(caught.exception), name)
        with self.assertRaises(DomainError):
            problem.establish_psd()

    def test_the_example_of_the_issue(self):
        p = QuadraticProblem([[-1]], [0], 0, 1, ("x",))          # objective -b^2: no minimum
        self.refused(p, "not positive semidefinite")
        # the old result, assembled by hand: b = 0 solves G b = h and is a maximum
        forged = Model(p, "ols", {}, L.solve(p.g, p.h))
        self.assertFalse(forged.verify())
        self.assertEqual(forged.check().established, ())

    def test_direct_construction(self):
        good = QuadraticProblem.from_observations(XS, YS)
        p = len(good)
        cases = {
            "not positive semidefinite": [
                bare(good, q=too_small(good)),                      # q below h^t G^+ h
                bare(good, g=tuple(tuple(-v for v in r) for r in good.g), intercept=False,
                     terms=("a", "b", "c"), y_sum=None),
                QuadraticProblem([[1, 0], [0, 0]], [0, 1], 5, 3, ("a", "b")),   # h outside range(G)
                QuadraticProblem([[1, 2], [2, 1]], [0, 0], 1, 5, ("a", "b")),   # G indefinite
            ],
            "not all zero": [
                bare(good, n=0, intercept=False, terms=("a", "b", "c"), y_sum=None),
                QuadraticProblem([[0]], [0], 3, 0, ("a",)),
                QuadraticProblem([[0]], [0], 0, 0, ("a",), y_sum=2),
            ],
            "observation count": [bare(good, n=good.n + 1), bare(good, n=good.n - 1)],
            "sum of the response": [bare(good, y_sum=good.y_sum + 1)],
            "is negative": [QuadraticProblem([[1]], [0], -1, 3, ("a",))],
            "too large": [QuadraticProblem([[4]], [2], 2, 2, ("a",), y_sum=3)],   # 9 > 2 * 2
            "more than the": [
                QuadraticProblem([[1, 0], [0, 1]], [0, 0], 1, 2, ("a", "b")),     # rank 3, n = 2
                bare(good, n=p, intercept=False, terms=("a", "b", "c"), y_sum=None),   # rank 4, n = 3
            ],
        }
        for fragment, problems in cases.items():
            for problem in problems:
                self.assertIs(problem.evidence, PsdEvidence.NONE)
                self.refused(problem, fragment)

    def test_the_empty_problem_is_valid(self):
        empty = QuadraticProblem([[0, 0], [0, 0]], [0, 0], 0, 0, ("a", "b"), y_sum=0)
        self.assertIs(empty.establish_psd().evidence, PsdEvidence.VERIFIED)
        self.assertTrue(empty.ols().verify())
        self.assertFalse(empty.ols().unique)

    def test_valid_bare_problems_fit_as_before_and_are_decided_once(self):
        good = QuadraticProblem.from_observations(XS, YS)
        plain = bare(good)
        self.assertIs(plain.evidence, PsdEvidence.NONE)
        for name, fit in FITS.items():
            a, b = fit(good), fit(plain)
            self.assertEqual(a.result, b.result, name)
            self.assertIs(a.problem, good)                       # evidence held: nothing decided
            self.assertIs(b.problem.evidence, PsdEvidence.VERIFIED)
            self.assertIs(fit(b.problem).problem, b.problem)     # and not decided again
            self.assertTrue(a.verify() and b.verify(), name)

    def test_untrusted_gram(self):
        rows = [x + [y] for x, y in zip(XS, YS)]
        g = Gram.of(rows)
        ok = Gram.untrusted(g.n, g.sums, g.cross)
        fit = QuadraticProblem.from_gram(ok, 2, [0, 1]).ols()
        self.assertEqual(fit.result, QuadraticProblem.from_gram(g, 2, [0, 1]).ols().result)
        self.assertIs(fit.problem.evidence, PsdEvidence.VERIFIED)
        cross = [list(r) for r in g.cross]
        cross[2][2] -= QuadraticProblem.from_gram(g, 2, [0, 1]).ols().rss + 1
        self.refused(QuadraticProblem.from_gram(Gram.untrusted(g.n, g.sums, cross), 2, [0, 1]),
                     "not positive semidefinite")
        self.refused(QuadraticProblem.from_gram(Gram.untrusted(2, g.sums, g.cross), 2, [0, 1]),
                     "too large")                                # 30^2 > 2 * 220
        self.refused(QuadraticProblem.from_gram(Gram.untrusted(0, g.sums, g.cross), 2, [0, 1], False),
                     "not all zero")

    def test_selection(self):
        good = QuadraticProblem.from_observations(XS, YS)
        self.assertIs(good.select([INTERCEPT, 1]).evidence, PsdEvidence.CONSTRUCTED)
        bad = bare(good, q=too_small(good))
        for terms in ([INTERCEPT, 0, 1], [1, INTERCEPT, 0]):
            sub = bad.select(terms)
            self.assertIs(sub.evidence, PsdEvidence.NONE)
            self.refused(sub, "not positive semidefinite")
        # a selection can be valid where the whole is not: it is judged on its own numbers
        partly = QuadraticProblem([[1, 0], [0, -1]], [0, 0], 1, 3, ("a", "b"))
        self.refused(partly, "not positive semidefinite")
        self.assertTrue(partly.select(["a"]).ols().verify())

    def test_codec(self):
        good = QuadraticProblem.from_observations(XS, YS)
        for bad in (bare(good, q=too_small(good)), bare(good, n=good.n + 1),
                    bare(good, y_sum=good.y_sum + 1),
                    QuadraticProblem([[0]], [0], 3, 0, ("a",)),
                    QuadraticProblem([[1, 0], [0, 1]], [0, 0], 1, 2, ("a", "b"))):
            data = codec.dumps(bad)                              # writing claims nothing
            with self.assertRaises(codec.CodecError):
                codec.loads(data)
            loaded = codec.loads(data, verify=False)
            self.assertEqual(loaded, bad)
            self.assertIs(loaded.evidence, PsdEvidence.NONE)
            with self.assertRaises(DomainError):                 # and it still cannot be fitted
                loaded.ols()
        back = codec.loads(codec.dumps(good))
        self.assertIs(back.evidence, PsdEvidence.VERIFIED)
        self.assertEqual(back.ols().result, good.ols().result)

    def test_resource_limits_are_results_not_decisions(self):
        plain = bare(QuadraticProblem.from_observations(XS, YS))
        stopped = plain.ols(Budget(steps=1))
        self.assertIsInstance(stopped.result, ResourceLimit)
        self.assertFalse(stopped.solved)
        self.assertFalse(stopped.verify())
        self.assertIs(stopped.problem.evidence, PsdEvidence.NONE)
        self.assertIsInstance(plain.lasso(1, budget=Budget(steps=1)).result, ResourceLimit)
        self.assertIsInstance(plain.establish_psd(Budget(bits=2)), ResourceLimit)
        self.assertTrue(plain.ols(Budget(steps=10 ** 6)).verify())
        # an invalid problem is refused, not reported as a limit, when the budget suffices
        with self.assertRaises(DomainError):
            QuadraticProblem([[-1]], [0], 0, 1, ("x",)).ols(Budget(steps=100))

    def test_necessary_is_not_sufficient(self):
        # passes every condition; one observation with x^2 = 2 is not rational
        p = QuadraticProblem([[2]], [0], 0, 1, ("x",))
        self.assertEqual(unrealisable(p.g, p.h, p.q, p.n), None)
        self.assertIn("necessary", " ".join(p.ols().check().hypotheses))


class VerificationStrength(unittest.TestCase):
    """Issue 22: what a check establishes, and forged results."""

    def setUp(self):
        self.p = QuadraticProblem.from_observations(XS, YS)
        self.np = QuadraticProblem.from_observations(XS, YS, intercept=False)

    def test_what_each_family_establishes(self):
        p = self.p
        expected = {
            "ols": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.STATIONARY, Q.GLOBAL_OPTIMUM, Q.UNIQUE},
            "ridge": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.STATIONARY, Q.GLOBAL_OPTIMUM, Q.UNIQUE},
            "lasso": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.STATIONARY, Q.GLOBAL_OPTIMUM},
            "elastic-net": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.STATIONARY, Q.GLOBAL_OPTIMUM},
            "best-subset": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.STATIONARY},
            "lattice": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.LOCAL_OPTIMUM},
            "lattice-exhaustive": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.LOCAL_OPTIMUM},
            "ridge-candidate": {Q.PROBLEM, Q.FEASIBLE, Q.OBJECTIVE, Q.ERROR_BOUND},
        }
        for name, fit in FITS.items():
            v = fit(p).check()
            self.assertTrue(v, name)
            self.assertEqual(set(v.established), expected[name], name)
            self.assertTrue(v.hypotheses)
            self.assertEqual(v.failures, ())
            self.assertTrue(v.has(*expected[name]))
        with self.assertRaises(DomainError):
            v.has("optimal")
        # enumerating again establishes the rest
        for name in ("best-subset", "lattice-exhaustive"):
            v = FITS[name](p).check()
            self.assertEqual([x for x, _ in v.unestablished], [Q.GLOBAL_OPTIMUM, Q.TIES])
            self.assertFalse(v.has(Q.GLOBAL_OPTIMUM))
            again = FITS[name](p).check(exhaustive=True)
            self.assertTrue(again.has(Q.GLOBAL_OPTIMUM, Q.TIES), name)
            self.assertEqual(again.unestablished, ())
            limited = FITS[name](p).check(exhaustive=True, limit=1)
            self.assertTrue(limited)
            self.assertIn("exceed the limit", limited.unestablished[0][1])
        # a coordinate search does not say it is global, so nothing is left open
        self.assertEqual(FITS["lattice"](p).check(exhaustive=True).unestablished, ())

    def test_collinear_least_squares_is_optimal_and_not_unique(self):
        xs = [[1, 2], [2, 4], [3, 6], [5, 10]]
        m = QuadraticProblem.from_observations(xs, [1, 2, 2, 4]).ols()
        v = m.check()
        self.assertTrue(v.has(Q.GLOBAL_OPTIMUM))
        self.assertFalse(v.has(Q.UNIQUE))
        exact = self.p.certify_ridge(2, self.p.ridge(2).beta).check()
        self.assertTrue(exact.has(Q.ERROR_BOUND, Q.GLOBAL_OPTIMUM, Q.UNIQUE))

    def test_forged_best_subset(self):
        p, np_ = self.p, self.np
        zero = (F(0),) * len(np_)
        # the forgery of the issue: an empty support for a request of size 1, with rss = q
        forged = Model(np_, "best-subset", {"size": 1}, SubsetFit((), zero, np_.q))
        self.assertFalse(forged.verify())
        self.assertIn("not 1 distinct regressors", forged.check().failures[0])
        real = p.best_subset(1)
        beta0, rss0 = p._restricted((0,))
        cases = {
            "without the intercept": SubsetFit((1,), *p._restricted((1,))),
            "too few": SubsetFit((0,), beta0, rss0),
            "too many": SubsetFit((0, 1, 2), *p._restricted((0, 1, 2))),
            "repeated": SubsetFit((0, 1, 1), real.result.beta, real.result.rss),
            "out of range": SubsetFit((0, 7), real.result.beta, real.result.rss),
            "a bool index": SubsetFit((0, True), real.result.beta, real.result.rss),
            "a list": SubsetFit([0, 1], *p._restricted((0, 1))),
            "short beta": SubsetFit(real.result.support, real.result.beta[:2], real.result.rss),
            "float beta": SubsetFit(real.result.support, tuple(float(b) for b in real.result.beta),
                                    real.result.rss),
            "not least squares": SubsetFit(real.result.support,
                                           tuple(b + 1 if b else b for b in real.result.beta),
                                           real.result.rss),
            "off the support": SubsetFit((0, 1), p.ols().beta, p.ols().rss),
            "a false tie": SubsetFit(real.result.support, real.result.beta, real.result.rss,
                                     ((0, 1), (0, 2))),
            "ties without itself": SubsetFit(real.result.support, real.result.beta, real.result.rss,
                                             ((0, 3 - real.result.support[1]),)),
            "a malformed tie": SubsetFit(real.result.support, real.result.beta, real.result.rss,
                                         (real.result.support, (0,))),
        }
        for name, result in cases.items():
            v = Model(p, "best-subset", {"size": 1}, result).check()
            self.assertFalse(v, name)
            self.assertEqual(v.established, (), name)
        for size in (-1, 3, True, "1", None):
            self.assertFalse(Model(p, "best-subset", {"size": size}, real.result).verify())
        self.assertFalse(Model(p, "best-subset", {}, real.result).verify())
        # feasible, stationary on its support, and not the best: only enumeration can tell
        worse = max(((0, 1), (0, 2)), key=lambda s: p._restricted(s)[1])
        self.assertNotEqual(set(worse), set(real.result.support))
        suboptimal = Model(p, "best-subset", {"size": 1}, SubsetFit(worse, *p._restricted(worse)))
        v = suboptimal.check()
        self.assertTrue(v)                                       # nothing checked was wrong
        self.assertFalse(v.has(Q.GLOBAL_OPTIMUM))                # and optimality is not claimed
        self.assertEqual(v.unestablished[0][0], Q.GLOBAL_OPTIMUM)
        again = suboptimal.check(exhaustive=True)
        self.assertFalse(again)
        self.assertIn("smaller rss", again.failures[0])
        self.assertFalse(suboptimal.verify(exhaustive=True))

    def test_ties_are_validated(self):
        xs = [[1, 1], [2, 2], [3, 3], [4, 5]]                    # nearly equal columns
        tied = QuadraticProblem.from_observations([[1, 1], [2, 2], [3, 3]], [1, 2, 4], False)
        m = tied.best_subset(1)
        self.assertEqual(set(m.result.ties), {(0,), (1,)})
        self.assertTrue(m.check(exhaustive=True).has(Q.GLOBAL_OPTIMUM, Q.TIES))
        missing = SubsetFit(m.result.support, m.result.beta, m.result.rss, (m.result.support,))
        v = Model(tied, "best-subset", {"size": 1}, missing).check()
        self.assertTrue(v)                                       # each listed tie is genuine
        self.assertFalse(Model(tied, "best-subset", {"size": 1}, missing).check(exhaustive=True))
        del xs

    def test_forged_lattice(self):
        p = self.np
        real = p.lattice(F(1, 2), 4, exhaustive=True)
        r = real.result
        params = real.parameters
        self.assertTrue(real.check(exhaustive=True).has(Q.GLOBAL_OPTIMUM, Q.TIES, Q.LOCAL_OPTIMUM))
        half = tuple(F(v) + F(1, 2) for v in r.multiples)        # fractional multiples
        beta = tuple(params["step"] * v for v in half)
        cases = {
            "fractional multiples": LatticeFit(half, beta, p.objective(beta), True),
            "integral fractions": LatticeFit(tuple(F(v) for v in r.multiples), r.beta, r.rss, True),
            "bool multiples": LatticeFit((True, False), (F(1, 2), F(0)),
                                         p.objective([F(1, 2), 0]), True),
            "outside the bound": LatticeFit((5, 0), (F(5, 2), F(0)), p.objective([F(5, 2), 0]), True),
            "wrong dimension": LatticeFit(r.multiples[:1], r.beta[:1], r.rss, True),
            "beta not step * m": LatticeFit(r.multiples, tuple(b + 1 for b in r.beta), r.rss, True),
            "wrong rss": LatticeFit(r.multiples, r.beta, r.rss - 1, True),
            "flag disagrees": LatticeFit(r.multiples, r.beta, r.rss, False),
            "a false tie": LatticeFit(r.multiples, r.beta, r.rss, True, (r.multiples, (4, 4))),
            "a fractional tie": LatticeFit(r.multiples, r.beta, r.rss, True, (r.multiples, half)),
            "a list": LatticeFit(list(r.multiples), r.beta, r.rss, True),
        }
        for name, result in cases.items():
            v = Model(p, "lattice", params, result).check()
            self.assertFalse(v, name)
            self.assertEqual(v.established, (), name)
        for bad in ({"step": 0}, {"step": F(-1, 2)}, {"bound": -1}, {"bound": F(4)}, {"bound": True},
                    {"step": "x"}):
            self.assertFalse(Model(p, "lattice", {**params, **bad}, r).verify(), bad)
        # a lattice point that is not even a coordinate-wise optimum
        far = (4, -4)
        beta = tuple(params["step"] * v for v in far)
        v = Model(p, "lattice", params, LatticeFit(far, beta, p.objective(beta), True)).check()
        self.assertFalse(v)
        self.assertIn("coordinate-wise", v.failures[0])
        # a coordinate-wise optimum that claims to be global: found out only by enumeration
        ill = QuadraticProblem([[100, 99], [99, 100]], [201, 199], 500, 5, ("a", "b"))
        local = ill.lattice(1, 6, start=[-6, 6])
        best = ill.lattice(1, 6, exhaustive=True)
        if local.result.rss > best.result.rss:
            claim = LatticeFit(local.result.multiples, local.result.beta, local.result.rss, True)
            forged = Model(ill.establish_psd(), "lattice", best.parameters, claim)
            self.assertTrue(forged.check())
            self.assertFalse(forged.check().has(Q.GLOBAL_OPTIMUM))
            self.assertFalse(forged.check(exhaustive=True))
        else:
            self.fail("the example was meant to have a local optimum that is not global")

    def test_forged_candidates_and_solutions(self):
        p = self.p
        cert = p.certify_ridge(1, [0] * len(p))
        r = cert.result
        cases = {
            "exact flag": CertifiedCandidate(r.beta, r.residual, r.error_bound_squared, True,
                                             r.eigenvalue_bound),
            "bound": CertifiedCandidate(r.beta, r.residual, F(0), False, r.eigenvalue_bound),
            "residual": CertifiedCandidate(r.beta, tuple(0 for _ in r.residual), F(0), True,
                                           r.eigenvalue_bound),
            "mu too large": CertifiedCandidate(r.beta, r.residual,
                                               L.dot(r.residual, r.residual) / 10 ** 12, False,
                                               F(10 ** 6)),
            "mu not positive": CertifiedCandidate(r.beta, r.residual, r.error_bound_squared, False,
                                                  F(0)),
            "length": CertifiedCandidate(r.beta[:1], r.residual, r.error_bound_squared, False,
                                         r.eigenvalue_bound),
        }
        for name, result in cases.items():
            self.assertFalse(Model(p, "ridge-candidate", cert.parameters, result).verify(), name)
        las = p.lasso(2)
        s = las.result
        for name, result in {
            "support": lasso.LassoSolution(s.beta, (), s.objective, s.method),
            "objective": lasso.LassoSolution(s.beta, s.support, s.objective - 1, s.method),
            "length": lasso.LassoSolution(s.beta[:1], s.support, s.objective, s.method),
        }.items():
            self.assertFalse(Model(p, "lasso", las.parameters, result).verify(), name)
        for params in ({"lam": -1, "lam2": 0, "free": ()}, {"lam": 2, "lam2": 0, "free": (9,)},
                       {"lam": 2}, {}):
            self.assertFalse(Model(p, "lasso", params, s).verify(), params)
        ols = p.ols()
        for family, params, result in (
                ("ols", {}, L.Inconsistent((F(1),) * len(p))),
                ("ols", {}, s),
                ("ridge", {"lam": -1, "penalise": (True,) * len(p)}, ols.result),
                ("ridge", {"lam": 1}, ols.result),
                ("ridge", {"lam": 1, "penalise": (True,) * len(p)}, ols.result),
                ("best-subset", {"size": 1}, ols.result),
                ("lattice", {"step": 1, "bound": 1, "exhaustive": False}, ols.result),
                (None, {}, ols.result)):
            v = Model(p, family, params, result).check()
            self.assertFalse(v, family)
            self.assertTrue(v.failures)
        self.assertFalse(Model(None, "ols", {}, ols.result).verify())


class AffineLineage(unittest.TestCase):
    """Issue 19: a transformed schema records the map that produced it."""

    ROWS = [[1, 2, 5], [3, 4, 6], [7, 1, 2], [2, 9, 4], [5, 5, 5], [0, 3, 8]]
    SOURCE = Schema((Field("a", "USD", 100), Field("b", "USD", 100), Field("y", "USD", 100)),
                    "integer", "closes-v1", population="daily bars")

    def block(self, lo, hi, schema=None):
        return Gram.of(self.ROWS[lo:hi], schema or self.SOURCE)

    def test_the_example_of_the_issue(self):
        g = Gram.of([[1, 2], [3, 4]], Schema(("a", "b")))
        u = g.transform([{"a": 1, "b": -1}], fields=["spread"])
        v = g.transform([{"a": 1, "b": 1}], fields=["spread"])
        self.assertEqual(u.schema.names, v.schema.names)         # the caller's name says nothing
        self.assertNotEqual(u.schema, v.schema)
        with self.assertRaises(SchemaError) as caught:
            u + v
        self.assertIn("derived differently", str(caught.exception))

    def test_identical_maps_of_compatible_partitions_merge(self):
        spec = dict(columns=[{"a": 1, "b": -1}, {"y": 1}], offsets=[F(1, 2), 0],
                    fields=[Field("spread", "USD", 100), Field("y", "USD", 100)])
        left, right, whole = (self.block(0, 3).transform(**spec), self.block(3, 6).transform(**spec),
                              self.block(0, 6).transform(**spec))
        self.assertEqual(left.schema, right.schema)
        self.assertEqual(left + right, whole)
        self.assertEqual(whole, Gram.of([[r[0] - r[1] + F(1, 2), r[2]] for r in self.ROWS],
                                        whole.schema))
        # the same map written three ways is one lineage: dict, dense vector, other numerals
        dense = self.block(0, 3).transform([[1, -1, 0], [0, 0, 1]], ["1/2", "0"], spec["fields"])
        split = self.block(0, 3).transform([{"b": -1, "a": F(2, 2)}, {"y": "1"}], [F(2, 4), 0],
                                           spec["fields"])
        self.assertEqual(dense.schema, left.schema)
        self.assertEqual(split.schema, left.schema)
        self.assertEqual(dense, left)

    def test_any_difference_in_the_map_or_its_source_separates(self):
        fields = [Field("spread", "USD", 100)]
        base = self.block(0, 3).transform([{"a": 1, "b": -1}], [0], fields)
        other_source = Schema(self.SOURCE.fields, "integer", "closes-v2", population="daily bars")
        rescaled = self.block(3, 6).rescale({"a": 1000})
        renamed = Schema((Field("a", "USD", 100), Field("c", "USD", 100), Field("y", "USD", 100)),
                         "integer", "closes-v1", population="daily bars")
        variants = {
            "coefficient": self.block(3, 6).transform([{"a": 1, "b": 1}], [0], fields),
            "scaled coefficient": self.block(3, 6).transform([{"a": 2, "b": -2}], [0], fields),
            "offset": self.block(3, 6).transform([{"a": 1, "b": -1}], [1], fields),
            "column": self.block(3, 6).transform([{"a": 1, "y": -1}], [0], fields),
            "source encoding": self.block(3, 6, other_source).transform([{"a": 1, "b": -1}], [0], fields),
            "source scale": rescaled.transform([{"a": 1, "b": -1}], [0], fields),
            "source name": self.block(3, 6, renamed).transform([{"a": 1, "c": -1}], [0], fields),
            "untransformed": self.block(3, 6).select(["a"]).reinterpret(
                Schema(tuple(fields), "integer", "closes-v1", population="daily bars")),
        }
        lineages = {base.schema.lineage}
        for name, other in variants.items():
            with self.assertRaises(SchemaError, msg=name):
                base + other
            lineages.add(other.schema.lineage)
        self.assertEqual(len(lineages), len(variants) + 1)
        # a different missing-data policy is carried by the schema itself, as before
        self.assertEqual(base.schema.population, "daily bars")

    def test_selection_rescaling_and_the_domain_keep_the_lineage(self):
        fields = [Field("spread", "USD", 100), Field("y", "USD", 100)]
        spec = dict(columns=[{"a": 1, "b": -1}, {"y": 1}], fields=fields)
        left, right = self.block(0, 3).transform(**spec), self.block(3, 6).transform(**spec)
        lineage = left.schema.lineage
        self.assertTrue(lineage.startswith("affine-v1:") and len(lineage) == 10 + 64)
        self.assertEqual(left.schema.domain, "integer")
        for change in (lambda g: g.select(["y", "spread"]), lambda g: g.select(["spread"]),
                       lambda g: g.rescale({"spread": 1000}), lambda g: g.as_rational()):
            a, b = change(left), change(right)
            self.assertEqual(a.schema.lineage, lineage)
            self.assertEqual((a + b).n, 6)
        self.assertEqual(self.block(0, 3).select(["a"]).schema.lineage, "")
        # the domain is not part of the source's identity
        self.assertEqual(self.block(0, 3).as_rational().transform(**spec).schema,
                         left.as_rational().schema)
        # but a selection of the transformed columns is not a selection of the source's
        with self.assertRaises(SchemaError):
            left.select(["y"]) + self.block(3, 6).select(["y"])

    def test_composition(self):
        f1 = [Field("s", "USD", 100), Field("y", "USD", 100)]
        f2 = [Field("t", "USD", 100)]
        step1 = dict(columns=[{"a": 1, "b": -1}, {"y": 1}], fields=f1)
        step2 = dict(columns=[{"s": 2, "y": 1}], offsets=[3], fields=f2)
        left = self.block(0, 3).transform(**step1).transform(**step2)
        right = self.block(3, 6).transform(**step1).transform(**step2)
        self.assertEqual(left.schema, right.schema)              # the same sequence of maps
        whole = left + right
        direct = self.block(0, 6).transform([{"a": 2, "b": -2, "y": 1}], [3], f2)
        self.assertEqual((whole.n, whole.sums, whole.cross), (direct.n, direct.sums, direct.cross))
        self.assertNotEqual(whole.schema.lineage, direct.schema.lineage)   # conservative
        with self.assertRaises(SchemaError):
            whole + direct
        # the caller may assert they are the same columns; nothing checks that
        self.assertEqual(whole.reinterpret(direct.schema), direct)
        self.assertEqual((whole.reinterpret(direct.schema) + direct).n, 12)
        other_first = self.block(3, 6).transform([{"a": 1, "b": 1}, {"y": 1}], fields=f1)
        with self.assertRaises(SchemaError):
            left + other_first.transform(**step2)                # the difference is inherited

    def test_centring(self):
        a, b = self.block(0, 3), self.block(3, 6)
        ca, cb = a.centre(), b.centre()
        self.assertEqual(ca.schema.fields, self.SOURCE.fields)
        self.assertEqual(ca.schema.encoding, "closes-v1")
        with self.assertRaises(SchemaError):
            ca + cb                                              # different means: different offsets
        with self.assertRaises(SchemaError):
            ca + a
        means = [a.mean(i) for i in range(3)]
        same = a.transform([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [-m for m in means], self.SOURCE.fields)
        self.assertEqual(same, ca)                               # centring is that affine map
        shifted_b = b.transform([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [-m for m in means],
                                self.SOURCE.fields)
        self.assertEqual((ca + shifted_b).n, 6)                  # the same shift merges

    def test_serialisation_keeps_the_lineage(self):
        fields = [Field("spread", "USD", 100)]
        u = self.block(0, 6).transform([{"a": 1, "b": -1}], fields=fields)
        v = self.block(0, 6).transform([{"a": 1, "b": 1}], fields=fields)
        for g in (u, v):
            self.assertEqual(Schema.from_dict(g.schema.to_dict()), g.schema)
            back = codec.loads(codec.dumps(g))
            self.assertEqual(back, g)
            self.assertEqual(back.schema.lineage, g.schema.lineage)
            self.assertEqual(pickle.loads(pickle.dumps(g.schema)), g.schema)
        self.assertNotEqual(u.schema.digest(), v.schema.digest())
        self.assertNotEqual(codec.dumps(u.schema), codec.dumps(v.schema))
        with self.assertRaises(SchemaError):
            codec.loads(codec.dumps(u)) + codec.loads(codec.dumps(v))
        # a schema pickled before the field existed loads as measured columns
        old = Schema.__new__(Schema)
        state = dict(self.SOURCE.__dict__)
        del state["lineage"]
        state["version"] = 1
        old.__setstate__(state)
        self.assertEqual(old, self.SOURCE)
        # a problem compiled from transformed statistics carries the schema, lineage included
        fit = QuadraticProblem.from_gram(
            self.block(0, 6).transform([{"a": 1, "b": -1}, {"y": 1}],
                                       fields=[Field("spread", "USD", 100), Field("y", "USD", 100)]),
            "y", ["spread"])
        self.assertTrue(fit.schema.lineage)
        self.assertEqual(codec.loads(codec.dumps(fit)).schema, fit.schema)

    def test_schema_affine_is_validated(self):
        s = self.SOURCE
        for call in (lambda: s.affine([], [], []), lambda: s.affine([[1, 0]], [0], ["x"]),
                     lambda: s.affine([[1, 0, 0]], [0, 0], ["x"]),
                     lambda: s.affine([[1, 0, 0]], [0], ["x", "z"])):
            with self.assertRaises(DimensionError):
                call()
        self.assertEqual(s.affine([[1, 0, 0]], [0], ["x"]).domain, "integer")
        self.assertEqual(s.affine([[F(1, 2), 0, 0]], [0], ["x"]).domain, "rational")
        self.assertEqual(s.affine([[1, 0, 0]], [F(1, 2)], ["x"]).domain, "rational")
        self.assertIn("derived differently", " ".join(
            s.affine([[1, 0, 0]], [0], ["x"]).differences(s.affine([[1, 0, 0]], [1], ["x"]))))

    def test_reinterpret(self):
        g = self.block(0, 3)
        other = Schema(("p", "q", "r"), "integer")
        moved = g.reinterpret(other)
        self.assertEqual((moved.n, moved.sums, moved.cross, moved.evidence),
                         (g.n, g.sums, g.cross, g.evidence))
        self.assertEqual(moved.schema, other)
        self.assertEqual(Gram.of(self.ROWS[:3]).reinterpret(other), moved)    # no schema: declare
        with self.assertRaises(DimensionError):
            g.reinterpret(Schema(("p", "q")))
        with self.assertRaises(SchemaError):
            g.transform([{"a": F(1, 2)}], fields=["h"]).reinterpret(Schema(("h",), "integer"))
        with self.assertRaises(StrictTypeError):
            g.reinterpret("p,q,r")


class CodecSymmetry(unittest.TestCase):
    """Issue 25: an asymmetric matrix is refused, not written by halves."""

    def test_the_example_of_the_issue(self):
        g = Gram.untrusted(3, [0, 0], [[1, 0], [9, 1]])
        for write in (codec.dumps, codec.digest):
            with self.assertRaises(codec.CodecError) as caught:
                write(g)
            self.assertIn("not symmetric", str(caught.exception))
        # the object it used to be mistaken for is a different one
        mirror = Gram.untrusted(3, [0, 0], [[1, 0], [0, 1]])
        self.assertNotEqual(g, mirror)
        self.assertEqual(codec.loads(codec.dumps(mirror), verify=False), mirror)

    def test_every_upper_triangle_encoder_refuses(self):
        good = Gram.of([[1, 2], [3, 5], [4, 4]])
        for cross in ([[1, 2], [3, 4]], [[1, F(1, 2)], [F(1, 3), 1]], [[0, 1], [-1, 0]]):
            with self.assertRaises(codec.CodecError):
                codec.dumps(Gram.untrusted(2, [0, 0], cross))
        # state written behind the interface, which is outside the contract, is still not encoded
        tampered = Gram.of([[1, 2], [3, 5], [4, 4]])
        tampered._cross[1][0] += 1
        tampered._view = None
        with self.assertRaises(codec.CodecError):
            codec.dumps(tampered)
        ragged = Gram.of([[1, 2], [3, 5], [4, 4]])
        ragged._cross[1] = [1]
        ragged._view = None
        with self.assertRaises(codec.CodecError):
            codec.dumps(ragged)
        problem = QuadraticProblem.from_gram(good, 1, [0])
        object.__setattr__(problem, "g", ((3, 8), (9, 26)))
        with self.assertRaises(codec.CodecError):
            codec.dumps(problem)
        for m in (((1, 2), (3, 4)), ((1, 2),), ((1, 2), (2,))):
            with self.assertRaises(codec.CodecError):
                codec.dumps(SymmetricMatrix(m))
        with self.assertRaises(codec.CodecError):                # inside a claim as well
            codec.dumps(codec.Claim(SymmetricMatrix(((1, 2), (3, 4))), L.psd_check([[1, 0], [0, 1]])))

    def test_round_trips_preserve_equality(self):
        rng = random.Random(25)
        for _ in range(40):
            k = rng.randint(1, 4)
            cross = [[0] * k for _ in range(k)]
            for i in range(k):
                for j in range(i, k):
                    cross[i][j] = cross[j][i] = F(rng.randint(-9, 9), rng.randint(1, 3))
            g = Gram.untrusted(rng.randint(-2, 5), [F(rng.randint(-9, 9), rng.randint(1, 2))
                                                    for _ in range(k)], cross)
            data = codec.dumps(g)                                # symmetric: has an encoding
            back = codec.loads(data, verify=False)               # whether or not it describes data
            self.assertEqual(back, g)
            self.assertEqual(codec.dumps(back), data)
        # distinct objects never share bytes: flip one off-diagonal pair
        a = Gram.untrusted(3, [0, 0], [[1, 2], [2, 1]])
        b = Gram.untrusted(3, [0, 0], [[1, 3], [3, 1]])
        self.assertNotEqual(codec.digest(a), codec.digest(b))

    def test_a_symmetric_untrusted_gram_is_written_without_being_verified(self):
        indefinite = Gram.untrusted(3, [0, 0], [[1, 2], [2, 1]])
        data = codec.dumps(indefinite)                           # structural checks only
        with self.assertRaises(codec.CodecError):
            codec.loads(data)                                    # verified on the way in
        self.assertEqual(codec.loads(data, verify=False), indefinite)


class LawChecker(unittest.TestCase):
    """Issue 24: the checker detects one-sided refusals and wrong ordered removal."""

    @staticmethod
    def counting(answer, direct):
        return S.Summary("count", "x", lambda: 0, lambda x: 1, lambda a, b: a + b,
                         {"mean_count": S.Query(answer, direct)})

    @staticmethod
    def refuse(*_):
        raise DomainError("no answer")

    def test_a_refusal_on_one_side_only_is_a_violation_in_either_direction(self):
        def direct(data):                                        # the data has no answer when empty
            if not data:
                raise DomainError("empty")
            return len(data)

        def honest(state):
            if state == 0:
                raise DomainError("empty")
            return state

        self.assertEqual(S.check_laws(self.counting(honest, direct), [[], [1, 2]]), [])
        # the state invents a value where the oracle refuses: this used to pass
        invents = S.check_laws(self.counting(lambda s: s, direct), [[], [1, 2]])
        self.assertEqual([v.law for v in invents], ["L5 preservation"])
        self.assertIn("answered 0 where the data has no answer", invents[0].detail)
        # the state refuses a question the data answers
        refuses = S.check_laws(self.counting(self.refuse, direct), [[1, 2]])
        self.assertEqual([v.law for v in refuses], ["L5 preservation"])
        self.assertIn("refused", refuses[0].detail)
        # both refuse: agreement, whatever the classes of the two errors
        def other_error(state):
            raise S.UnsupportedQuery("not here")
        self.assertEqual(S.check_laws(self.counting(other_error, self.refuse), [[], [1]]), [])
        # an exception that is not a DcmError is a defect, and is not swallowed
        with self.assertRaises(ZeroDivisionError):
            S.check_laws(self.counting(lambda s: 1 // 0, direct), [[1]])
        with self.assertRaises(ZeroDivisionError):
            S.check_laws(self.counting(honest, lambda d: 1 // 0), [[1]])

    def test_the_shipped_instances_refuse_together(self):
        h = S.histogram()
        report = S.check_laws(h, [[], [1, 2, 2]], {"quantile": [(F(1, 2),), (2,), (0,)],
                                                   "moment": [(2,)], "count_of": [(1,)], "cdf": [(1,)]})
        self.assertEqual(report, [])
        self.assertEqual(report.untested, ())
        # an instance broken on purpose: a median that answers for no data
        median = h.queries["median"]
        broken = dataclasses.replace(h, queries={
            "median": S.Query(lambda s: median.answer(s) if s.n else 0, median.direct)})
        self.assertEqual([v.law for v in S.check_laws(broken, [[], [3, 1, 2]])], ["L5 preservation"])

    def test_untested_laws_are_reported_not_passed(self):
        report = S.check_laws(S.histogram(), [[1, 2]])
        self.assertEqual(report, [])
        self.assertIsInstance(report, S.LawReport)
        text = " | ".join(report.untested)
        for name in ("count_of", "cdf", "quantile", "moment"):
            self.assertIn(repr(name), text)
        self.assertIn("L2 associativity", text)
        self.assertIn("L6 removal", " | ".join(S.check_laws(S.histogram(), [[]]).untested))
        self.assertEqual(S.check_laws(S.extremes(), [[1, 2, 3]]).untested, ())

    def sequence(self, **changes):
        """The sequence itself as an ordered summary, with removal at the ends."""
        def first(state, x):
            if not state or state[0] != x:
                raise S.NotRemovable("not the first")
            return state[1:]

        def last(state, x):
            if not state or state[-1] != x:
                raise S.NotRemovable("not the last")
            return state[:-1]

        fields = dict(name="sequence", observation="x", identity=lambda: (), lift=lambda x: (x,),
                      combine=lambda a, b: a + b, queries={"count": S.Query(len, len)},
                      ordered=True, remove_first=first, remove_last=last)
        fields.update(changes)
        return S.Summary(**fields)

    def test_ordered_removal_is_checked_against_the_rest_of_the_sequence(self):
        data = [[1, 2, 3, 4], [5], [7, 7, 8]]
        self.assertEqual(S.check_laws(self.sequence(), data), [])
        broken = {
            "first removes the last": dict(remove_first=lambda s, x: s[:-1]),
            "first removes nothing": dict(remove_first=lambda s, x: s),
            "last removes the first": dict(remove_last=lambda s, x: s[1:]),
            "last removes two": dict(remove_last=lambda s, x: s[:-2]),
            "first refuses": dict(remove_first=self.refuse),
        }
        for name, change in broken.items():
            found = S.check_laws(self.sequence(**change), data)
            self.assertTrue(found, name)
            self.assertEqual({v.law for v in found}, {"L6 removal"}, name)
            which = "first" if "remove_first" in change else "last"
            self.assertTrue(all(f"the {which} observation" in v.detail for v in found), name)
        # only one end declared: the other is not exercised and nothing is reported for it
        one_end = self.sequence(remove_last=None)
        self.assertEqual(S.check_laws(one_end, data), [])
        self.assertTrue(one_end.removable)
        with self.assertRaises(S.NotRemovable):
            one_end.without((1, 2), 2, "last")
        self.assertEqual(one_end.without((1, 2), 1, "first"), (2,))

    def test_removal_declarations_match_the_kind_of_summary(self):
        with self.assertRaises(DomainError):                     # which end would it be?
            self.sequence(remove=lambda s, x: s)
        with self.assertRaises(DomainError):
            S.Summary("sum", "x", lambda: 0, lambda x: x, lambda a, b: a + b, {},
                      remove_first=lambda s, x: s)
        seq, h = self.sequence(), S.histogram()
        for end in (None, "middle"):
            with self.assertRaises(DomainError):
                seq.without((1, 2), 1, end)
        with self.assertRaises(DomainError):
            h.without(h.compile([1]), 1, "first")
        self.assertFalse(S.transitions().removable)
        with self.assertRaises(S.NotRemovable):
            S.transitions().without(S.transitions().compile("ab"), "a", "first")

    def test_runs_is_an_ordered_summary_with_removal_at_both_ends(self):
        r = S.runs()
        sequences = [[], ["u"], list("uuddudu"), list("aaabbbbcaa"), [0, 0, 1, 1, 1, 0], [2, 2, 2]]
        args = {"count_of": [("u",), ("a",), (1,)], "transition": [("u", "d"), ("a", "a"), (1, 1), (2, 2)],
                "at": [(0,), (3,), (9,), (-1,), (100,)]}
        report = S.check_laws(r, sequences, args)
        self.assertEqual(report, [])
        self.assertEqual(report.untested, ())
        self.assertTrue(r.ordered and r.removable)
        self.assertEqual(r.compile("aaabbbbcaa"), (("a", 3), ("b", 4), ("c", 1), ("a", 2)))
        self.assertEqual(r.query(r.compile("aaabbbbcaa"), "longest_run"), 4)
        self.assertNotEqual(r.compile("ab"), r.compile("ba"))    # order is part of the data
        # a rolling window over a sequence, by removal at the front
        data = list("aabbbabbaaab")
        state = r.compile(data[:4])
        for t in range(4, len(data)):
            state = r.without(r.combine(state, r.lift(data[t])), data[t - 4], "first")
            self.assertEqual(state, r.compile(data[t - 3:t + 1]))
        for state, x, end in ((r.compile("ab"), "b", "first"), (r.compile("ab"), "a", "last"),
                              (r.identity(), "a", "first"), (r.identity(), "a", "last")):
            with self.assertRaises(S.NotRemovable):
                r.without(state, x, end)
        # it remembers more than transitions does
        t = S.transitions()
        self.assertTrue(t.equivalent("abaca", "acaba"))
        self.assertFalse(r.equivalent("abaca", "acaba"))
        self.assertEqual(S.refines(r, t, ["abaca", "acaba", "aab", "aba", "aab"])[0], True)


# fields of a result that record how it was computed; no property depends on them
LABELS = {("lasso", "method"), ("elastic-net", "method")}


class ReviewOfTheFixes(unittest.TestCase):
    """Findings of the independent review of the fixes above."""

    SOURCE = Schema(("a", "b"), "integer", encoding="px-v1", population="days")

    def test_a_field_name_is_bound_to_its_row_of_the_map(self):
        g1 = Gram.of([(1, 2), (3, 5), (4, 4)], self.SOURCE)
        g2 = Gram.of([(7, 1), (2, 2)], self.SOURCE)
        maps = [{"a": 1, "b": -1}, {"a": 1, "b": 1}]
        a = g1.transform(maps, fields=["spread", "total"])
        b = g2.transform(maps, fields=["total", "spread"])       # the same rows, names swapped
        self.assertNotEqual(a.schema.lineage, b.schema.lineage)
        with self.assertRaises(SchemaError):
            a + b.select(["spread", "total"])                    # a-b would be added to a+b
        with self.assertRaises(SchemaError):
            a.select(["spread"]) + b.select(["spread"])
        # the same rows under the same names still merge, and select keeps them aligned
        c = g2.transform(maps, fields=["spread", "total"])
        both = a.select(["total", "spread"]) + c.select(["total", "spread"])
        rows = [(1, 2), (3, 5), (4, 4), (7, 1), (2, 2)]
        self.assertEqual(both.sums, (sum(x + y for x, y in rows), sum(x - y for x, y in rows)))
        # units and scales of the new fields are part of the binding too
        d = g2.transform(maps, fields=[Field("spread", "usd"), "total"])
        self.assertNotEqual(a.schema.lineage, d.schema.lineage)

    def test_check_never_raises_whatever_a_forged_field_does(self):
        from decimal import Decimal

        class Hostile:
            def __eq__(self, other):
                raise RuntimeError("no comparison")
            __hash__ = None

        prob = QuadraticProblem.from_observations(XS, YS, True)
        models = [prob.ols(), prob.ridge(2), prob.lasso(1), prob.elastic_net(1, 1),
                  prob.best_subset(1), prob.lattice(1, 3), prob.certify_ridge(2, [0, 0, 0])]
        tried, passed = 0, set()
        for model in models:
            result = model.result
            if not dataclasses.is_dataclass(result):
                continue
            for f in dataclasses.fields(result):
                for junk in (Decimal("sNaN"), Hostile(), float("nan"), object()):
                    forged = Model(model.problem, model.family, model.parameters,
                                   dataclasses.replace(result, **{f.name: junk}))
                    report = forged.check(exhaustive=True)       # must not raise
                    self.assertEqual(forged.verify(exhaustive=True), bool(report))
                    if report:
                        passed.add((model.family, f.name))
                    tried += 1
        self.assertGreater(tried, 40)
        # the only fields a check does not read are labels that claim nothing about the answer
        self.assertLessEqual(passed, LABELS, passed - LABELS)

    def test_the_evidence_carrying_classes_cannot_be_subclassed(self):
        with self.assertRaises(TypeError):
            class Trusting(QuadraticProblem):
                evidence = property(lambda self: PsdEvidence.VERIFIED, lambda self, v: None)
        with self.assertRaises(TypeError):
            class Loose(Gram):
                evidence = PsdEvidence.VERIFIED

    def test_a_claim_that_could_not_be_read_back_is_not_written(self):
        from discrete_quant.dcm.certify import LinearSystem
        from discrete_quant.dcm.codec import Claim
        system = LinearSystem(((1, 2), (2, 1)), (1, 1))
        claim = Claim(system, L.solve(system.a, system.h))
        self.assertEqual(codec.loads(codec.dumps(claim)), claim)
        with self.assertRaises(codec.CodecError):
            codec.dumps(Claim(claim, claim.result))              # a claim about a claim
        with self.assertRaises(codec.CodecError):
            codec.dumps(Claim(system, system))                   # the result is not a certificate
        # a certificate held as lists has the bytes of the tuple form, and loads as it
        listed = L.Inconsistent([1, 2])
        self.assertEqual(codec.dumps(listed), codec.dumps(L.Inconsistent((1, 2))))
        self.assertEqual(codec.loads(codec.dumps(listed)), L.Inconsistent((1, 2)))

    def test_the_law_report_names_the_laws_the_data_could_not_exercise(self):
        def gaps(report):
            return " ".join(report.untested)
        self.assertIn("every law", gaps(S.check_laws(S.runs(), [])))
        self.assertIn("L4", gaps(S.check_laws(S.runs(), [[]])))
        one = S.check_laws(S.gram(2), [[(1, 2)]])
        self.assertEqual(list(one), [])
        self.assertIn("L3", gaps(one))
        self.assertIn("L2", gaps(one))
        full = S.check_laws(S.gram(2), [[(1, 2), (3, 4), (5, 6)]])
        self.assertNotIn("L3", gaps(full))
        self.assertNotIn("L2", gaps(full))
        self.assertNotIn("every law", gaps(full))

    def test_runs_counts_transitions_of_unhashable_observations(self):
        data = [[1], [1], [2], [1], [1]]
        r = S.runs()
        state = r.compile(data)
        self.assertEqual(r.queries["transition"].answer(state, [1], [1]), 2)
        self.assertEqual(r.queries["transition"].direct(data, [1], [1]), 2)
        report = S.check_laws(r, [data], {"transition": [([1], [1]), ([1], [2])]})
        self.assertEqual(list(report), [])


if __name__ == "__main__":
    unittest.main()
