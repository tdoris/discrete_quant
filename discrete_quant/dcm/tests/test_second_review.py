"""Regression tests for the second review (issues 17 to 25), by issue."""

import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import DimensionError
from discrete_quant.dcm.learn import lasso, linear
from discrete_quant.dcm.learn.quadratic import QuadraticProblem
from discrete_quant.dcm.operators import linalg as L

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


if __name__ == "__main__":
    unittest.main()
