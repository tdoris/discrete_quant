"""Every worked example in the foundational specification, checked exactly."""

import unittest
from fractions import Fraction as F

from discrete_quant import dcm
from discrete_quant.dcm import Ordering, aggregate, compare, refine, solve, verify
from discrete_quant.dcm.certify import LinearSystem
from discrete_quant.dcm.core import Budget, StrictTypeError
from discrete_quant.dcm.operators import calculus, linalg
from discrete_quant.dcm.probability.bayes import Belief, Urn
from discrete_quant.dcm.probability.markov import Kernel
from discrete_quant.dcm.scalar import semiring as SR
from discrete_quant.dcm.scalar import symbolic as S
from discrete_quant.dcm.scalar.algebraic import sqrt
from discrete_quant.dcm.stats.sufficient import Gram
from discrete_quant.dcm.structure.graph import Graph, energy, gradient, laplacian
from discrete_quant.dcm.structure.partition import Hierarchy
from discrete_quant.dcm.structure.weighted import Distribution, Evidence


class SpecExamples(unittest.TestCase):
    def test_5_1_typed_weights(self):
        self.assertEqual(Distribution(7, 3), Distribution(7000, 3000))
        self.assertNotEqual(Evidence(7, 3), Evidence(7000, 3000))

    def test_6_1_one_algorithm_many_algebras(self):
        adj = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        self.assertEqual(linalg.matmul(adj, adj, SR.COUNTING)[0], [0, 0, 1])           # walks
        b = [[bool(x) for x in r] for r in adj]
        self.assertEqual(linalg.matmul(b, b, SR.BOOLEAN)[0], [False, False, True])     # reachability
        c = [[SR.INF, 2, SR.INF], [SR.INF, SR.INF, 5], [1, SR.INF, SR.INF]]
        self.assertEqual(linalg.matmul(c, c, SR.MIN_PLUS)[0][2], 7)                    # cheapest 2-step

    def test_6_2_differences(self):
        sq = [k * k for k in range(6)]
        self.assertEqual(calculus.difference(sq), [1, 3, 5, 7, 9])
        self.assertEqual(calculus.difference(sq, 2), [2, 2, 2, 2])
        self.assertTrue(calculus.product_rule_holds(lambda k: k * k, lambda k: 2 * k + 1, 4))

    def test_7_1_solution_as_b_over_d(self):
        a, h = [[2, 1], [1, 3]], [1, 2]
        b, d = linalg.solve_integer(a, h)
        self.assertEqual([sum(r * x for r, x in zip(row, b)) for row in a], [d * v for v in h])
        self.assertGreater(d, 0)
        self.assertTrue(verify(LinearSystem(tuple(map(tuple, a)), tuple(h)), solve(a, h)))

    def test_7_3_path_graph(self):
        g = Graph([1, 2, 3], [(1, 2), (2, 3)])
        f = [2, 5, 4]
        self.assertEqual(gradient(g, f), [3, -1])
        self.assertEqual(energy(g, f), 10)
        lap = laplacian(g)
        self.assertEqual(linalg.quadratic_form(lap, f), 10)
        self.assertEqual(linalg.matvec(lap, [F(1)] * 3), [0, 0, 0])

    def test_8_2_refinement(self):
        h = Hierarchy.dyadic(3, base=2)
        w0, w1, w2 = [60, 40], [35, 25, 15, 25], [20, 15, 10, 15, 7, 8, 10, 15]
        self.assertEqual((sum(w0), sum(w1), sum(w2)), (100, 100, 100))
        self.assertEqual(h.coarsen(w2, 2), w1)
        self.assertEqual(h.coarsen(w1, 1), w0)

    def test_8_3_three_regimes(self):
        self.assertEqual(F(3, 7) + F(2, 9), F(41, 63))                                  # exact
        root = S.sqrt(F(17, 23))                                                        # symbolic
        self.assertTrue(S.evaluate(root) ** 2 == F(17, 23))
        self.assertIs(compare(F(8597, 10000), root).ordering, Ordering.LESS)            # enclosure
        self.assertIs(compare(root, F(8598, 10000)).ordering, Ordering.LESS)
        iv = refine(root, F(1, 10 ** 12))
        self.assertTrue(iv.lo ** 2 <= F(17, 23) <= iv.hi ** 2)
        self.assertIsInstance(refine(dcm.scalar.computable.pi, F(1, 2 ** 500), Budget(precision=64)),
                              dcm.ResourceLimit)

    def test_9_1_bayes(self):
        b = Belief({"H": 1, "not H": 9}).update({"H": 8, "not H": 1})
        self.assertEqual(b.weights, {"H": 8, "not H": 9})
        b = b.update({"H": 8, "not H": 1})
        self.assertEqual(b.weights, {"H": 64, "not H": 9})
        self.assertEqual(b.p("H"), F(64, 73))

    def test_9_2_urn_and_kernel(self):
        self.assertEqual(Urn(1, 1).observe(1).observe(1).predictive(), F(3, 4))
        k = Kernel([[3, 1], [2, 2]])
        w, d = k.evolve(0, 3)
        self.assertEqual((d, sum(w)), (4 ** 3, 64))
        self.assertEqual(w, linalg.matpow(k.matrix, 3, SR.INTEGER)[0])

    def test_10_1_sufficient_statistics(self):
        rows = [[1, 2], [2, 4], [3, 7], [4, 8], [5, 9]]
        a, b = Gram.of(rows[:2]), Gram.of(rows[2:])
        self.assertEqual(aggregate(a, b), Gram.of(rows))
        self.assertEqual(aggregate(a, b) - b, a)
        g = Gram.of(rows)
        big_a, big_b, big_c = g.scatter(0, 0), g.scatter(1, 1), g.scatter(0, 1)
        corr = g.correlation(0, 1)
        self.assertEqual(corr.exceeds(F(4, 5)), big_c > 0 and 25 * big_c ** 2 > 16 * big_a * big_b)
        with self.assertRaises(StrictTypeError):
            aggregate(Distribution(1, 1), Distribution(1, 1))

    def test_10_3_entropy_form(self):
        from discrete_quant.dcm.information import entropy as E
        d = Distribution(7, 3)
        r, w = E.entropy_form(d)
        self.assertEqual((r, w), (F(10 ** 10, 7 ** 7 * 3 ** 3), 10))
        self.assertEqual(E.collision_probability(d), F(49 + 9, 100))
        self.assertEqual(E.effective_states(d), F(100, 58))

    def test_11_2_ridge_bound(self):
        from discrete_quant.dcm.learn import linear
        g, h, lam = [[4, 1], [1, 3]], [1, 2], F(1, 2)
        exact = linear.ridge(g, h, lam).solution
        cand = [x + F(1, 1000) for x in exact]
        cert = linear.certify_ridge(g, h, lam, cand)
        self.assertLessEqual(sum((x - y) ** 2 for x, y in zip(cand, exact)), cert.error_bound_squared)

    def test_3_3_no_silent_substitution(self):
        self.assertIs(compare(sqrt(2) * sqrt(2), 2).ordering, Ordering.EQUAL)           # algebraic: decided
        r = dcm.scalar.computable.sqrt(2)
        self.assertIs(compare(r * r, 2, Budget(precision=64)).ordering, Ordering.UNDETERMINED)
        self.assertIsInstance(solve([[1, 2], [2, 4]], [1, 2]), dcm.AffineFamily)
        self.assertIsInstance(solve([[1, 2], [2, 4]], [1, 3]), dcm.Inconsistent)
        self.assertIsInstance(solve([[F(1, 3), 2], [5, 7]], [1, 1], Budget(steps=0)), dcm.ResourceLimit)
        for bad in (0.5, True):
            with self.assertRaises(StrictTypeError):
                compare(bad, 1)


if __name__ == "__main__":
    unittest.main()
