import itertools
import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import BitSource, Budget, DomainError, Ordering, StrictTypeError
from discrete_quant.dcm.learn import cluster, lasso, linear, logistic, quantised, tree
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.stats.sufficient import Gram


def make_data(rng, n, p, den=3):
    xs = [[F(rng.randint(-6, 6), rng.randint(1, den)) for _ in range(p)] for _ in range(n)]
    ys = [F(rng.randint(-9, 9), rng.randint(1, den)) for _ in range(n)]
    return xs, ys


class LinearTest(unittest.TestCase):
    def test_ols_matches_gram_regression_and_minimises(self):
        rng = random.Random(1)
        xs, ys = make_data(rng, 12, 3)
        res = linear.ols(xs, ys)
        self.assertIsInstance(res, L.Unique)
        fit = Gram.of([x + [y] for x, y in zip(xs, ys)]).regression(3, [0, 1, 2])
        self.assertEqual(res.solution, fit.coefficients)
        g, h, yy = linear.normal_equations(xs, ys)
        self.assertEqual(linear.rss(g, h, yy, res.solution), fit.rss)
        resid = [y - p for y, p in zip(ys, linear.predict(res.solution, xs))]
        self.assertEqual(sum(r * r for r in resid), fit.rss)
        # residuals are orthogonal to every regressor, exactly
        for col in zip(*linear.design(xs)):
            self.assertEqual(sum(c * r for c, r in zip(col, resid)), 0)
        self.assertIsInstance(linear.ols([[1, 2], [2, 4], [3, 6]], [1, 2, 3]), L.AffineFamily)

    def test_ridge_exact_and_certified(self):
        rng = random.Random(2)
        for _ in range(15):
            xs, ys = make_data(rng, 10, 4)
            g, h, _ = linear.normal_equations(xs, ys, intercept=False)
            lam = F(rng.randint(1, 9), rng.randint(1, 4))
            exact = linear.ridge(g, h, lam).solution
            # integer-friendly form (b G + a I) beta = b h
            a, b = lam.numerator, lam.denominator
            lhs = [[b * g[i][j] + (a if i == j else 0) for j in range(4)] for i in range(4)]
            self.assertEqual(L.matvec(lhs, list(exact)), [b * v for v in h])
            system, rhs = linear.ridge_system(g, h, lam)
            approx = linear.float_solve(system, rhs)
            cert = linear.certify_ridge(g, h, lam, approx)
            err = sum((x - y) ** 2 for x, y in zip(cert.beta, exact))
            self.assertLessEqual(err, cert.error_bound_squared)
            self.assertLess(cert.error_bound_squared, F(1, 10 ** 20))
            self.assertFalse(cert.exact)
            self.assertTrue(linear.certify_ridge(g, h, lam, exact).exact)
            rough = [x + F(1, 10) for x in exact]
            bound = linear.certify_ridge(g, h, lam, rough).error_bound_squared
            self.assertLessEqual(F(4, 100), bound)

    def test_unpenalised_intercept_needs_a_proven_bound(self):
        rng = random.Random(3)
        xs, ys = make_data(rng, 10, 2)
        g, h, _ = linear.normal_equations(xs, ys)
        pen = [False, True, True]
        exact = linear.ridge(g, h, 2, pen).solution
        with self.assertRaises(DomainError):
            linear.certify_ridge(g, h, 2, exact, pen)
        with self.assertRaises(DomainError):
            linear.certify_ridge(g, h, 2, exact, pen, mu=10 ** 6)     # not a valid bound
        rough = [x + F(1, 100) for x in exact]
        cert = linear.certify_ridge(g, h, 2, rough, pen, mu=F(1, 2))
        self.assertLessEqual(sum((x - y) ** 2 for x, y in zip(rough, exact)), cert.error_bound_squared)
        with self.assertRaises(StrictTypeError):
            linear.normal_equations([[0.5]], [1])


class LassoTest(unittest.TestCase):
    def test_orthogonal_design_is_soft_thresholding(self):
        g = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        h = [3, F(-1, 2), -2]
        sol = lasso.lasso(g, h, 1)
        self.assertEqual(sol.beta, (2, 0, -1))
        self.assertEqual(sol.support, (0, 2))
        self.assertEqual(lasso.lasso(g, h, lasso.lambda_max(h)).beta, (0, 0, 0))

    def test_active_set_agrees_with_enumeration(self):
        rng = random.Random(4)
        methods = set()
        for _ in range(60):
            p = rng.randint(1, 5)
            xs, ys = make_data(rng, p + rng.randint(1, 6), p)
            g, h, _ = linear.normal_equations(xs, ys, intercept=False)
            lam = F(rng.randint(0, 40), rng.randint(1, 3))
            sol = lasso.lasso(g, h, lam)
            methods.add(sol.method)
            self.assertEqual(lasso.kkt_check(g, h, lam, sol.beta), [])
            ref = lasso.lasso_enumerate(g, h, lam)
            self.assertEqual(sol.objective, ref.objective)
            for _ in range(10):
                other = [b + F(rng.randint(-3, 3), 7) for b in sol.beta]
                self.assertGreaterEqual(lasso.objective(g, h, lam, other), sol.objective)
        self.assertIn("active-set", methods)

    def test_elastic_net_and_unpenalised(self):
        rng = random.Random(5)
        xs, ys = make_data(rng, 9, 3)
        g, h, _ = linear.normal_equations(xs, ys)        # column 0 is the intercept
        sol = lasso.lasso(g, h, 3, lam2=F(1, 2), free=[0])
        self.assertEqual(lasso.kkt_check(g, h, 3, sol.beta, F(1, 2), [0]), [])
        ridge_only = lasso.lasso(g, h, 0, lam2=2)
        self.assertEqual(ridge_only.beta, linear.ridge(g, h, 2).solution)
        wrong = [b + 1 for b in sol.beta]
        self.assertNotEqual(lasso.kkt_check(g, h, 3, wrong, F(1, 2), [0]), [])
        # collinear regressors: still a verified minimiser
        g2 = [[2, 2], [2, 2]]
        s2 = lasso.lasso(g2, [3, 3], 1)
        self.assertEqual(lasso.kkt_check(g2, [3, 3], 1, s2.beta), [])


class TreeTest(unittest.TestCase):
    def test_exact_splits_and_determinism(self):
        rows = [[1, 5], [2, 5], [3, 1], [4, 1], [5, 9], [6, 9]]
        labels = ["a", "a", "b", "b", "a", "a"]
        t = tree.fit_tree(rows, labels)
        self.assertEqual([tree.predict(t, r) for r in rows], labels)
        self.assertEqual((t.feature, t.threshold), (1, 1))      # one split on feature 1 suffices
        self.assertEqual((t.depth(), t.leaves()), (1, 2))
        self.assertEqual(tree.predict_counts(t, [0, 0]), {"b": 2})
        # the same score on two features: the lower index wins
        tie = tree.fit_tree([[0, 0], [1, 1]], ["x", "y"])
        self.assertEqual(tie.feature, 0)
        self.assertEqual(tree.gini_weighted({"a": 2, "b": 2}), 2)
        self.assertEqual(tree.gini_weighted({"a": 3, "b": 1}), F(3, 2))
        stump = tree.fit_tree(rows, labels, max_depth=0)
        self.assertEqual(stump.majority(), ("a", ["a"]))
        self.assertEqual(tree.fit_tree([[1], [1]], ["p", "q"]).majority(), ("p", ["p", "q"]))
        with self.assertRaises(StrictTypeError):
            tree.fit_tree([[0.5]], ["a"])

    def test_rational_thresholds_do_not_merge(self):
        # two values that differ by 1e-25 are still separated
        eps = F(1, 10 ** 25)
        rows = [[F(1, 3)], [F(1, 3) + eps], [F(1, 3) + 2 * eps]]
        t = tree.fit_tree(rows, ["lo", "hi", "hi"])
        self.assertEqual((t.threshold, tree.predict(t, [F(1, 3) + eps])), (F(1, 3), "hi"))

    def test_forest(self):
        rng = random.Random(6)
        rows = [[rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9)] for _ in range(60)]
        labels = [int(r[0] + r[1] > 9) for r in rows]
        f1 = tree.fit_forest(rows, labels, 15, BitSource(1), max_features=2)
        f2 = tree.fit_forest(rows, labels, 15, BitSource(1), max_features=2)
        self.assertEqual([f1.predict(r) for r in rows], [f2.predict(r) for r in rows])
        acc = sum(f1.predict(r)[0] == y for r, y in zip(rows, labels))
        self.assertGreater(acc, 50)
        self.assertEqual(sum(f1.votes(rows[0]).values()), 15)


class ClusterTest(unittest.TestCase):
    def test_kmeans(self):
        pts = [(0, 0), (0, 1), (1, 0), (10, 10), (10, 11), (11, 10)]
        res = cluster.kmeans(pts, [(0, 0), (10, 10)])
        self.assertEqual(res.labels, (0, 0, 0, 1, 1, 1))
        self.assertEqual(res.centroids, ((F(1, 3), F(1, 3)), (F(31, 3), F(31, 3))))
        self.assertEqual(res.inertia, F(8, 3))
        # the fixed point is exact: centroids are the means of their clusters
        again = cluster.kmeans(pts, res.centroids)
        self.assertEqual((again.centroids, again.iterations), (res.centroids, 1))

    def test_ties_and_empty_clusters(self):
        # the middle point is exactly equidistant: it goes to the lower index
        self.assertEqual(cluster.assign([(0,), (1,), (2,)], [(0,), (2,)]), [0, 0, 1])
        pts = [(0,), (1,), (2,)]
        with self.assertRaises(DomainError):
            cluster.kmeans(pts, [(0,), (100,), (1,)])
        kept = cluster.kmeans(pts, [(0,), (100,), (1,)], empty="keep")
        self.assertEqual(len(kept.centroids), 3)
        dropped = cluster.kmeans(pts, [(0,), (100,), (1,)], empty="drop")
        self.assertEqual(len(dropped.centroids), 2)
        self.assertEqual(set(dropped.labels), {0, 1})
        rng = random.Random(7)
        for _ in range(20):
            pts = [(rng.randint(0, 20), rng.randint(0, 20)) for _ in range(15)]
            res = cluster.kmeans(pts, pts[:3], empty="keep")
            self.assertEqual(cluster.assign(cluster._points(pts), res.centroids), list(res.labels))
            self.assertLessEqual(res.inertia, cluster.inertia(cluster._points(pts), cluster._points(pts[:3]),
                                                              cluster.assign(cluster._points(pts), cluster._points(pts[:3]))))

    def test_nearest_neighbours(self):
        pts = [(0, 0), (1, 0), (0, 1), (5, 5)]
        self.assertEqual(cluster.nearest(pts, (0, 0), 2), ([0, 1], [2]))     # boundary tie reported
        label, votes, tied, edge = cluster.knn_classify(pts, ["a", "b", "b", "c"], (0, 0), 3)
        self.assertEqual((label, votes, tied, edge), ("b", {"a": 1, "b": 2}, ["b"], []))
        label, _, tied, _ = cluster.knn_classify(pts, ["a", "b", "c", "c"], (0, 0), 2)
        self.assertEqual((label, tied), ("a", ["a", "b"]))


class QuantisedTest(unittest.TestCase):
    def test_coordinate_search_against_exhaustive(self):
        rng = random.Random(8)
        hits = 0
        for _ in range(25):
            xs, ys = make_data(rng, 8, 2, den=1)
            g, h, yy = linear.normal_equations(xs, ys, intercept=False)
            if any(g[i][i] == 0 for i in range(2)):
                continue
            best = quantised.exhaustive(g, h, yy, F(1, 2), 6)
            local = quantised.coordinate_search(g, h, yy, F(1, 2), 6)
            self.assertTrue(best.global_optimum and not local.global_optimum)
            self.assertGreaterEqual(local.rss, best.rss)
            self.assertEqual(local.rss, linear.rss(g, h, yy, local.beta))
            # no single-coefficient move improves the local solution
            for j in range(2):
                for d in (-1, 1):
                    m = list(local.multiples)
                    m[j] += d
                    if abs(m[j]) <= 6:
                        self.assertGreaterEqual(linear.rss(g, h, yy, [F(1, 2) * v for v in m]), local.rss)
            hits += local.rss == best.rss
            exact = linear.ols(xs, ys, intercept=False)
            if isinstance(exact, L.Unique):
                self.assertGreaterEqual(best.rss, linear.rss(g, h, yy, exact.solution))
        self.assertGreater(hits, 10)

    def test_ties_reported(self):
        fit = quantised.exhaustive([[1]], [F(1, 2)], 1, 1, 3)   # optimum at 1/2: 0 and 1 tie
        self.assertEqual(fit.ties, ((0,), (1,)))
        self.assertEqual(quantised.coordinate_search([[1]], [F(1, 2)], 1, 1, 3).multiples, (0,))

    def test_resolution_selection(self):
        rng = random.Random(9)
        xs = [[F(rng.randint(-20, 20))] for _ in range(40)]
        ys = [F(3, 4) * x[0] + F(rng.randint(-8, 8)) for x in xs]
        g, h, yy = linear.normal_equations(xs, ys, intercept=False)
        best, fits, totals = quantised.select_resolution(
            g, h, yy, len(xs), [(1, 4), (F(1, 4), 16), (F(1, 1024), 65536)])
        self.assertEqual(best, 1)   # 1/4 captures the slope; 1/1024 costs bits and gains nothing
        self.assertEqual(fits[1].beta, (F(3, 4),))
        self.assertLess(fits[1].rss, fits[0].rss)
        with self.assertRaises(DomainError):
            quantised.gaussian_data_bits(0, 5)


class LogisticTest(unittest.TestCase):
    def test_naive_bayes_exact(self):
        nb = logistic.NaiveBayes([2, 3]).fit([[0, 0], [0, 1], [1, 2], [1, 2]], ["x", "x", "y", "y"])
        w = nb.weights([0, 2])
        self.assertEqual(w, {"x": 2 * F(3, 4) * F(1, 5), "y": 2 * F(1, 4) * F(3, 5)})
        self.assertEqual(nb.predict([0, 2]), ("x", ["x", "y"]))        # an exact tie
        self.assertEqual(nb.predict([1, 2]), ("y", ["y"]))
        self.assertEqual(nb.posterior([1, 2]).p("y"), F(9, 10))
        hard = logistic.NaiveBayes([2], smoothing=0).fit([[0], [1]], ["x", "y"])
        self.assertEqual(hard.posterior([0]).p("x"), 1)
        with self.assertRaises(DomainError):
            nb.observe([5, 0], "x")

    def test_certified_loss_comparison(self):
        xs = [[1, -2], [1, -1], [1, 1], [1, 2], [1, 3]]
        ys = [0, 0, 1, 1, 1]
        good, bad = [F(0), F(2)], [F(0), F(-1)]
        self.assertIs(logistic.compare_log_loss(good, bad, xs, ys).ordering, Ordering.LESS)
        self.assertIs(logistic.compare_log_loss(good, good, xs, ys, Budget(precision=40)).ordering,
                      Ordering.UNDETERMINED)
        import math
        want = sum(math.log(1 + math.exp(-(2 * x[1] if y else -2 * x[1]))) for x, y in zip(xs, ys))
        self.assertAlmostEqual(float(logistic.log_loss(good, xs, ys).enclose(50).midpoint), want, places=12)
        self.assertTrue(logistic.sigmoid(0).enclose(30).contains(F(1, 2)))
        grad = logistic.gradient_enclosure([0, 0], xs, ys)
        # at zero the gradient is sum (1/2 - y) x, a rational
        exact = [sum((F(1, 2) - y) * x[j] for x, y in zip(xs, ys)) for j in range(2)]
        for iv, v in zip(grad, exact):
            self.assertTrue(iv.contains(v))
        with self.assertRaises(DomainError):
            logistic.log_loss([1, 1], xs, [0, 0, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
