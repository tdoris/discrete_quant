import itertools
import math
import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import BitSource, Budget, DomainError, Ordering, ResourceLimit
from discrete_quant.dcm.information import coding, entropy as E
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.stats import exact_tests as X, rank
from discrete_quant.dcm.stats.sufficient import Correlation, Gram
from discrete_quant.dcm.structure.weighted import Distribution


class GramTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(1)
        self.rows = [[F(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(3)] for _ in range(30)]

    def test_merge_and_remove(self):
        a, b = Gram.of(self.rows[:12]), Gram.of(self.rows[12:])
        whole = Gram.of(self.rows)
        self.assertEqual(a + b, whole)
        self.assertEqual(b + a, whole)
        self.assertEqual(whole - b, a)
        shuffled = list(self.rows)
        random.Random(2).shuffle(shuffled)
        self.assertEqual(Gram.of(shuffled), whole)
        with self.assertRaises(DomainError):
            a - whole
        z = [[F(1)] + r for r in self.rows]
        self.assertEqual(whole.matrix(), L.matmul(L.transpose(z), z))
        self.assertTrue(L.psd_check(whole.matrix()).is_psd)

    def test_moments(self):
        g = Gram.of(self.rows)
        xs = [r[0] for r in self.rows]
        mean = sum(xs) / len(xs)
        self.assertEqual(g.mean(0), mean)
        self.assertEqual(g.variance(0), sum((x - mean) ** 2 for x in xs) / len(xs))
        self.assertEqual(g.variance(0, sample=True), sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))
        cov = g.covariance_matrix()
        self.assertTrue(L.psd_check(cov).is_psd)
        with self.assertRaises(DomainError):
            Gram(2).mean(0)

    def test_correlation_exact_decisions(self):
        g = Gram.of([[1, 2], [2, 4], [3, 7], [4, 8], [5, 9]])
        c = g.correlation(0, 1)
        value = float(c.c) / math.sqrt(float(c.a * c.b))
        for t in (F(-1), F(0), F(4, 5), F(97, 100), F(98, 100), F(99, 100), F(1)):
            want = (value > float(t)) - (value < float(t))
            self.assertEqual(c.compare_to(t).value, want, t)
        self.assertTrue(c.exceeds(F(4, 5)))
        self.assertTrue(c.value() ** 2 == c.squared())
        perfect = Gram.of([[1, 2], [2, 4], [3, 6]]).correlation(0, 1)
        self.assertIs(perfect.compare_to(1), Ordering.EQUAL)
        anti = Gram.of([[1, -2], [2, -4], [3, -6]]).correlation(0, 1)
        self.assertIs(anti.compare_to(-1), Ordering.EQUAL)
        self.assertIs(anti.compare(perfect), Ordering.LESS)
        self.assertIs(c.compare(perfect), Ordering.LESS)
        self.assertIs(c.compare(c), Ordering.EQUAL)
        const = Gram.of([[1, 2], [1, 3]]).correlation(0, 1)
        self.assertFalse(const.defined)
        with self.assertRaises(DomainError):
            const.exceeds(0)
        with self.assertRaises(DomainError):
            Correlation(5, 1, 1)

    def test_random_correlation_ordering(self):
        rng = random.Random(3)
        cs = []
        for _ in range(40):
            rows = [[rng.randint(-5, 5), rng.randint(-5, 5)] for _ in range(6)]
            c = Gram.of(rows).correlation(0, 1)
            if c.defined:
                cs.append(c)
        for a, b in itertools.combinations(cs, 2):
            fa = float(a.c) / math.sqrt(float(a.a * a.b))
            fb = float(b.c) / math.sqrt(float(b.a * b.b))
            if abs(fa - fb) > 1e-9:
                self.assertEqual(a.compare(b).value, (fa > fb) - (fa < fb))

    def test_regression(self):
        rows = [[x, x * x, 3 + 2 * x - x * x] for x in range(-3, 4)]
        fit = Gram.of(rows).regression(2, [0, 1])
        self.assertEqual((fit.coefficients, fit.unique, fit.rss), ((3, 2, -1), True, 0))
        self.assertEqual(fit.r_squared, 1)
        noisy = Gram.of([[0, 1], [1, 3], [2, 2], [3, 5]]).regression(1, [0])
        self.assertEqual(noisy.coefficients, (F(11, 10), F(11, 10)))
        self.assertEqual(noisy.rss, F(27, 10))
        collinear = Gram.of([[x, 2 * x, x + 1] for x in range(5)]).regression(2, [0, 1])
        self.assertFalse(collinear.unique)
        self.assertEqual(collinear.rss, 0)
        self.assertIsInstance(collinear.system, L.AffineFamily)


class RankTest(unittest.TestCase):
    def test_midranks_and_kendall(self):
        self.assertEqual(rank.midranks([10, 20, 10, 30]), [F(3, 2), 3, F(3, 2), 4])
        k = rank.kendall([1, 2, 3, 4], [1, 3, 2, 4])
        self.assertEqual((k.concordant, k.discordant, k.tau_a()), (5, 1, F(2, 3)))
        t = rank.kendall([1, 1, 2, 3], [1, 2, 2, 3])
        self.assertEqual(t.pairs, 6)
        self.assertEqual((t.ties_x, t.ties_y, t.ties_both), (1, 1, 0))
        self.assertTrue(t.tau_b().squared() == F(16, 25))
        self.assertIs(rank.kendall([1, 2, 3], [3, 2, 1]).tau_b().compare_to(-1), Ordering.EQUAL)

    def test_spearman(self):
        rho = rank.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5])
        self.assertTrue(rho.value() == F(4, 5))
        mono = rank.spearman([1, 5, 9], [10, 1000, 10 ** 9])
        self.assertIs(mono.compare_to(1), Ordering.EQUAL)
        self.assertEqual(rank.sign_agreement([1, -1, 0, 2], [3, 4, 5, 6]), (2, 1, 1))


class KendallFastTest(unittest.TestCase):
    def test_merge_sort_counts_equal_the_pairwise_definition(self):
        rng = random.Random(21)
        for _ in range(300):
            n = rng.randint(0, 40)
            xs = [F(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(n)]
            ys = [rng.randint(-4, 4) for _ in range(n)]
            self.assertEqual(rank.kendall(xs, ys), rank.kendall_direct(xs, ys))
        self.assertEqual(rank.kendall([1, 2, 3], [3, 2, 1]).discordant, 3)


class ExactTestsTest(unittest.TestCase):
    def test_binomial_and_sign(self):
        self.assertEqual(X.binomial_test(8, 10), F(7, 64))
        self.assertEqual(X.binomial_test(8, 10, alternative="greater"), F(7, 128))
        self.assertEqual(X.binomial_test(5, 10), 1)
        self.assertEqual(X.binomial_test(0, 3, F(1, 3), "less"), F(8, 27))
        p, pos, used, dropped = X.sign_test([1, 2, 0, -1, 3, 4])
        self.assertEqual((p, pos, used, dropped), (F(3, 8), 4, 5, 1))
        with self.assertRaises(DomainError):
            X.sign_test([0, 0])
        with self.assertRaises(DomainError):
            X.binomial_test(1, 2, alternative="bigger")

    def test_fisher(self):
        # the tea-tasting table
        self.assertEqual(X.fisher_exact([[3, 1], [1, 3]], "greater"), F(17, 70))
        self.assertEqual(X.fisher_exact([[3, 1], [1, 3]]), F(34, 70))
        self.assertEqual(X.fisher_exact([[4, 0], [0, 4]]), F(2, 70))

    def test_permutation(self):
        xs, ys = [12, 15, 17], [8, 9, 11, 10]
        p = X.permutation_test(xs, ys, alternative="greater")
        self.assertEqual(p, F(1, 35))
        self.assertEqual(X.permutation_test(xs, ys), F(1, 35))
        self.assertEqual(X.permutation_test([1, 2], [1, 2]), 1)
        self.assertIsInstance(X.permutation_test(range(20), range(20), budget=Budget(steps=1000)),
                              ResourceLimit)
        a = X.permutation_test_sampled(xs, ys, 999, BitSource(4), alternative="greater")
        self.assertEqual(a, X.permutation_test_sampled(xs, ys, 999, BitSource(4), alternative="greater"))
        self.assertTrue(F(1, 1000) <= a <= F(80, 1000))

    def test_clopper_pearson_membership(self):
        self.assertTrue(X.clopper_pearson_contains(5, 10, F(1, 2), F(95, 100)))
        self.assertFalse(X.clopper_pearson_contains(0, 10, F(1, 2), F(95, 100)))
        # the 95% interval for 0 of 10 ends at 1 - 0.025**(1/10), about 0.3085
        self.assertTrue(X.clopper_pearson_contains(0, 10, F(308, 1000), F(95, 100)))
        self.assertFalse(X.clopper_pearson_contains(0, 10, F(309, 1000), F(95, 100)))


class EntropyTest(unittest.TestCase):
    def test_values(self):
        fair = Distribution(1, 1, 1, 1)
        self.assertEqual(E.entropy_form(fair), (256, 4))
        h = E.entropy(fair, base=2).enclose(40)
        self.assertTrue(h.contains(2))
        skew = Distribution(7, 3)
        want = -(0.7 * math.log(0.7) + 0.3 * math.log(0.3))
        self.assertAlmostEqual(float(E.entropy(skew).enclose(50).midpoint), want, places=12)
        self.assertEqual(float(E.entropy(Distribution(1, 0)).enclose(10).midpoint), 0.0)
        self.assertEqual(E.collision_probability(skew), F(58, 100))
        self.assertEqual(E.effective_states(fair), 4)

    def test_exact_comparison(self):
        rng = random.Random(5)
        dists = [Distribution(*[rng.randint(0, 6) for _ in range(rng.randint(2, 4))] + [1])
                 for _ in range(25)]

        def h(d):
            return -sum(w / d.total * math.log(w / d.total) for w in d.weights.values() if w)

        for a, b in itertools.combinations(dists, 2):
            if abs(h(a) - h(b)) > 1e-9:
                self.assertEqual(E.compare_entropy(a, b).value, (h(a) > h(b)) - (h(a) < h(b)))
        # equal entropies with different supports are recognised as equal
        self.assertIs(E.compare_entropy(Distribution(1, 3), Distribution(3, 1, 0)), Ordering.EQUAL)
        self.assertIs(E.compare_entropy(Distribution(1, 1), Distribution(2, 2)), Ordering.EQUAL)
        self.assertIs(E.compare_entropy(Distribution(500, 499), Distribution(1, 1)), Ordering.LESS)

    def test_divergences(self):
        p, q = Distribution(1, 1), Distribution(1, 3)
        want = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
        self.assertAlmostEqual(float(E.kl_divergence(p, q).enclose(50).midpoint), want, places=12)
        self.assertEqual(E.kl_form(p, p)[0], 1)
        with self.assertRaises(DomainError):
            E.kl_divergence(p, Distribution(1, 0))
        ce = float(E.cross_entropy(p, q).enclose(50).midpoint)
        self.assertAlmostEqual(ce, want + math.log(2), places=12)

    def test_mutual_information(self):
        indep = Distribution({(x, y): (x + 1) * (y + 2) for x in range(3) for y in range(2)})
        self.assertTrue(E.is_independent(indep))
        dep = Distribution({(0, 0): 4, (0, 1): 1, (1, 0): 1, (1, 1): 4})
        self.assertFalse(E.is_independent(dep))
        want = 2 * (0.4 * math.log(0.4 / 0.25) + 0.1 * math.log(0.1 / 0.25))
        self.assertAlmostEqual(float(E.mutual_information(dep).enclose(50).midpoint), want, places=12)
        weaker = Distribution({(0, 0): 3, (0, 1): 2, (1, 0): 2, (1, 1): 3})
        self.assertIs(E.compare_mutual_information(dep, weaker), Ordering.GREATER)
        self.assertIs(E.compare_mutual_information(indep, weaker), Ordering.LESS)


class CodingTest(unittest.TestCase):
    def test_huffman(self):
        d = Distribution({"a": 8, "b": 4, "c": 2, "d": 1, "e": 1})
        code = coding.huffman(d)
        self.assertTrue(coding.is_prefix_free(code))
        self.assertEqual(coding.kraft_sum(len(w) for w in code.values()), 1)
        self.assertEqual(coding.expected_length(code, d), F(15, 8))
        self.assertEqual(code, coding.huffman(d))
        h = E.entropy(d, base=2).enclose(40)
        self.assertTrue(h.hi >= F(15, 8) - F(1, 10 ** 9) and h.lo <= F(15, 8))   # dyadic: H equals L
        rng = random.Random(6)
        for _ in range(30):
            dist = Distribution(*[rng.randint(1, 20) for _ in range(rng.randint(2, 7))])
            c = coding.huffman(dist)
            ell = coding.expected_length(c, dist)
            ent = E.entropy(dist, base=2).enclose(30)
            self.assertTrue(ent.lo <= ell < ent.hi + 1)
            sh = coding.shannon_lengths(dist)
            self.assertLessEqual(coding.kraft_sum(sh.values()), 1)
            self.assertLessEqual(ell, sum(sh[o] * dist.p(o) for o in dist.support))
        self.assertEqual(coding.huffman(Distribution({"x": 1})), {"x": "0"})

    def test_description_length(self):
        self.assertEqual(coding.ceil_log2(1), 0)
        self.assertEqual(coding.ceil_log2(1024), 10)
        self.assertEqual(coding.ceil_log2(1025), 11)
        self.assertEqual(coding.lattice_model_bits(5, 256), 40)
        self.assertEqual(coding.lattice_model_bits(3, 10), 10)
        self.assertEqual([coding.elias_gamma_bits(n) for n in (1, 2, 3, 4, 255)], [1, 3, 3, 5, 15])
        self.assertEqual(coding.integer_bits(0), 2)
        best, total = coding.select_by_description_length([(40, 100), (10, F(260, 2)), (20, 115)])
        self.assertEqual((best, total), ([2], 135))
        self.assertEqual(coding.select_by_description_length([(1, 2), (2, 1)])[0], [0, 1])
        with self.assertRaises(DomainError):
            coding.select_by_description_length([])


if __name__ == "__main__":
    unittest.main()
