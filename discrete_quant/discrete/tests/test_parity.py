import random
import unittest
from math import isnan

from discrete_quant.discrete import Moments, Ordering, Rational, StrictTypeError, UndefinedError
from discrete_quant.discrete import baselines, parity
from discrete_quant.discrete.moments import RationalMoments, compare_correlation, correlation_above


class RationalMomentsTests(unittest.TestCase):
    def test_agrees_with_integer_moments_at_any_scale(self):
        rng = random.Random(21)
        xs, ys = parity.scenario_daily_returns(rng, 60)
        scale = 10**6
        m = Moments.from_pairs(xs, ys)
        r = RationalMoments.from_pairs([Rational(x, scale) for x in xs],
                                       [Rational(y, scale) for y in ys])
        self.assertEqual(r.mean_x(), m.mean_x(scale))
        self.assertEqual(r.variance_x(), m.variance_x(scale))
        self.assertEqual(r.variance_y(), m.variance_y(scale))
        self.assertEqual(r.covariance(), m.covariance(scale, scale))
        self.assertEqual(r.correlation(), m.correlation())
        self.assertEqual(r.volatility_x(), m.volatility_x(scale))

    def test_strict_and_undefined(self):
        with self.assertRaises(StrictTypeError):
            RationalMoments().update(1, 2)
        with self.assertRaises(StrictTypeError):
            RationalMoments().update(0.5, Rational(1))
        const = RationalMoments.from_pairs([Rational(1, 3)] * 3,
                                           [Rational(1), Rational(2), Rational(3)])
        with self.assertRaises(UndefinedError):
            const.correlation()
        with self.assertRaises(UndefinedError):
            RationalMoments().variance_x()


class BaselineTests(unittest.TestCase):
    def test_document_example(self):
        for name, algo in baselines.ALGORITHMS.items():
            f = algo((1, 2, 3, 4, 5), (1, 3, 4, 4, 5))
            self.assertAlmostEqual(f.var_x, 2.5, places=12, msg=name)
            self.assertAlmostEqual(f.var_y, 2.3, places=12, msg=name)
            self.assertAlmostEqual(f.cov, 2.25, places=12, msg=name)
            self.assertAlmostEqual(f.corr, 45 / 2300 ** 0.5, places=12, msg=name)

    def test_degenerate_inputs(self):
        for name, algo in baselines.ALGORITHMS.items():
            self.assertTrue(isnan(algo([1], [2]).var_x), name)
            self.assertTrue(isnan(algo([5, 5, 5], [1, 2, 3]).corr), name)
            with self.assertRaises(ValueError):
                algo([], [])
            with self.assertRaises(ValueError):
                algo([1, 2], [1])

    def test_all_algorithms_accurate_on_well_conditioned_data(self):
        rng = random.Random(22)
        for _ in range(20):
            xs, ys = parity.scenario_daily_returns(rng)
            for name, p in parity.compare_on_integers(xs, ys).items():
                self.assertLess(p.var_rel_err, 1e-12, name)
                self.assertLess(p.cov_rel_err, 1e-12, name)
                self.assertLess(p.corr_abs_err, 1e-12, name)
                self.assertEqual(p.disagreements, 0, name)

    def test_naive_breaks_and_corrected_two_pass_survives_extreme_offset(self):
        rng = random.Random(23)
        worst = {name: 0.0 for name in baselines.ALGORITHMS}
        for _ in range(20):
            xs, ys = parity.scenario_extreme_offset(rng)
            for name, p in parity.compare_on_integers(xs, ys).items():
                worst[name] = max(worst[name], p.var_rel_err)
        self.assertGreater(worst["naive"], 1.0)
        self.assertLess(worst["two_pass"], 1e-12)
        # streaming and pairwise are "stable" yet visibly wrong here
        self.assertGreater(worst["welford"], 1e-6)

    def test_inputs_must_be_float_representable(self):
        with self.assertRaises(ValueError):
            parity.compare_on_integers([2**53, 0, 1], [1, 2, 4])


class KnifeEdgeTests(unittest.TestCase):
    def test_exact_core_resolves_the_tie_and_floats_do_not(self):
        rng = random.Random(24)
        t = Rational(4, 5)
        float_says_above = {name: 0 for name in baselines.ALGORITHMS}
        trials = 100
        for _ in range(trials):
            xs, ys = parity.scenario_knife_edge(rng)
            m = Moments.from_pairs(xs, ys)
            self.assertIs(compare_correlation(m, t), Ordering.EQUAL)
            self.assertFalse(correlation_above(m, t))
            for name, algo in baselines.ALGORITHMS.items():
                float_says_above[name] += algo(xs, ys).corr > 0.8
        for name in baselines.STABLE:
            self.assertGreater(float_says_above[name], 0, name)
            self.assertLess(float_says_above[name], trials, name)


class ReorderingTests(unittest.TestCase):
    def test_partitioned_float_matches_exact_closely(self):
        rng = random.Random(26)
        xs, ys = parity.scenario_daily_returns(rng)
        m = Moments.from_pairs(xs, ys)
        for cuts in ([], [1], [125], [10, 20, 249]):
            f = baselines.partitioned(xs, ys, cuts)
            self.assertEqual(f.n, 250)
            self.assertAlmostEqual(f.var_x / m.variance_x().to_float(), 1.0, places=12)
            self.assertAlmostEqual(f.corr, m.correlation().to_float(), places=12)

    def test_exact_is_order_invariant_and_stable_floats_are_not(self):
        rng = random.Random(27)
        xs, ys = parity.scenario_large_offset(rng)
        r = parity.reordering_study(xs, ys, rng, runs=30)
        exact = r["exact Moments"]
        self.assertEqual((exact.distinct, exact.corr_spread, exact.decision_flips), (1, 0.0, 0))
        for name in ("welford", "pairwise", "partitioned"):
            p = r[f"float64 {name}"]
            self.assertGreater(p.distinct, 1, name)
            self.assertGreater(p.corr_spread, 0.0, name)
            self.assertLess(p.corr_spread, 1e-6, name)  # small, but not zero

    def test_reordering_alone_flips_a_tied_threshold_decision(self):
        rng = random.Random(28)
        flips = {"welford": 0, "pairwise": 0, "partitioned": 0}
        for _ in range(5):
            xs, ys = parity.scenario_knife_edge(rng)
            r = parity.reordering_study(xs, ys, rng, runs=30)
            self.assertEqual(r["exact Moments"].distinct, 1)
            for name in flips:
                flips[name] += r[f"float64 {name}"].decision_flips
        self.assertGreater(sum(flips.values()), 0)


class ReturnsStudyTests(unittest.TestCase):
    def test_quantisation_error_shrinks_with_scale_and_exceeds_float_roundoff(self):
        rng = random.Random(25)
        px, py = parity.synthetic_price_pair(rng, 120)
        self.assertTrue(all(p > 0 for p in px + py))
        r = parity.returns_study(px, py)
        q4, q6, q8 = (r[f"quantised S=1e{k}"] for k in (4, 6, 8))
        self.assertTrue(q4.corr_abs_err > q6.corr_abs_err > q8.corr_abs_err > 0)
        self.assertTrue(q4.vol_rel_err > q6.vol_rel_err > q8.vol_rel_err > 0)
        for name in baselines.STABLE:
            for form in ("b/a-1", "(b-a)/a"):
                f = r[f"float64 {name} {form}"]
                self.assertLess(f.corr_abs_err, 1e-12)
                self.assertLess(f.vol_rel_err, 1e-12)
                self.assertLess(f.corr_abs_err, q8.corr_abs_err)

    def test_subtracting_first_is_the_fair_float_return(self):
        # every input is exact in float64; only the order of operations differs
        px = [10**15 + d for d in (0, 1, 3, 2, 7)]
        py = [10**15 + d for d in (0, 2, 1, 5, 4)]
        r = parity.returns_study(px, py, scales=())
        self.assertGreater(r["float64 two_pass b/a-1"].vol_rel_err, 1e-3)
        self.assertLess(r["float64 two_pass (b-a)/a"].vol_rel_err, 1e-12)

    def test_quantisation_that_destroys_variance_is_reported_not_raised(self):
        r = parity.returns_study([1000000, 1000001, 1000003], [1000000, 1000002, 1000001])
        self.assertIsNone(r["quantised S=1e4"])
        self.assertIsNotNone(r["quantised S=1e8"])
        self.assertLess(r["float64 two_pass (b-a)/a"].corr_abs_err, 1e-9)


if __name__ == "__main__":
    unittest.main()
