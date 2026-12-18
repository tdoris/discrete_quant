import unittest

from discrete_quant.discrete.experiments.design import (
    FEATURES, HORIZON, LOOKBACK, PAIR_HORIZON, STEP, block_bootstrap, block_bootstrap_ratio, bonferroni_level, rank_ic,
    ranks, rebalance_points, split_points,
)


class DesignTests(unittest.TestCase):
    def test_label_windows_never_cross_partitions(self):
        for horizon in (HORIZON, PAIR_HORIZON):
            points = rebalance_points(1243, LOOKBACK, horizon)
            self.assertEqual(points[0], LOOKBACK)
            self.assertLessEqual(points[-1] + horizon, 1243)
            self.assertTrue(all(b - a == STEP for a, b in zip(points, points[1:])))
            parts = split_points(points, horizon)
            train, val, hold = parts["train"], parts["validation"], parts["holdout"]
            # the earlier partition's last label ends before the later one's
            # first label starts, with one further rebalance date in between
            self.assertLessEqual(train[-1] + horizon + STEP, val[0])
            self.assertLessEqual(val[-1] + horizon + STEP, hold[0])
            self.assertEqual(sorted(train + val + hold), train + val + hold)
            self.assertFalse(set(train) & set(val) or set(val) & set(hold))
            self.assertTrue(len(train) >= 20 and len(val) >= 8 and len(hold) >= 8)
        self.assertEqual(len(split_points(rebalance_points(1243, LOOKBACK, HORIZON), HORIZON)["validation"]), 13)
        with self.assertRaises(ValueError):
            split_points([1, 2], 20)

    def test_feature_sets_are_declared_and_disjoint(self):
        self.assertEqual(sorted(FEATURES), ["B1", "B2", "B3", "B4"])
        for spec in FEATURES.values():
            self.assertTrue(spec["baseline"] and spec["discrete"] and spec["label"])
            self.assertFalse(set(spec["baseline"]) & set(spec["discrete"]))

    def test_rank_ic(self):
        self.assertEqual(ranks([10, 30, 20, 30]), [1, 3.5, 2, 3.5])
        self.assertAlmostEqual(rank_ic([1, 2, 3, 4], [10, 20, 30, 400]), 1.0)
        self.assertAlmostEqual(rank_ic([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(rank_ic([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]), 0.8)
        nan = float("nan")
        self.assertAlmostEqual(rank_ic([1, nan, 2, 3, None], [1, 5, 2, 3, 9]), 1.0)
        self.assertIsNone(rank_ic([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(rank_ic([1, 2], [1, 2]))

    def test_bootstrap_is_deterministic_and_brackets_the_mean(self):
        values = [0.1, -0.2, 0.3, 0.05, 0.0, 0.2, -0.1, 0.15, 0.4, -0.05]
        a, b = block_bootstrap(values), block_bootstrap(values)
        self.assertEqual(a, b)
        mean, lo, hi = a
        self.assertAlmostEqual(mean, sum(values) / len(values))
        self.assertTrue(lo < mean < hi)
        wide = block_bootstrap(values, level=bonferroni_level())
        self.assertTrue(wide[1] <= lo and wide[2] >= hi)
        self.assertEqual(block_bootstrap([0.5] * 6), (0.5, 0.5, 0.5))
        self.assertIsNone(block_bootstrap([None, float("nan")]))

    def test_no_interval_from_fewer_than_two_blocks(self):
        self.assertEqual(block_bootstrap([0, 1, 2], block=3), (1.0, None, None))
        self.assertEqual(block_bootstrap([0, 1, 2, 3, 4], block=3), (2.0, None, None))
        self.assertIsNotNone(block_bootstrap([0, 1, 2, 3, 4, 5], block=3)[1])
        self.assertEqual(block_bootstrap_ratio([1, 2, 3], [2, 2, 2], block=3), (1.0, None, None))

    def test_ratio_bootstrap_is_for_the_ratio_of_sums(self):
        num = [0.3, -0.1, 0.2, 0.05, 0.1, -0.02, 0.4, 0.0]
        den = [1.0, 10.0, 2.0, 1.0, 5.0, 1.0, 8.0, 1.0]
        ratio, lo, hi = block_bootstrap_ratio(num, den, block=2)
        self.assertAlmostEqual(ratio, sum(num) / sum(den))
        self.assertTrue(lo <= ratio <= hi)
        self.assertEqual(block_bootstrap_ratio(num, den, block=2), (ratio, lo, hi))
        # the mean of per-date ratios is a different number, and here has the other sign
        num2, den2 = [1.0, -1.0], [1.0, 100.0]
        self.assertGreater(sum(a / b for a, b in zip(num2, den2)), 0)
        self.assertEqual(block_bootstrap_ratio(num2, den2, block=1)[0], 0.0)
        self.assertIsNone(block_bootstrap_ratio([], []))
        self.assertIsNone(block_bootstrap_ratio([1.0], [0.0]))
        with self.assertRaises(ValueError):
            block_bootstrap_ratio([1.0], [1.0, 2.0])
        self.assertAlmostEqual(bonferroni_level(), 0.9875)


if __name__ == "__main__":
    unittest.main()
