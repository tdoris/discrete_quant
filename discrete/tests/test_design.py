import unittest

from discrete.experiments.design import (
    FEATURES, HORIZON, LOOKBACK, PAIR_HORIZON, STEP, block_bootstrap, bonferroni_level, rank_ic,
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
        self.assertAlmostEqual(bonferroni_level(), 0.9875)


if __name__ == "__main__":
    unittest.main()
