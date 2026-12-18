"""Schemas on the finance accumulators (issue 4): moments of returns held
at different scales do not merge silently."""

import pickle
import random
import unittest
from dataclasses import replace

from discrete_quant.discrete import (
    GramAccumulator, Moments, Rational, RollingMoments, ScaleMismatchError, SchemaError,
    StrictTypeError, pair_schema, quantise_return,
)
from discrete_quant.discrete.returns import ScaledInt
from discrete_quant.dcm.stats.schema import Field, Schema

BP, CENTI_BP = 10 ** 4, 10 ** 6


def returns(seed, n=40):
    rng = random.Random(seed)
    return [Rational(rng.randint(-400, 400), 10 ** 6) for _ in range(n)]


def at(scale, rs):
    return [quantise_return(r, scale) for r in rs]


class MomentsSchema(unittest.TestCase):
    def setUp(self):
        self.rx, self.ry = returns(1), returns(2)

    def test_basis_points_do_not_merge_with_hundredths(self):
        coarse = Moments.from_scaled(at(BP, self.rx[:20]), at(BP, self.ry[:20]))
        fine = Moments.from_scaled(at(CENTI_BP, self.rx[20:]), at(CENTI_BP, self.ry[20:]))
        for op in (lambda: coarse.merge(fine), lambda: coarse + fine, lambda: fine + coarse):
            with self.assertRaises(SchemaError):
                op()
        self.assertEqual(coarse, Moments.from_scaled(at(BP, self.rx[:20]), at(BP, self.ry[:20])))
        # the explicit conversion: bring the coarse block to the fine scale
        merged = coarse.rescaled(CENTI_BP, CENTI_BP) + fine
        direct = Moments.from_scaled(
            [ScaledInt(v.value * 100, CENTI_BP) for v in at(BP, self.rx[:20])] + at(CENTI_BP, self.rx[20:]),
            [ScaledInt(v.value * 100, CENTI_BP) for v in at(BP, self.ry[:20])] + at(CENTI_BP, self.ry[20:]))
        self.assertEqual(merged, direct)
        # what the silent merge would have produced is a different number
        silent = Moments.from_pairs([v.value for v in at(BP, self.rx[:20])], [v.value for v in at(BP, self.ry[:20])])
        silent.merge(Moments.from_pairs([v.value for v in at(CENTI_BP, self.rx[20:])],
                                        [v.value for v in at(CENTI_BP, self.ry[20:])]))
        self.assertNotEqual(silent.variance_x(CENTI_BP), merged.variance_x())

    def test_other_incompatibilities(self):
        base = pair_schema(BP, names=("spy", "qqq"), unit="return", population="daily")
        m = Moments.from_pairs([1, 2, 3], [2, 1, 5], base)
        for schema in (pair_schema(BP, names=("spy", "tlt"), unit="return", population="daily"),
                       pair_schema(BP, names=("qqq", "spy"), unit="return", population="daily"),
                       pair_schema(BP, CENTI_BP, names=("spy", "qqq"), unit="return", population="daily"),
                       replace(base, missing="pairwise"), replace(base, population="weekly"),
                       replace(base, encoding="floor-v2"), None):
            with self.assertRaises(SchemaError):
                m.merge(Moments.from_pairs([1], [1], schema))
            with self.assertRaises(SchemaError):
                Moments.from_pairs([1], [1], schema).merge(m)
        self.assertEqual(m.n, 3)

    def test_compatible_merges_are_exact_and_associative(self):
        xs, ys = at(BP, self.rx), at(BP, self.ry)
        whole = Moments.from_scaled(xs, ys)
        a, b, c = (Moments.from_scaled(xs[i:j], ys[i:j]) for i, j in ((0, 9), (9, 25), (25, 40)))
        self.assertEqual((a + b) + c, whole)
        self.assertEqual(a + (b + c), whole)
        self.assertEqual((c + a + b).schema, whole.schema)
        plain = Moments.from_pairs([v.value for v in xs], [v.value for v in ys])
        self.assertEqual(whole._key(), plain._key())
        self.assertNotEqual(whole, plain)
        self.assertEqual(Moments.from_pairs([1], [2]) + Moments.from_pairs([3], [4]),
                         Moments.from_pairs([1, 3], [2, 4]))

    def test_read_outs_use_the_declared_scales(self):
        xs, ys = at(BP, self.rx), at(CENTI_BP, self.ry)
        m = Moments.from_scaled(xs, ys, names=("spy", "qqq"))
        plain = Moments.from_pairs([v.value for v in xs], [v.value for v in ys])
        self.assertEqual(m.mean_x(), plain.mean_x(BP))
        self.assertEqual(m.mean_y(), plain.mean_y(CENTI_BP))
        self.assertEqual(m.variance_x(), plain.variance_x(BP))
        self.assertEqual(m.variance_y(CENTI_BP), plain.variance_y(CENTI_BP))
        self.assertEqual(m.covariance(), plain.covariance(BP, CENTI_BP))
        self.assertEqual(m.volatility_x(), plain.volatility_x(BP))
        self.assertEqual(m.slope_in_units(), plain.slope() * Rational(BP, CENTI_BP))
        self.assertEqual(m.correlation(), plain.correlation())
        for call in (lambda: m.mean_x(1), lambda: m.variance_y(BP), lambda: m.covariance(BP, BP),
                     lambda: m.volatility_x(CENTI_BP)):
            with self.assertRaises(ScaleMismatchError):
                call()
        self.assertEqual(plain.mean_x(), plain.mean_x(1))
        with self.assertRaises(SchemaError):
            plain.slope_in_units()

    def test_scaled_updates_are_checked(self):
        m = Moments(pair_schema(BP))
        m.update_scaled(ScaledInt(3, BP), ScaledInt(-1, BP))
        for x, y in ((ScaledInt(3, CENTI_BP), ScaledInt(1, BP)), (ScaledInt(3, BP), ScaledInt(1, CENTI_BP))):
            with self.assertRaises(ScaleMismatchError):
                m.update_scaled(x, y)
        with self.assertRaises(StrictTypeError):
            m.update_scaled(3, ScaledInt(1, BP))
        self.assertEqual(m._key(), (1, 3, -1, 9, 1, -3))
        with self.assertRaises(ScaleMismatchError):
            Moments.from_scaled([ScaledInt(1, BP), ScaledInt(1, CENTI_BP)], [ScaledInt(1, BP)] * 2)
        with self.assertRaises(SchemaError):
            Moments().update_scaled(ScaledInt(3, BP), ScaledInt(1, BP))
        with self.assertRaises(ValueError):
            Moments.from_scaled([], [])

    def test_rescaled(self):
        xs, ys = at(BP, self.rx), at(BP, self.ry)
        m = Moments.from_scaled(xs, ys)
        fine = m.rescaled(scale_y=CENTI_BP)
        self.assertEqual(fine, Moments.from_scaled(xs, [ScaledInt(v.value * 100, CENTI_BP) for v in ys]))
        self.assertEqual((fine.variance_y(), fine.covariance(), fine.correlation()),
                         (m.variance_y(), m.covariance(), m.correlation()))
        for call in (lambda: fine.rescaled(scale_y=BP), lambda: m.rescaled(15000)):
            with self.assertRaises(ScaleMismatchError):
                call()
        with self.assertRaises(SchemaError):
            Moments.from_pairs([1], [1]).rescaled(10)

    def test_schema_must_suit_an_integer_accumulator(self):
        for schema in (Schema(("x", "y")), Schema(("x",), "integer"), Schema(("x", "y", "z"), "integer"),
                       Schema((Field("x", "", "1/3"), Field("y")), "integer")):
            with self.assertRaises(SchemaError):
                Moments(schema)
        with self.assertRaises(StrictTypeError):
            Moments("bp")

    def test_copy_rolling_and_pickle_carry_the_schema(self):
        schema = pair_schema(BP, names=("spy", "qqq"))
        xs, ys = [v.value for v in at(BP, self.rx)], [v.value for v in at(BP, self.ry)]
        m = Moments.from_pairs(xs, ys, schema)
        self.assertEqual(m.copy().schema, schema)
        self.assertEqual(pickle.loads(pickle.dumps(m)), m)
        roll = RollingMoments(5, schema)
        for x, y in zip(xs, ys):
            roll.update(x, y)
        self.assertEqual(roll.moments, Moments.from_pairs(xs[-5:], ys[-5:], schema))
        self.assertIn("spy/10000", repr(m))


class GramAccumulatorSchema(unittest.TestCase):
    def setUp(self):
        rng = random.Random(3)
        self.rows = [[rng.randint(-300, 300) for _ in range(3)] for _ in range(30)]
        self.schema = Schema((Field("spy", "return", BP), Field("qqq", "return", BP),
                              Field("tlt", "return", CENTI_BP)), "integer")

    def test_merge_needs_equal_schemas(self):
        a = GramAccumulator.from_rows(self.rows[:10], self.schema)
        b = GramAccumulator.from_rows(self.rows[10:], self.schema)
        self.assertEqual(a + b, GramAccumulator.from_rows(self.rows, self.schema))
        for other in (self.schema.select(["qqq", "spy", "tlt"]), replace(self.schema, missing="pairwise"),
                      self.schema.rescale({"tlt": 10 ** 8})[0], None):
            with self.assertRaises(SchemaError):
                a.merge(GramAccumulator.from_rows(self.rows[10:], other))
        self.assertEqual(a, GramAccumulator.from_rows(self.rows[:10], self.schema))
        with self.assertRaises(SchemaError):
            GramAccumulator(Schema(("a", "b")))

    def test_read_outs_use_the_declared_scales(self):
        acc = GramAccumulator.from_rows(self.rows, self.schema)
        plain = GramAccumulator.from_rows(self.rows)
        scales = [BP, BP, CENTI_BP]
        self.assertEqual(acc.covariance(), plain.covariance(scales))
        self.assertEqual(acc.covariance(scales), plain.covariance(scales))
        self.assertEqual(acc.portfolio_variance([1, 2, -1], 4), plain.portfolio_variance([1, 2, -1], 4, scales))
        with self.assertRaises(ScaleMismatchError):
            acc.covariance(1)
        with self.assertRaises(ScaleMismatchError):
            acc.portfolio_variance([1, 2, -1], scales=[BP, BP, BP])
        pair = acc.pair_moments(0, 2)
        self.assertEqual(pair.schema.names, ("spy", "tlt"))
        self.assertEqual(pair.covariance(), acc.covariance()[0][2])
        self.assertIsNone(acc.pair_moments(1, 1).schema)
        self.assertIsNone(plain.pair_moments(0, 2).schema)


if __name__ == "__main__":
    unittest.main()
