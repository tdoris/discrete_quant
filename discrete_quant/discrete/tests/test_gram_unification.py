"""The finance accumulators and the foundation's Gram hold the same
statistics (issue 6): integer-native accumulation, exact conversion both
ways, and agreement on merges, removals and read-outs."""

import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.stats.schema import Field, Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import Gram
from discrete_quant.discrete import GramAccumulator, Moments, Rational, StrictTypeError, pair_schema


def pairs(seed, n=60, lo=-10 ** 6, hi=10 ** 6):
    rng = random.Random(seed)
    return [rng.randint(lo, hi) for _ in range(n)], [rng.randint(lo, hi) for _ in range(n)]


class IntegerNativeGram(unittest.TestCase):
    def test_integer_data_never_leaves_the_integers(self):
        xs, ys = pairs(1)
        rows = list(zip(xs, ys))
        for g in (Gram.of(rows), sum((Gram.of([r]) for r in rows[1:]), Gram.of(rows[:1]))):
            self.assertEqual({type(v) for v in g.sums + g.cross[0] + g.cross[1]}, {int})
        one = Gram(2)
        for r in rows:
            one.add(r)
        self.assertEqual({type(v) for v in one.sums + one.cross[0] + one.cross[1]}, {int})
        self.assertEqual(one, Gram.of(rows))
        self.assertIsInstance(one.mean(0), F)
        self.assertIsInstance(one.covariance(0, 1), F)
        self.assertEqual({type(v) for row in one.matrix() for v in row}, {F})

    def test_agrees_with_the_rational_accumulation(self):
        xs, ys = pairs(2)
        rows = list(zip(xs, ys))
        rational = Gram.of([[F(a), F(b)] for a, b in rows])            # forced through Fractions
        integer = Gram.of(rows)
        self.assertEqual(integer, rational)
        self.assertEqual((integer.mean(1), integer.covariance(0, 1, sample=True), integer.matrix()),
                         (rational.mean(1), rational.covariance(0, 1, sample=True), rational.matrix()))
        self.assertEqual(integer.regression(1, [0]).coefficients, rational.regression(1, [0]).coefficients)
        a, b = Gram.of(rows[:25]), Gram.of([[F(x), F(y)] for x, y in rows[25:]])
        self.assertEqual(a + b, integer)
        self.assertEqual(integer - b, a)
        self.assertEqual({type(v) for v in (integer - b).sums}, {int})

    def test_promotion_only_where_needed_and_back(self):
        g = Gram.of([[1, 2], [3, 4]])
        g.add([F(1, 2), 5])
        self.assertEqual([type(v) for v in g.sums], [F, int])
        self.assertEqual(g, Gram.of([[1, 2], [3, 4], [F(1, 2), 5]]))
        g.add(["0.5", 5])
        self.assertEqual(g.sums, (5, 16))
        whole = g + Gram(2)                                              # results are narrowed to ints
        self.assertEqual({type(v) for v in whole.sums}, {int})
        self.assertEqual({type(v) for v in Gram.of([[F(4, 2), "3"]]).sums}, {int})
        for bad in ([1.0, 2], [True, 2]):
            with self.assertRaises(StrictTypeError):
                Gram(2).add(bad)
            with self.assertRaises(StrictTypeError):
                Gram.of([[1, 2], bad])

    def test_no_overflow_and_reported_width(self):
        big = 2 ** 200 + 1
        g = Gram.of([[big, -big], [big, 1]])
        self.assertEqual(g.cross[0][0], 2 * big * big)
        self.assertEqual(g.bits(), (2 * big * big).bit_length())
        self.assertEqual(g.variance(0), 0)
        self.assertEqual(Gram.of([[F(1, 2 ** 70)]]).bits(), 141)
        self.assertEqual(Gram(3).bits(), 0)


class MomentsAndGram(unittest.TestCase):
    def test_round_trip_and_read_outs(self):
        xs, ys = pairs(3)
        m = Moments.from_pairs(xs, ys)
        g = m.to_gram()
        self.assertEqual(g, Gram.of(zip(xs, ys)))
        self.assertEqual(Moments.from_gram(g), m)
        self.assertEqual(Moments.from_gram(Gram.of(zip(xs, ys, xs)), 1, 0), Moments.from_pairs(ys, xs))
        self.assertEqual((m.mean_x(), m.mean_y()), (g.mean(0), g.mean(1)))
        self.assertEqual((m.variance_x(), m.variance_y(), m.covariance()),
                         (g.variance(0, True), g.variance(1, True), g.covariance(0, 1, True)))
        self.assertEqual((m.A, m.B, m.C), (g.scatter(0, 0), g.scatter(1, 1), g.scatter(0, 1)))
        fit = g.regression(1, [0])
        self.assertEqual(m.slope(), fit.coefficients[1])
        corr = g.correlation(0, 1)
        self.assertEqual(m.correlation().square, corr.squared())
        self.assertEqual(m.correlation().sign, corr.sign())
        self.assertIsInstance(m.mean_x(), Rational)

    def test_merges_and_removals_agree(self):
        xs, ys = pairs(4)
        a, b = Moments.from_pairs(xs[:20], ys[:20]), Moments.from_pairs(xs[20:], ys[20:])
        self.assertEqual((a + b).to_gram(), a.to_gram() + b.to_gram())
        self.assertEqual(Moments.from_gram((a + b).to_gram() - b.to_gram()), a)
        rolling, gram = Moments.from_pairs(xs[:10], ys[:10]), Gram.of(zip(xs[:10], ys[:10]))
        for t in range(10, 60):
            rolling.update(xs[t], ys[t])
            rolling.remove(xs[t - 10], ys[t - 10])
            gram.add([xs[t], ys[t]]).add([xs[t - 10], ys[t - 10]], weight=-1)
            self.assertEqual(rolling.to_gram(), gram)

    def test_schema_crosses_with_the_statistics(self):
        schema = pair_schema(10 ** 4, 10 ** 6, names=("spy", "qqq"), unit="return")
        xs, ys = pairs(5, lo=-500, hi=500)
        m = Moments.from_pairs(xs, ys, schema)
        g = m.to_gram()
        self.assertEqual(g.schema, schema)
        self.assertEqual(g, Gram.of(zip(xs, ys), schema))
        self.assertEqual(Moments.from_gram(g, "spy", "qqq"), m)
        self.assertEqual(Moments.from_gram(g, "qqq", "spy").schema.names, ("qqq", "spy"))
        self.assertEqual(m.covariance(), g.covariance("spy", "qqq", True) / (10 ** 4 * 10 ** 6))
        with self.assertRaises(SchemaError):
            g + Moments.from_pairs(xs, ys).to_gram()

    def test_only_integer_statistics_convert(self):
        with self.assertRaises(StrictTypeError):
            Moments.from_gram(Gram.of([[F(1, 2), 1], [1, 1]]))
        with self.assertRaises(StrictTypeError):
            Moments.from_gram([[1, 2], [2, 4]])
        with self.assertRaises(SchemaError):
            Moments.from_gram(Gram.of([[1, 2]]), 0, 0)
        with self.assertRaises(SchemaError):                                     # a rational-domain schema
            Moments.from_gram(Gram.of([[1, 2]], Schema(("a", "b"))))
        m = Moments.from_pairs([1, 2], [3, 4])
        m.sx = 1.5
        with self.assertRaises(StrictTypeError):
            m.to_gram()


class GramAccumulatorAndGram(unittest.TestCase):
    def test_round_trip_merge_and_schema(self):
        rng = random.Random(6)
        rows = [[rng.randint(-10 ** 5, 10 ** 5) for _ in range(4)] for _ in range(40)]
        acc = GramAccumulator.from_rows(rows)
        self.assertEqual(acc.to_gram(), Gram.of(rows))
        self.assertEqual(GramAccumulator.from_gram(Gram.of(rows)), acc)
        a, b = GramAccumulator.from_rows(rows[:13]), GramAccumulator.from_rows(rows[13:])
        self.assertEqual((a + b).to_gram(), a.to_gram() + b.to_gram())
        self.assertEqual(acc.covariance(), [[Rational.from_fraction(v) for v in row]
                                            for row in Gram.of(rows).covariance_matrix(sample=True)])
        self.assertEqual(acc.pair_moments(1, 3), Moments.from_gram(acc.to_gram(), 1, 3))
        schema = Schema(tuple(Field(n, "return", 10 ** 4) for n in "abcd"), "integer")
        with_schema = GramAccumulator.from_rows(rows, schema)
        self.assertEqual(with_schema.to_gram(), Gram.of(rows, schema))
        self.assertEqual(GramAccumulator.from_gram(with_schema.to_gram()), with_schema)
        with self.assertRaises(StrictTypeError):
            GramAccumulator.from_gram(Gram.of([[F(1, 3), 1]]))


class Serialisation(unittest.TestCase):
    """The finance accumulators travel as canonical bytes through Gram."""

    def test_moments_and_accumulator_round_trip(self):
        from discrete_quant.dcm import codec
        xs, ys = pairs(7, lo=-500, hi=500)
        schema = pair_schema(10 ** 4, 10 ** 6, names=("spy", "qqq"), unit="return")
        for m in (Moments.from_pairs(xs, ys), Moments.from_pairs(xs, ys, schema)):
            data = codec.dumps(m.to_gram())
            self.assertEqual(Moments.from_gram(codec.loads(data)), m)
            self.assertEqual(codec.dumps(Moments.from_gram(codec.loads(data)).to_gram()), data)
        a, b = Moments.from_pairs(xs[:20], ys[:20], schema), Moments.from_pairs(xs[20:], ys[20:], schema)
        merged = codec.loads(codec.dumps(a.to_gram())) + codec.loads(codec.dumps(b.to_gram()))
        self.assertEqual(Moments.from_gram(merged), Moments.from_pairs(xs, ys, schema))
        with self.assertRaises(SchemaError):
            codec.loads(codec.dumps(a.to_gram())) + codec.loads(codec.dumps(Moments.from_pairs(xs, ys).to_gram()))
        rows = [[x, y, x - y] for x, y in zip(xs, ys)]
        acc = GramAccumulator.from_rows(rows)
        self.assertEqual(GramAccumulator.from_gram(codec.loads(codec.dumps(acc.to_gram()))), acc)
        tampered = Moments.from_pairs(xs, ys)
        tampered.qx = -1
        with self.assertRaises(codec.CodecError):
            codec.loads(codec.dumps(tampered.to_gram()))


class MomentsAgainstTheSummaryContract(unittest.TestCase):
    """The finance accumulator, written against the foundation's summary
    contract and tested by the same laws as the foundation's own instances."""

    def summary(self):
        from discrete_quant.dcm.stats import summary as S

        def lift(pair):
            return Moments.from_pairs([pair[0]], [pair[1]])

        def remove(state, pair):
            out = state.copy()
            out.remove(*pair)
            return out

        def direct_slope(data):
            return Gram.of([list(p) for p in data]).regression(1, [0]).coefficients[1]

        return S, S.Summary(
            "moments", "a pair of integers", Moments, lift, lambda a, b: a + b,
            {"count": S.Query(lambda s: s.n, len),
             "slope": S.Query(lambda s: s.slope(), direct_slope)},
            remove=remove, complexity="six integers")

    def test_laws_and_agreement_with_the_gram_summary(self):
        S, moments = self.summary()
        datasets = [list(zip(*pairs(seed, n=n))) for seed, n in ((1, 30), (2, 3), (3, 12))]
        self.assertEqual(S.check_laws(moments, datasets), [])
        gram = S.gram(2)
        for d in datasets:
            self.assertEqual(moments.compile(d).to_gram(), gram.compile(d))
            self.assertEqual(moments.query(moments.compile(d), "slope"), gram.query(gram.compile(d), "slope", 1, 0))
        # the two summaries induce the same equivalence on these datasets
        self.assertEqual(S.refines(moments, gram, datasets + [datasets[0][::-1]]), (True, None))
        self.assertEqual(S.refines(gram, moments, datasets + [datasets[0][::-1]]), (True, None))


if __name__ == "__main__":
    unittest.main()
