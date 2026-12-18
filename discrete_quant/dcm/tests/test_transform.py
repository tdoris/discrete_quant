"""Exact feature-space transformations of compiled statistics (issue 7):
the transformed Gram equals the Gram of the transformed rows."""

import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import DimensionError, DomainError, StrictTypeError
from discrete_quant.dcm.learn import linear
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.stats.schema import INTEGER, RATIONAL, Field, Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import INTERCEPT, Gram

SCHEMA = Schema((Field("a", "u", 100), Field("b", "u", 100), Field("c", "u", 100), Field("y", "u", 100)),
                INTEGER, encoding="e1", population="p")


def data(seed, n=15, k=4):
    rng = random.Random(seed)
    return [[rng.randint(-20, 20) for _ in range(k)] for _ in range(n)]


def apply(rows, maps, offsets=None):
    offsets = offsets or [0] * len(maps)
    return [[sum(F(c) * x for c, x in zip(m, r)) + o for m, o in zip(maps, offsets)] for r in rows]


class MatchesRecompilation(unittest.TestCase):
    def test_random_affine_maps(self):
        rng = random.Random(1)
        for trial in range(40):
            k, m = rng.randint(1, 4), rng.randint(1, 5)             # rectangular either way
            rows = data(trial, n=rng.randint(1, 9), k=k)
            maps = [[F(rng.randint(-4, 4), rng.randint(1, 3)) for _ in range(k)] for _ in range(m)]
            offsets = [F(rng.randint(-5, 5), rng.randint(1, 2)) for _ in range(m)]
            got = Gram.of(rows).transform(maps, offsets)
            self.assertEqual(got, Gram.of(apply(rows, maps, offsets)))
            got.check()                                              # a congruence keeps it PSD

    def test_permutation_selection_and_rescaling_are_special_cases(self):
        rows = data(2)
        g = Gram.of(rows, SCHEMA)
        perm = g.transform([{"c": 1}, {"a": 1}, {"y": 1}, {"b": 1}], fields=[SCHEMA.fields[i] for i in (2, 0, 3, 1)])
        chosen = g.select(["c", "a", "y", "b"])
        # the same numbers; a transform records its map, so the schemas differ until the
        # caller says the columns are the same
        self.assertEqual((perm.n, perm.sums, perm.cross), (chosen.n, chosen.sums, chosen.cross))
        self.assertNotEqual(perm, chosen)
        self.assertEqual(perm.reinterpret(chosen.schema), chosen)
        self.assertEqual(perm.schema.domain, INTEGER)
        finer = SCHEMA.rescale({"a": 10 ** 4})[0]
        scaled = g.transform([{"a": 100}, {"b": 1}, {"c": 1}, {"y": 1}], fields=finer.fields)
        self.assertEqual(scaled.reinterpret(finer), g.rescale({"a": 10 ** 4}))
        third = g.transform([{"a": F(1, 3)}], fields=[Field("a", "u", F(100, 3))])
        self.assertEqual(third.schema.domain, RATIONAL)
        self.assertEqual(third, Gram.of([[F(r[0], 3)] for r in rows], third.schema))
        direct = g.as_rational().select(["a"]).rescale({"a": F(100, 3)})
        self.assertEqual(third.reinterpret(direct.schema), direct)

    def test_rank_deficient_maps(self):
        rows = data(3)
        g = Gram.of(rows)
        dup = g.transform([{0: 1}, {0: 1}, {0: 2, 1: 0}, {1: 1, 2: -1}, {}])
        self.assertEqual(dup, Gram.of([[r[0], r[0], 2 * r[0], r[1] - r[2], 0] for r in rows]))
        self.assertLessEqual(L.rank(dup.matrix()), 3)
        dup.check()
        fit = dup.regression(3, [0, 1])                               # collinear regressors
        self.assertFalse(fit.unique)
        # a projection: P^2 = P, so transforming twice changes nothing
        p = [[F(1, 2), F(1, 2), 0, 0], [F(1, 2), F(1, 2), 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
        once = g.transform(p)
        self.assertEqual(once.transform(p), once)
        self.assertEqual(once, Gram.of(apply(rows, p)))

    def test_composition(self):
        rows = data(4)
        g = Gram.of(rows)
        a = [[1, 2, 0, 0], [0, 1, -1, 3]]
        b = [[2, F(1, 2)], [1, 1], [0, -1]]
        two = g.transform(a, [1, -2]).transform(b, [0, 5, F(1, 3)])
        self.assertEqual(two, Gram.of(apply(apply(rows, a, [1, -2]), b, [0, 5, F(1, 3)])))


class Centring(unittest.TestCase):
    def test_centre_matches_recompilation(self):
        rows = data(5)
        g = Gram.of(rows)
        means = [g.mean(i) for i in range(4)]
        c = g.centre()
        self.assertEqual(c, Gram.of([[x - m for x, m in zip(r, means)] for r in rows]))
        self.assertEqual(c.sums, (0, 0, 0, 0))
        self.assertEqual(c.covariance_matrix(), g.covariance_matrix())
        self.assertEqual([[c.cross[i][j] / c.n for j in range(4)] for i in range(4)], g.covariance_matrix())
        self.assertEqual(c.centre(), c)
        part = g.centre([1, 3])
        self.assertEqual(part, Gram.of([[r[0], r[1] - means[1], r[2], r[3] - means[3]] for r in rows]))
        c.check()
        with self.assertRaises(DomainError):
            Gram(2).centre()

    def test_centred_blocks_merge_only_with_the_same_shift(self):
        rows = data(6, n=20)
        a, b = Gram.of(rows[:10], SCHEMA), Gram.of(rows[10:], SCHEMA)
        ca, cb = a.centre(), b.centre()
        self.assertEqual(ca.schema.encoding, SCHEMA.encoding)
        self.assertTrue(ca.schema.lineage.startswith("affine-v1:"))
        self.assertNotEqual(ca.schema.lineage, cb.schema.lineage)
        self.assertEqual(ca.schema.domain, RATIONAL)
        with self.assertRaises(SchemaError):
            ca + cb                                   # centred on different means
        with self.assertRaises(SchemaError):
            ca + b
        self.assertEqual((a + b).centre(), Gram.of(
            [[x - m for x, m in zip(r, [(a + b).mean(i) for i in range(4)])] for r in rows],
            (a + b).centre().schema))
        same = Gram.of([[5, 5, 5, 5]] * 3, SCHEMA).centre()
        self.assertEqual(same.schema.domain, INTEGER)  # integer means keep the integer domain
        self.assertEqual((same + same).n, 6)


class SchemaAndValidation(unittest.TestCase):
    def test_fields_are_required_with_a_schema(self):
        g = Gram.of(data(7), SCHEMA)
        with self.assertRaises(SchemaError):
            g.transform([{"a": 1}])
        with self.assertRaises(SchemaError):
            Gram.of(data(7)).transform([{0: 1}], fields=["a"])
        with self.assertRaises(SchemaError):
            Gram.of(data(7)).transform([{"a": 1}])
        with self.assertRaises(DimensionError):
            g.transform([{"a": 1}], fields=["p", "q"])
        spread = g.transform([{"a": 1, "b": -1}, {"y": 1}], fields=[Field("a-b", "u", 100), SCHEMA.fields[3]])
        self.assertEqual(spread.schema.names, ("a-b", "y"))
        self.assertEqual((spread.schema.domain, spread.schema.encoding, spread.schema.population),
                         (INTEGER, "e1", "p"))
        self.assertEqual(g.transform([{"a": 1}], [F(1, 2)], ["a"]).schema.domain, RATIONAL)
        with self.assertRaises(SchemaError):
            spread + g.select(["a", "y"])

    def test_bad_maps_are_refused(self):
        g = Gram.of(data(8))
        for call in (lambda: g.transform([]), lambda: g.transform([[1, 2]]), lambda: g.transform([{4: 1}]),
                     lambda: g.transform([{-1: 1}]), lambda: g.transform([{0: 1}], [1, 2])):
            with self.assertRaises(DimensionError):
                call()
        for call in (lambda: g.transform([{0: 0.5}]), lambda: g.transform([[1.0, 0, 0, 0]]),
                     lambda: g.transform([{0: 1}], [0.5]), lambda: g.transform([{0: True}])):
            with self.assertRaises(StrictTypeError):
                call()
        with self.assertRaises(DimensionError):
            g.centre([4])


class FittingInANewFeatureSpace(unittest.TestCase):
    def test_fit_without_the_source_rows(self):
        rows = data(9, n=30)
        g = Gram.of(rows, SCHEMA)                                  # compiled once; rows not used again
        feats = g.transform(
            [{"a": 1, "b": -1}, {"a": 1, "b": 1, "c": 1}, {"y": 1}], [0, -3, 0],
            fields=[Field("spread", "u", 100), Field("level", "u", 100), SCHEMA.fields[3]])
        fit = feats.regression("y", ["spread", "level"])
        xs = [[r[0] - r[1], r[0] + r[1] + r[2] - 3] for r in rows]
        ys = [r[3] for r in rows]
        self.assertEqual(fit.coefficients, linear.ols(xs, ys).solution)
        self.assertEqual(fit.terms, (INTERCEPT, "spread", "level"))
        self.assertEqual(fit.rss, linear.rss(*linear.normal_equations(xs, ys), fit.coefficients))
        # centring the regressors leaves the slopes and moves the intercept to the mean of y
        centred = feats.centre(["spread", "level"]).regression("y", ["spread", "level"])
        self.assertEqual(centred.coefficients[1:], fit.coefficients[1:])
        self.assertEqual(centred.coefficients[0], feats.mean("y"))
        self.assertEqual(centred.rss, fit.rss)


if __name__ == "__main__":
    unittest.main()
