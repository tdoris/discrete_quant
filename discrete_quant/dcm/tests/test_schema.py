"""Schemas of compiled statistics (issue 4): what may be combined, the
explicit conversions, and what is carried through fits and serialisation."""

import json
import pickle
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F

from discrete_quant.dcm import aggregate
from discrete_quant.dcm.core import DimensionError, DomainError, StrictTypeError
from discrete_quant.dcm.stats.schema import INTEGER, Field, Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import INTERCEPT, Gram

BP = Schema((Field("spy", "return", 10 ** 4), Field("qqq", "return", 10 ** 4), Field("tlt", "return", 10 ** 4)),
            INTEGER, encoding="floor-v1", population="daily close to close")


def rows(seed, n=12, k=3, lo=-50, hi=50):
    rng = random.Random(seed)
    return [[rng.randint(lo, hi) for _ in range(k)] for _ in range(n)]


class SchemaObject(unittest.TestCase):
    def test_construction_is_validated(self):
        self.assertEqual(Schema(("a", "b")).fields, (Field("a"), Field("b")))
        self.assertEqual(Field("a", "USD", "0.01").scale, F(1, 100))
        for bad in (lambda: Schema(()), lambda: Schema(("a", "a")), lambda: Schema(("a",), domain="real"),
                    lambda: Field(""), lambda: Field("a", scale=0), lambda: Field("a", scale=-1)):
            with self.assertRaises((DomainError, DimensionError)):
                bad()
        for bad in (lambda: Field("a", scale=0.01), lambda: Field(1), lambda: Schema((1,)),
                    lambda: Schema(("a",), missing=None), lambda: Schema(("a",), version="1")):
            with self.assertRaises(StrictTypeError):
                bad()
        for version in (1, 3):                       # only the current version can be constructed
            with self.assertRaises(SchemaError):
                Schema(("a",), version=version)
        with self.assertRaises(StrictTypeError):
            Schema(("a",), lineage=None)

    def test_differences_name_what_differs(self):
        self.assertEqual(BP.differences(BP), [])
        other = replace(BP, missing="pairwise", fields=BP.fields[:2] + (Field("tlt", "return", 10 ** 6),))
        text = " | ".join(BP.differences(other))
        self.assertIn("'tlt' has scale 10000 against 1000000", text)
        self.assertIn("missing is 'complete' against 'pairwise'", text)
        self.assertIn("different order", BP.differences(BP.select(["qqq", "spy", "tlt"]))[0])

    def test_dict_round_trip_and_digest(self):
        s = Schema((Field("a", "USD", F(1, 3)), Field("b", "", 10 ** 30)), population="x")
        data = json.loads(json.dumps(s.to_dict()))
        self.assertEqual(Schema.from_dict(data), s)
        self.assertEqual(Schema.from_dict(data).digest(), s.digest())
        self.assertNotEqual(s.digest(), replace(s, population="y").digest())
        self.assertEqual(data["fields"][1]["scale"], "1" + "0" * 30 + "/1")
        self.assertEqual((data["version"], data["lineage"]), (2, ""))
        # a version 1 record had no lineage; it loads as measured columns
        v1 = {k: v for k, v in data.items() if k != "lineage"}
        v1["version"] = 1
        self.assertEqual(Schema.from_dict(v1), s)
        for breakage in ({"version": 3}, {"version": 1}, {"version": True}, {"domain": "real"},
                         {"fields": "ab"}, {"lineage": 5},
                         {"fields": [{"name": "a", "unit": "", "scale": 1}]},
                         {"fields": [{"name": "a", "unit": "", "scale": "1/0"}]},
                         {"fields": [{"name": "a", "unit": "", "scale": "0.5"}]},
                         {"fields": [{"name": "a", "unit": ""}]}, {"extra": 1}):
            with self.assertRaises((SchemaError, DomainError)):
                Schema.from_dict({**data, **breakage})
        with self.assertRaises(SchemaError):
            Schema.from_dict({k: v for k, v in data.items() if k != "missing"})


class Combination(unittest.TestCase):
    def test_same_shape_is_not_enough(self):
        a = Gram.of(rows(1), BP)
        incompatible = {
            "identity": replace(BP, fields=BP.fields[:2] + (Field("gld", "return", 10 ** 4),)),
            "order": BP.select(["qqq", "spy", "tlt"]),
            "scale": replace(BP, fields=(Field("spy", "return", 10 ** 6),) + BP.fields[1:]),
            "unit": replace(BP, fields=(Field("spy", "log return", 10 ** 4),) + BP.fields[1:]),
            "missing": replace(BP, missing="pairwise"),
            "population": replace(BP, population="weekly"),
            "encoding": replace(BP, encoding="half-even-v1"),
            "domain": BP.as_rational(),
        }
        for what, schema in incompatible.items():
            b = Gram.of(rows(2), schema)
            for op in (lambda: a + b, lambda: b + a, lambda: a - b, lambda: aggregate(a, b)):
                with self.assertRaises(SchemaError, msg=what):
                    op()
            self.assertNotEqual(a, Gram.of(rows(1), schema), what)
        bare = Gram.of(rows(2))
        with self.assertRaises(SchemaError):
            a + bare
        with self.assertRaises(SchemaError):
            bare + a
        with self.assertRaises(DimensionError):
            a + Gram.of(rows(2, k=2))

    def test_compatible_merges_are_exact_and_associative(self):
        data = rows(3, n=30)
        a, b, c = (Gram.of(part, BP) for part in (data[:7], data[7:19], data[19:]))
        whole = Gram.of(data, BP)
        self.assertEqual((a + b) + c, whole)
        self.assertEqual(a + (b + c), whole)
        self.assertEqual(c + a + b, whole)
        self.assertIs((a + b).schema, BP)
        self.assertEqual(whole - b, Gram.of(data[:7] + data[19:], BP))
        self.assertEqual(Gram.of(data[:7]) + Gram.of(data[7:]), Gram.of(data))      # no schema on either side

    def test_integer_domain_is_enforced(self):
        g = Gram(BP)
        with self.assertRaises(SchemaError):
            g.add([1, F(1, 2), 3])
        self.assertEqual(g.n, 0)
        Gram(BP.as_rational()).add([1, F(1, 2), 3])
        with self.assertRaises(SchemaError):
            Gram.of([[F(1, 2), 1, 1]]).declare(BP)


class Conversions(unittest.TestCase):
    def test_select_matches_recompilation(self):
        data = rows(4)
        g = Gram.of(data, BP)
        picked = g.select(["tlt", "spy"])
        self.assertEqual(picked, Gram.of([[r[2], r[0]] for r in data], BP.select(["tlt", "spy"])))
        self.assertEqual(picked.schema.names, ("tlt", "spy"))
        self.assertEqual(g.select([2, 0]), picked)
        self.assertEqual(Gram.of(data).select([2, 0]), Gram.of([[r[2], r[0]] for r in data]))
        reordered = g.select(["qqq", "tlt", "spy"])
        with self.assertRaises(SchemaError):
            g + reordered
        self.assertEqual(g + reordered.select(BP.names), Gram.of(data + data, BP))
        for bad in (["spy", "spy"], ["gld"], []):
            with self.assertRaises((SchemaError, DimensionError)):
                g.select(bad)

    def test_rescale_matches_recompilation(self):
        data = rows(5)
        g = Gram.of(data, BP)
        fine = g.rescale({"spy": 10 ** 6})
        self.assertEqual(fine.schema.scales, (10 ** 6, 10 ** 4, 10 ** 4))
        self.assertEqual(fine, Gram.of([[100 * r[0], r[1], r[2]] for r in data], fine.schema))
        with self.assertRaises(SchemaError):          # coarser: integers are not guaranteed
            fine.rescale({"spy": 10 ** 4})
        self.assertEqual(fine.as_rational().rescale({"spy": 10 ** 4}), g.as_rational())
        # the motivating case: basis points and hundredths of a basis point
        hundredths = Gram.of([[100 * v for v in r] for r in rows(6)],
                             BP.rescale({n: 10 ** 6 for n in BP.names})[0])
        with self.assertRaises(SchemaError):
            g + hundredths
        merged = g.rescale({n: 10 ** 6 for n in BP.names}) + hundredths
        self.assertEqual(merged.as_rational().rescale({n: 10 ** 4 for n in BP.names}),
                         Gram.of(data + rows(6), BP.as_rational()))
        self.assertEqual(merged.covariance(0, 1) / 10 ** 12,
                         Gram.of(data + rows(6), BP).covariance(0, 1) / 10 ** 8)
        with self.assertRaises(SchemaError):
            g.rescale({"spy": 3})                      # 3/10000 of an integer is not an integer
        third = g.as_rational().rescale({"spy": 3})
        self.assertEqual(third, Gram.of([[F(3 * r[0], 10 ** 4), r[1], r[2]] for r in data], third.schema))
        with self.assertRaises(SchemaError):
            g.rescale({"gld": 1})
        with self.assertRaises(SchemaError):
            Gram.of(data).rescale({0: 1})

    def test_declare(self):
        data = rows(7)
        self.assertEqual(Gram.of(data).declare(BP), Gram.of(data, BP))
        with self.assertRaises(SchemaError):
            Gram.of(data, BP).declare(BP)
        with self.assertRaises(DimensionError):
            Gram.of(data).declare(Schema(("a", "b")))


class CarriedThrough(unittest.TestCase):
    def test_regression_by_name_carries_the_schema(self):
        data = rows(8, n=20)
        g = Gram.of(data, BP)
        fit = g.regression("tlt", ["spy", "qqq"])
        self.assertEqual(fit.coefficients, g.regression(2, [0, 1]).coefficients)
        self.assertEqual((fit.response, fit.terms, fit.schema), ("tlt", (INTERCEPT, "spy", "qqq"), BP))
        bare = Gram.of(data).regression(2, [0, 1], intercept=False)
        self.assertEqual((bare.response, bare.terms, bare.schema), (2, (0, 1), None))
        for call in (lambda: g.regression("gld", ["spy"]), lambda: g.mean("gld"),
                     lambda: Gram.of(data).mean("spy"), lambda: bare.in_units()):
            with self.assertRaises(SchemaError):
                call()
        self.assertEqual(g.covariance("spy", "tlt"), g.covariance(0, 2))

    def test_coefficients_in_units_do_not_depend_on_the_scale(self):
        data = rows(9, n=20)
        g = Gram.of(data, BP)
        mixed = g.rescale({"spy": 10 ** 6, "tlt": 10 ** 5})
        a, b = g.regression("tlt", ["spy", "qqq"]), mixed.regression("tlt", ["spy", "qqq"])
        self.assertNotEqual(a.coefficients, b.coefficients)
        self.assertEqual(a.in_units(), b.in_units())
        unit = Gram.of([[F(v, 10 ** 4) for v in r] for r in data]).regression(2, [0, 1])
        self.assertEqual(a.in_units(), unit.coefficients)

    def test_pickle_keeps_the_schema(self):
        g = Gram.of(rows(10), BP)
        back = pickle.loads(pickle.dumps(g))
        self.assertEqual(back, g)
        self.assertEqual(back.schema, BP)
        with self.assertRaises(SchemaError):
            back + Gram.of(rows(10))


if __name__ == "__main__":
    unittest.main()
