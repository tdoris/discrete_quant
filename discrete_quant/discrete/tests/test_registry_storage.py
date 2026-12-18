import os
import random
import tempfile
import unittest

from discrete_quant.discrete import (
    Ladder, Money, OffLadderError, PathStats, Rational, StrictTypeError, UndefinedError,
    tick_coordinates,
)
from discrete_quant.discrete.registry import RulesRegistry, decimal_ladder, snap_units
from discrete_quant.discrete.storage import (
    UNDEFINED, Column, decode_rational, dumps, encode_rational, loads, read_table, run_manifest,
    write_table,
)

R = Rational
Q = R(1, 10000)
usd = lambda text: Money.parse(text, Q, "USD")


def cents():
    return decimal_ladder("cent", "USD", Q, [("0", "0.0001"), ("1", "0.01")])


def nickels():
    return decimal_ladder("nickel", "USD", Q, [("0", "0.0001"), ("1", "0.05")])


class RegistryTests(unittest.TestCase):
    def registry(self):
        reg = RulesRegistry()
        reg.add("XYZ", "2020-01-01", cents(), lot_size=100)
        reg.add("XYZ", "2024-07-01", nickels(), lot_size=1)
        return reg

    def test_lookup_is_effective_dated(self):
        reg = self.registry()
        self.assertEqual(reg.lookup("XYZ", "2020-01-01").ladder.version, "cent")
        early = reg.lookup("XYZ", "2024-06-30")
        self.assertEqual((early.ladder.version, early.effective_to, early.lot_size),
                         ("cent", "2024-07-01", 100))
        late = reg.lookup("XYZ", "2024-07-01")                 # the change date belongs to the new rules
        self.assertEqual((late.ladder.version, late.effective_to, late.lot_size), ("nickel", None, 1))
        with self.assertRaises(UndefinedError):
            reg.lookup("XYZ", "2019-12-31")
        with self.assertRaises(UndefinedError):
            reg.lookup("ABC", "2024-01-01")
        self.assertEqual([r.ladder.version for r in reg.history("XYZ")], ["cent", "nickel"])

    def test_order_of_registration_does_not_matter(self):
        a = self.registry()
        b = RulesRegistry()
        b.add("XYZ", "2024-07-01", nickels(), lot_size=1)
        b.add("XYZ", "2020-01-01", cents(), lot_size=100)
        self.assertEqual(a.version, b.version)
        self.assertEqual(a.lookup("XYZ", "2022-01-01"), b.lookup("XYZ", "2022-01-01"))
        b.add_action("XYZ", "2023-03-01", "split", R(2))
        self.assertNotEqual(a.version, b.version)

    def test_invalid_registrations(self):
        reg = self.registry()
        with self.assertRaises(ValueError):
            reg.add("XYZ", "2020-01-01", cents())                # same date twice
        with self.assertRaises(ValueError):
            reg.add("XYZ", "2025-01-01", Ladder("cent", Q, "USD", [(1, 7)]))   # version name reused
        with self.assertRaises(ValueError):
            reg.add("XYZ", "2025-01-01", decimal_ladder("eur", "EUR", Q, [("0", "0.01")]))
        self.assertEqual(len(reg.history("XYZ")), 2)             # the failed add left nothing behind
        for bad in ("2024-7-1", "20240701", "2024-02-30"):
            with self.assertRaises(ValueError):
                reg.add("XYZ", bad, cents())
        with self.assertRaises(StrictTypeError):
            reg.lookup("XYZ", 20240101)
        with self.assertRaises(ValueError):
            reg.add("Q", "2020-01-01", cents(), lot_size=0)
        with self.assertRaises(ValueError):
            reg.add("Q", "2020-01-01", cents(), rounding="nearest")

    def test_off_ladder_prices_follow_the_declared_convention(self):
        reg = RulesRegistry()
        reg.add("strict", "2020-01-01", cents())
        reg.add("round", "2020-01-01", cents(), rounding="half_even")
        reg.add("floor", "2020-01-01", cents(), rounding="down")
        with self.assertRaises(OffLadderError):
            reg.encode("strict", "2021-01-01", usd("10.005"))    # a midpoint print is not a ladder state
        self.assertEqual(reg.encode("strict", "2021-01-01", usd("10.01")).price, usd("10.01"))
        self.assertEqual(reg.encode("round", "2021-01-01", usd("10.005")).price, usd("10.00"))
        self.assertEqual(reg.encode("round", "2021-01-01", usd("10.015")).price, usd("10.02"))
        self.assertEqual(reg.encode("round", "2021-01-01", usd("10.0149")).price, usd("10.01"))
        self.assertEqual(reg.encode("floor", "2021-01-01", usd("10.0199")).price, usd("10.01"))
        lad = cents()
        self.assertEqual([snap_units(lad, u, "up") for u in (9999, 10000, 10001)], [9999, 10000, 10100])
        self.assertEqual(snap_units(lad, 5, "down"), 5)
        with self.assertRaises(UndefinedError):
            snap_units(lad, 0, "down")

    def test_snap_matches_brute_force(self):
        lad = Ladder("mixed", Q, "USD", [(1, 2), (6, 3), (30, 10)], base_index=0)
        states = [lad.decode_index(i) for i in range(0, 12)]
        for units in range(1, states[-1]):
            below = max(s for s in states if s <= units)
            above = min(s for s in states if s >= units)
            self.assertEqual(snap_units(lad, units, "down"), below)
            self.assertEqual(snap_units(lad, units, "up"), above)
            near = snap_units(lad, units, "half_even")
            self.assertIn(near, (below, above))
            self.assertEqual(abs(near - units), min(units - below, above - units))

    def test_segments_never_span_a_rule_change(self):
        reg = self.registry()
        stream = [("2024-06-27", usd("10.01")), ("2024-06-28", usd("10.03")),
                  ("2024-07-01", usd("10.05")), ("2024-07-02", usd("10.15"))]
        runs = list(reg.segments("XYZ", stream))
        self.assertEqual([(r.ladder.version, len(obs)) for r, obs in runs], [("cent", 2), ("nickel", 2)])
        stats = [PathStats.from_path(tick_coordinates([s for _, s in obs])) for _, obs in runs]
        self.assertEqual([s.v1 for s in stats], [2, 2])           # 2 cents; then 2 nickels
        with self.assertRaises(OffLadderError):
            list(reg.segments("XYZ", [("2024-07-03", usd("10.03"))]))   # valid before, not after
        with self.assertRaises(ValueError):
            list(reg.segments("XYZ", [("2024-07-02", usd("10.05")), ("2024-07-01", usd("10.05"))]))
        self.assertEqual(list(reg.segments("XYZ", [])), [])

    def test_actions(self):
        reg = RulesRegistry()
        reg.add_action("XYZ", "2024-06-10", "split", R(4))
        reg.add_action("XYZ", "2023-02-01", "cash_dividend", R(1, 4))
        self.assertEqual([a.ex_date for a in reg.actions("XYZ")], ["2023-02-01", "2024-06-10"])
        self.assertEqual([a.kind for a in reg.actions("XYZ", start="2024-01-01")], ["split"])
        self.assertEqual(reg.actions("XYZ", end="2022-12-31"), [])
        self.assertEqual(reg.actions("none"), [])
        with self.assertRaises(StrictTypeError):
            reg.add_action("XYZ", "2024-06-10", "split", 4)


class StorageTests(unittest.TestCase):
    def table(self):
        return {
            "ret_1e8": Column("int64", [12345, -7, UNDEFINED, 0, 2**63 - 1], scale=10**8),
            "gram": Column("bigint", [0, -1, 2**200 + 3, UNDEFINED, -(2**70)]),
            "corr": Column("rational", [R(1, 3), UNDEFINED, R(-22, 7), R(0), R(5)]),
        }

    def test_round_trip_preserves_values_scales_and_undefined(self):
        manifest = {"note": "test"}
        columns, back = loads(dumps(self.table(), manifest))
        self.assertEqual(columns, self.table())
        self.assertEqual(back, manifest)
        self.assertIs(columns["corr"].values[1], UNDEFINED)
        self.assertEqual(columns["ret_1e8"].rationals()[0], R(12345, 10**8))
        self.assertIs(columns["ret_1e8"].rationals()[2], UNDEFINED)

    def test_random_round_trips(self):
        rng = random.Random(111)
        for _ in range(50):
            n = rng.randint(0, 30)
            pick = lambda f: [UNDEFINED if rng.random() < 0.2 else f() for _ in range(n)]
            table = {
                "a": Column("int64", pick(lambda: rng.randint(-2**63, 2**63 - 1)), scale=rng.choice((None, 100))),
                "b": Column("bigint", pick(lambda: rng.randint(-2**300, 2**300))),
                "c": Column("rational", pick(lambda: R(rng.randint(-10**30, 10**30), rng.randint(1, 10**30)))),
            }
            data = dumps(table)
            self.assertEqual(loads(data)[0], table)
            self.assertEqual(dumps(loads(data)[0]), data)

    def test_serialisation_is_deterministic(self):
        a = dumps(self.table(), {"x": 1, "y": 2})
        b = dumps(dict(reversed(list(self.table().items()))), {"y": 2, "x": 1})
        self.assertEqual(a, b)

    def test_nothing_is_truncated_or_coerced(self):
        with self.assertRaises(OverflowError):
            Column("int64", [2**63])
        with self.assertRaises(OverflowError):
            Column("int64", [-(2**63) - 1])
        for bad in (1.5, True, "1"):
            with self.assertRaises(StrictTypeError):
                Column("int64", [bad])
        with self.assertRaises(StrictTypeError):
            Column("rational", [1])
        with self.assertRaises(ValueError):
            Column("decimal", [1])
        with self.assertRaises(ValueError):
            Column("rational", [R(1)], scale=10)
        with self.assertRaises(ValueError):
            dumps({"a": Column("int64", [1]), "b": Column("int64", [1, 2])})

    def test_corruption_is_detected(self):
        data = bytearray(dumps(self.table()))
        data[-3] ^= 1
        with self.assertRaises(ValueError):
            loads(bytes(data))
        with self.assertRaises(ValueError):
            loads(b"nonsense")
        with self.assertRaises(ValueError):
            loads(dumps(self.table())[:-1])

    def test_rational_bytes_are_canonical(self):
        for r in (R(0), R(1, 3), R(-22, 7), R(10**40, 3)):
            data = encode_rational(r)
            self.assertEqual(decode_rational(data), (r, len(data)))
        self.assertEqual(encode_rational(R(2, 4)), encode_rational(R(1, 2)))
        two_quarters = encode_rational(R(1, 2)).replace(b"\x01\x02", b"\x02\x04")   # 2/4, not reduced
        with self.assertRaises(ValueError):
            decode_rational(bytes([0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 1, 4]))
        with self.assertRaises(ValueError):
            decode_rational(bytes([0, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0, 1, 1]))          # leading zero byte
        self.assertTrue(two_quarters)

    def test_files_and_manifest(self):
        manifest = run_manifest(
            datasets={"unadjusted.csv": "ab" * 32}, rules_version="0123456789abcdef",
            feature_spec={"q": [1001, 1000], "thresholds": [8, 16, 32]},
            timezone="America/New_York", sessions="09:30-16:00, clocks reset at each open",
            partitions={"train": 0.5, "validation": 0.25, "holdout": 0.25}, commit="abc1234")
        again = run_manifest(
            datasets={"unadjusted.csv": "ab" * 32}, rules_version="0123456789abcdef",
            feature_spec={"thresholds": [8, 16, 32], "q": [1001, 1000]},
            timezone="America/New_York", sessions="09:30-16:00, clocks reset at each open",
            partitions={"holdout": 0.25, "validation": 0.25, "train": 0.5}, commit="abc1234")
        self.assertEqual(manifest["digest"], again["digest"])
        with self.assertRaises(ValueError):
            run_manifest({}, "v", {"f": 1}, "UTC", "none", {"all": 1}, commit="x")
        with self.assertRaises(ValueError):
            run_manifest({"d": "h"}, "v", {"f": 1}, "", "none", {"all": 1}, commit="x")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.dmg")
            digest = write_table(path, self.table(), manifest)
            self.assertEqual(digest, write_table(path, self.table(), manifest))
            columns, back = read_table(path)
            self.assertEqual((columns, back), (self.table(), manifest))


class ReviewRegressionTests(unittest.TestCase):
    def ladder(self, **kw):
        return Ladder("cent", Rational(1, 100), "USD", [(0, 1)], **kw)

    def test_rounding_never_changes_currency(self):
        from discrete_quant.discrete.errors import UnitMismatchError
        r = RulesRegistry()
        r.add("X", "2020-01-01", self.ladder(), rounding="half_even")
        with self.assertRaises(UnitMismatchError):
            r.encode("X", "2020-06-01", Money(100050, Rational(1, 10000), "EUR"))

    def test_rounding_a_price_on_a_finer_quantum(self):
        for rounding, want in (("down", 1000), ("up", 1001), ("half_even", 1000)):
            r = RulesRegistry()
            r.add("X", "2020-01-01", self.ladder(), rounding=rounding)
            state = r.encode("X", "2020-06-01", Money(10005, Rational(1, 1000), "USD"))   # 10.005
            self.assertEqual(state.price.units, want)
        r = RulesRegistry()
        r.add("X", "2020-01-01", self.ladder(), rounding="half_even")
        self.assertEqual(r.encode("X", "2020-06-01", Money(10015, Rational(1, 1000), "USD")).price.units, 1002)
        self.assertEqual(r.encode("X", "2020-06-01", Money(10006, Rational(1, 1000), "USD")).price.units, 1001)

    def test_rounding_at_the_top_of_a_bounded_ladder(self):
        from discrete_quant.discrete.errors import UndefinedError
        finite = Ladder("finite", Rational(1), "USD", [(0, 10)], max_units=100)
        self.assertEqual(snap_units(finite, 105, "down"), 100)
        self.assertEqual(snap_units(finite, 100, "up"), 100)
        self.assertEqual(snap_units(finite, 95, "up"), 100)
        self.assertEqual(snap_units(finite, 95, "half_even"), 100)     # tie: index 9 is odd
        for rounding in ("up", "half_even"):
            with self.assertRaises(UndefinedError):
                snap_units(finite, 105, rounding)
        with self.assertRaises(ValueError):
            snap_units(finite, 50, "nearest")

    def test_segments_split_on_any_rule_change(self):
        r = RulesRegistry()
        r.add("X", "2020-01-01", self.ladder(), rounding="down")
        r.add("X", "2021-01-01", self.ladder(), rounding="up")
        r.add("X", "2022-01-01", self.ladder(), lot_size=10, rounding="up")
        mid = Money(10005, Rational(1, 1000), "USD")
        runs = list(r.segments("X", [("2020-06-01", mid), ("2021-06-01", mid), ("2022-06-01", mid)]))
        self.assertEqual([rules.rounding for rules, _ in runs], ["down", "up", "up"])
        self.assertEqual([rules.lot_size for rules, _ in runs], [1, 1, 10])
        self.assertEqual([run[0][1].price.units for _, run in runs], [1000, 1001, 1001])

    def test_the_digest_covers_metadata(self):
        data = dumps({"x": Column("int64", [10, UNDEFINED], scale=100)})
        self.assertEqual(loads(data)[0]["x"].values, [10, UNDEFINED])
        for old, new in ((b'"scale":100', b'"scale":200'), (b'"undefined":[1]', b'"undefined":[0]')):
            self.assertIn(old, data)
            with self.assertRaises(ValueError):
                loads(data.replace(old, new))


if __name__ == "__main__":
    unittest.main()
