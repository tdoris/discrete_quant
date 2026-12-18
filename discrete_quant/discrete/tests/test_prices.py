import random
import unittest

from discrete_quant.discrete import (
    Ladder, LadderVersionError, Money, OffLadderError, Rational, StrictTypeError,
    TickState, UnitMismatchError, decode_price, encode_price, monetary_distance,
    tick_distance,
)

CENT = Rational(1, 100)


def usd(text):
    return Money.parse(text, CENT, "USD")


def doc_ladder(version="v1"):
    # Section 02 illustration: 1c steps below $1.00, 5c steps from $1.00.
    return Ladder(version, CENT, "USD", [(1, 1), (100, 5)], base_index=1)


class MoneyTests(unittest.TestCase):
    def test_parse_and_value(self):
        m = usd("100.03")
        self.assertEqual(m.units, 10003)
        self.assertEqual(m.value, Rational(10003, 100))
        self.assertEqual(str(m), "10003/100 USD")
        with self.assertRaises(ValueError):
            usd("100.035")
        with self.assertRaises(StrictTypeError):
            Money(100.03, CENT, "USD")

    def test_arithmetic(self):
        self.assertEqual(usd("1.10") + usd("2.20"), usd("3.30"))
        self.assertEqual(usd("1.10") - usd("2.20"), usd("-1.10"))
        self.assertEqual(usd("1.10") * 300, usd("330.00"))
        self.assertTrue(usd("1.10") < usd("1.11"))
        with self.assertRaises(StrictTypeError):
            usd("1.10") * 1.5
        with self.assertRaises(StrictTypeError):
            usd("1.10") + 1

    def test_units_never_mix_silently(self):
        with self.assertRaises(UnitMismatchError):
            usd("1.00") + Money(100, CENT, "EUR")
        with self.assertRaises(UnitMismatchError):
            usd("1.00") < Money(10000, Rational(1, 10000), "USD")
        fine = usd("1.05").rescale(Rational(1, 10000))
        self.assertEqual(fine.units, 10500)
        self.assertEqual(fine.rescale(CENT), usd("1.05"))
        with self.assertRaises(ValueError):
            Money(10501, Rational(1, 10000), "USD").rescale(CENT)


class LadderTests(unittest.TestCase):
    def test_document_table(self):
        lad = doc_ladder()
        table = {98: "0.98", 99: "0.99", 100: "1.00", 101: "1.05", 102: "1.10"}
        for k, price in table.items():
            self.assertEqual(lad.encode(usd(price)).index, k)
            self.assertEqual(decode_price(TickState(lad, k)), usd(price))

    def test_both_sides_of_boundary(self):
        lad = doc_ladder()
        self.assertEqual(encode_price(usd("0.99"), lad).index, 99)
        self.assertEqual(encode_price(usd("1.00"), lad).index, 100)
        for off in ("1.01", "1.04", "1.06", "0.00", "-0.05"):
            with self.assertRaises(OffLadderError):
                lad.encode(usd(off))
        with self.assertRaises(OffLadderError):
            TickState(lad, 0)

    def test_round_trip_every_state(self):
        lad = Ladder("jp", Rational(1, 10), "JPY",
                     [(10, 1), (10000, 5), (30000, 10), (50000, 50), (300000, 100)],
                     max_units=500000)
        self.assertEqual(lad.decode_index(lad.max_index), 500000)
        prev = None
        for k in range(lad.min_index, lad.max_index + 1):
            units = lad.decode_index(k)
            self.assertEqual(lad.encode_units(units), k)
            if prev is not None:
                self.assertGreater(units, prev)  # strictly increasing
            prev = units
        with self.assertRaises(OffLadderError):
            lad.decode_index(lad.max_index + 1)
        with self.assertRaises(OffLadderError):
            lad.encode_units(500100)
        rng = random.Random(5)
        for _ in range(5000):
            units = rng.randint(0, 510000)
            try:
                k = lad.encode_units(units)
            except OffLadderError:
                continue
            self.assertEqual(lad.decode_index(k), units)

    def test_invalid_ladders_rejected(self):
        for bands in ([], [(1, 0)], [(100, 5), (100, 1)], [(100, 5), (90, 1)]):
            with self.assertRaises(ValueError):
                Ladder("bad", CENT, "USD", bands)
        with self.assertRaises(ValueError):
            Ladder("bad", CENT, "USD", [(1, 1), (100, 5)], max_units=103)
        with self.assertRaises(StrictTypeError):
            Ladder("bad", CENT, "USD", [(1.0, 1)])

    def test_band_boundary_need_not_lie_on_the_lower_grid(self):
        lad = Ladder("v", Rational(1), "USD", [(1, 2), (10, 5)], max_units=20)
        states = [1, 3, 5, 7, 9, 10, 15, 20]
        self.assertEqual([lad.decode_index(k) for k in range(len(states))], states)
        self.assertEqual([lad.encode_units(u) for u in states], list(range(len(states))))
        self.assertEqual(lad.max_index, 7)
        for off in (0, 2, 8, 11, 14, 21, 25):
            with self.assertRaises(OffLadderError):
                lad.encode_units(off)
        # brute-force agreement on random multi-band ladders
        rng = random.Random(55)
        for _ in range(200):
            bands, start = [], rng.randint(-5, 5)
            for _ in range(rng.randint(1, 4)):
                bands.append((start, rng.randint(1, 6)))
                start += rng.randint(1, 20)
            lad = Ladder("r", Rational(1), "USD", bands)
            want = []
            for i, (b0, step) in enumerate(bands):
                end = bands[i + 1][0] if i + 1 < len(bands) else b0 + 5 * step
                want += list(range(b0, end, step))
            self.assertEqual(want, sorted(set(want)))
            self.assertEqual([lad.decode_index(k) for k in range(len(want))], want)
            self.assertEqual([lad.encode_units(u) for u in want], list(range(len(want))))
            valid = set(want)
            for u in range(bands[0][0] - 2, want[-1]):
                if u not in valid:
                    with self.assertRaises(OffLadderError):
                        lad.encode_units(u)

    def test_ladder_is_immutable(self):
        lad = doc_ladder()
        state = lad.encode(usd("1.00"))
        for name, value in (("quantum", Rational(1, 50)), ("bands", ((1, 2),)),
                            ("version", "v9"), ("base_index", 7), ("extra", 1)):
            with self.assertRaises(AttributeError):
                setattr(lad, name, value)
        self.assertEqual(state.price, usd("1.00"))
        self.assertEqual(hash(lad), hash(doc_ladder()))

    def test_distance_helpers_require_tick_states(self):
        lad = doc_ladder()
        a = lad.encode(usd("1.00"))
        for bad in (0.5, 3, None):
            with self.assertRaises(StrictTypeError):
                tick_distance(bad, a)
            with self.assertRaises(StrictTypeError):
                tick_distance(a, bad)
            with self.assertRaises(StrictTypeError):
                monetary_distance(a, bad)
            with self.assertRaises(StrictTypeError):
                decode_price(bad)
        with self.assertRaises(StrictTypeError):
            tick_distance(0.0, 0.5)
        with self.assertRaises(StrictTypeError):
            encode_price(usd("1.00"), "not a ladder")

    def test_three_geometries(self):
        lad = doc_ladder()
        a, b = lad.encode(usd("0.98")), lad.encode(usd("1.10"))
        self.assertEqual(b - a, 4)
        self.assertEqual(a - b, -4)
        self.assertEqual(tick_distance(a, b), 4)
        self.assertEqual(monetary_distance(a, b), usd("0.12"))
        # money displacement is the telescoping sum of edge weights
        edges = [a.shift(i + 1).price - a.shift(i).price for i in range(b - a)]
        self.assertEqual([e.units for e in edges], [1, 1, 5, 5])
        total = edges[0]
        for e in edges[1:]:
            total = total + e
        self.assertEqual(total, b.price - a.price)

    def test_versions_are_not_comparable(self):
        v1, v2 = doc_ladder("v1"), doc_ladder("v2")
        a, b = v1.encode(usd("1.00")), v2.encode(usd("1.00"))
        self.assertNotEqual(a, b)
        for op in (lambda: a - b, lambda: a < b, lambda: tick_distance(a, b),
                   lambda: monetary_distance(a, b), lambda: v1.decode(b)):
            with self.assertRaises(LadderVersionError):
                op()
        self.assertEqual(a, doc_ladder("v1").encode(usd("1.00")))

    def test_price_must_match_ladder_units(self):
        lad = doc_ladder()
        with self.assertRaises(UnitMismatchError):
            lad.encode(Money(100, CENT, "EUR"))
        with self.assertRaises(UnitMismatchError):
            lad.encode(Money(10000, Rational(1, 10000), "USD"))


if __name__ == "__main__":
    unittest.main()
