import random
import unittest
from fractions import Fraction

from discrete_quant.discrete import (
    Money, Ordering, Rational, ScaleMismatchError, ScaledInt, StrictTypeError,
    UndefinedError, UnitMismatchError, compare_rational, gross_return, log_bin,
    log_state, net_return, quantise_return,
)

CENT = Rational(1, 100)
BP = Rational(10001, 10000)


def usd(text):
    return Money.parse(text, CENT, "USD")


class ExactReturnTests(unittest.TestCase):
    def test_document_example(self):
        ra = net_return(usd("100.03"), usd("100.07"))
        rb = net_return(usd("50.02"), usd("50.04"))
        self.assertEqual(ra, Rational(4, 10003))
        self.assertEqual(rb, Rational(2, 5002))
        self.assertEqual(4 * 5002, 20008)
        self.assertEqual(2 * 10003, 20006)
        self.assertIs(compare_rational(ra, rb), Ordering.GREATER)

    def test_gross_returns_telescope_exactly(self):
        rng = random.Random(6)
        prices = [Money(rng.randint(1, 10**6), CENT, "USD") for _ in range(500)]
        product = Rational(1)
        for a, b in zip(prices, prices[1:]):
            g = gross_return(a, b)
            self.assertEqual(g - 1, net_return(a, b))
            product = product * g
        self.assertEqual(product, gross_return(prices[0], prices[-1]))

    def test_unchanged_price(self):
        self.assertEqual(gross_return(usd("5.00"), usd("5.00")), 1)
        self.assertEqual(net_return(usd("5.00"), usd("5.00")), 0)

    def test_quantum_independent(self):
        fine = Money(1000300, Rational(1, 10000), "USD")
        self.assertEqual(gross_return(fine, usd("100.07")),
                         gross_return(usd("100.03"), usd("100.07")))

    def test_undefined_inputs(self):
        zero, neg, one = usd("0.00"), usd("-1.00"), usd("1.00")
        for a, b in ((zero, one), (one, zero), (neg, one), (one, neg)):
            with self.assertRaises(UndefinedError):
                gross_return(a, b)
        self.assertEqual(net_return(one, zero), -1)
        for a, b in ((zero, one), (neg, one), (one, neg)):
            with self.assertRaises(UndefinedError):
                net_return(a, b)
        with self.assertRaises(UnitMismatchError):
            gross_return(one, Money(100, CENT, "EUR"))
        with self.assertRaises(StrictTypeError):
            gross_return(1.0, 1.01)


class QuantisationTests(unittest.TestCase):
    def test_half_even_ties_including_negatives(self):
        cases = {(1, 2): 0, (3, 2): 2, (5, 2): 2, (-1, 2): 0, (-3, 2): -2, (-5, 2): -2}
        for (n, d), want in cases.items():
            self.assertEqual(quantise_return(Rational(n, d), 1).value, want)
        self.assertEqual(quantise_return(Rational(25, 1000), 100).value, 2)
        self.assertEqual(quantise_return(Rational(35, 1000), 100).value, 4)
        self.assertEqual(quantise_return(Rational(-35, 1000), 100).value, -4)

    def test_error_bound(self):
        rng = random.Random(7)
        for _ in range(3000):
            r = Rational(rng.randint(-10**9, 10**9), rng.randint(1, 10**9))
            scale = rng.choice((1, 100, 10**6, 10**9, 7, 2**20))
            x = quantise_return(r, scale)
            self.assertEqual(x.scale, scale)
            self.assertLessEqual(abs(x.to_rational() - r), Rational(1, 2 * scale))
            self.assertEqual(x.value, round(r.as_fraction() * scale))

    def test_one_unit_at_1e6_is_a_hundredth_of_a_basis_point(self):
        self.assertEqual(ScaledInt(1, 10**6).to_rational(), Rational(1, 10000) / 100)
        r = net_return(usd("100.03"), usd("100.07"))
        self.assertEqual(quantise_return(r, 10**6), ScaledInt(400, 10**6))

    def test_no_scale_mixing(self):
        a, b = ScaledInt(5, 100), ScaledInt(5, 1000)
        self.assertNotEqual(a, b)
        for op in (lambda: a + b, lambda: a - b, lambda: a < b):
            with self.assertRaises(ScaleMismatchError):
                op()
        self.assertEqual(a + a, ScaledInt(10, 100))
        self.assertEqual(-a * 3, ScaledInt(-15, 100))
        with self.assertRaises(StrictTypeError):
            a + 5
        with self.assertRaises(StrictTypeError):
            a * 0.5
        with self.assertRaises(StrictTypeError):
            quantise_return(0.01, 100)


class LogBinTests(unittest.TestCase):
    def assert_bin(self, g, q, k):
        self.assertTrue(q ** k <= g < q ** (k + 1), (g, q, k))

    def test_definition_holds(self):
        rng = random.Random(8)
        for _ in range(400):
            g = Rational(rng.randint(1, 10**5), rng.randint(1, 10**5))
            q = rng.choice((BP, Rational(101, 100), Rational(2), Rational(3, 2)))
            self.assert_bin(g, q, log_bin(g, q))

    def test_exact_powers_and_reciprocals(self):
        for q in (BP, Rational(2), Rational(11, 10)):
            for k in range(-40, 41):
                self.assertEqual(log_bin(q ** k, q), k)
        self.assertEqual(log_bin(Rational(1), BP), 0)
        self.assertEqual(log_bin(Rational(3, 2), Rational(2)), 0)
        self.assertEqual(log_bin(Rational(2, 3), Rational(2)), -1)
        self.assertEqual(log_bin(Rational(1, 3), Rational(2)), -2)

    def test_doubling_at_one_basis_point(self):
        k = log_bin(Rational(2), BP)
        self.assertEqual(k, 6931)  # ln 2 / ln 1.0001 = 6931.8
        self.assert_bin(Rational(2), BP, k)
        self.assertEqual(log_bin(Rational(1, 2), BP), -6932)

    def test_composition_defect_is_zero_or_one(self):
        rng = random.Random(9)
        seen = set()
        for _ in range(1500):
            g = Rational(rng.randint(9000, 11000), rng.randint(9000, 11000))
            h = Rational(rng.randint(9000, 11000), rng.randint(9000, 11000))
            defect = log_bin(g * h, BP) - log_bin(g, BP) - log_bin(h, BP)
            self.assertIn(defect, (0, 1))
            seen.add(defect)
        self.assertEqual(seen, {0, 1})

    def test_anchored_states_telescope_but_binned_returns_drift(self):
        rng = random.Random(10)
        units = 10000
        prices = [Money(units, CENT, "USD")]
        for _ in range(400):
            units = max(100, units + rng.randint(-60, 60))
            prices.append(Money(units, CENT, "USD"))
        anchor = prices[0]
        states = [log_state(p, anchor, BP) for p in prices]
        self.assertEqual(sum(b - a for a, b in zip(states, states[1:])),
                         log_state(prices[-1], anchor, BP))
        binned = sum(log_bin(gross_return(a, b), BP) for a, b in zip(prices, prices[1:]))
        drift = states[-1] - binned
        self.assertTrue(0 < drift <= len(prices) - 1)

    def test_invalid_inputs(self):
        with self.assertRaises(UndefinedError):
            log_bin(Rational(0), BP)
        with self.assertRaises(UndefinedError):
            log_bin(Rational(-1), BP)
        with self.assertRaises(ValueError):
            log_bin(Rational(2), Rational(1))
        with self.assertRaises(StrictTypeError):
            log_bin(2.0, BP)


if __name__ == "__main__":
    unittest.main()
