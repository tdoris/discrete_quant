import random
import unittest
from fractions import Fraction

from discrete_quant.discrete import (
    Ordering, RadicalRatio, Rational, StrictTypeError, UndefinedError,
    compare_rational, div_round_half_even,
)


def rand_rational(rng, bits=40):
    num = rng.randint(-(1 << bits), 1 << bits)
    den = rng.randint(1, 1 << bits)
    return Rational(num, den), Fraction(num, den)


class RationalTests(unittest.TestCase):
    def test_canonical_form(self):
        r = Rational(6, -8)
        self.assertEqual((r.num, r.den), (-3, 4))
        self.assertEqual(Rational(0, -5), Rational(0))
        self.assertEqual(Rational(0, 7).den, 1)
        self.assertEqual(hash(Rational(4, 2)), hash(2))
        self.assertEqual(Rational(4, 2), 2)

    def test_zero_denominator_rejected(self):
        with self.assertRaises(ZeroDivisionError):
            Rational(1, 0)
        with self.assertRaises(ZeroDivisionError):
            Rational(1, 2) / Rational(0)
        with self.assertRaises(ZeroDivisionError):
            Rational(0).reciprocal()

    def test_floats_and_bools_rejected(self):
        r = Rational(1, 2)
        for bad in (0.5, True):
            with self.assertRaises(StrictTypeError):
                Rational(bad)
            with self.assertRaises(StrictTypeError):
                Rational(1, bad)
        for op in (lambda: r + 0.5, lambda: 0.5 * r, lambda: r / 2.0,
                   lambda: r < 0.5, lambda: r == 0.5, lambda: r - True,
                   lambda: compare_rational(r, 0.5)):
            with self.assertRaises(StrictTypeError):
                op()
        with self.assertRaises(TypeError):
            float(r)  # no implicit float conversion

    def test_arithmetic_matches_fraction_oracle(self):
        rng = random.Random(1)
        for _ in range(2000):
            a, fa = rand_rational(rng)
            b, fb = rand_rational(rng)
            self.assertEqual((a + b).as_fraction(), fa + fb)
            self.assertEqual((a - b).as_fraction(), fa - fb)
            self.assertEqual((a * b).as_fraction(), fa * fb)
            if fb:
                self.assertEqual((a / b).as_fraction(), fa / fb)
            self.assertEqual((-a).as_fraction(), -fa)
            self.assertEqual(abs(a).as_fraction(), abs(fa))
            self.assertEqual(a.floor(), fa.numerator // fa.denominator)
            self.assertEqual(a < b, fa < fb)
            self.assertEqual(a <= b, fa <= fb)
            self.assertEqual(a == b, fa == fb)
            expected = Ordering((fa > fb) - (fa < fb))
            self.assertIs(compare_rational(a, b), expected)
            self.assertIs(compare_rational(b, a), expected.reverse())

    def test_int_interop_and_pow(self):
        r = Rational(3, 4)
        self.assertEqual(1 - r, Rational(1, 4))
        self.assertEqual(3 / r, Rational(4))
        self.assertEqual(r ** 2, Rational(9, 16))
        self.assertEqual(r ** -2, Rational(16, 9))
        self.assertEqual(r ** 0, 1)
        self.assertTrue(r < 1 and r > 0 and 1 > r)

    def test_decimal_literals_are_exact(self):
        self.assertEqual(Rational.from_decimal_str("100.03"), Rational(10003, 100))
        self.assertEqual(Rational.from_decimal_str("-0.0001"), Rational(-1, 10000))
        self.assertEqual(Rational.from_decimal_str("+7"), Rational(7))
        # 0.1 + 0.2 == 0.3 here, unlike binary floating point
        d = Rational.from_decimal_str
        self.assertEqual(d("0.1") + d("0.2"), d("0.3"))
        self.assertNotEqual(0.1 + 0.2, 0.3)
        for bad in ("1e-3", "abc", "1.", ".5", "1,000", ""):
            with self.assertRaises(ValueError):
                d(bad)
        with self.assertRaises(StrictTypeError):
            d(100.03)

    def test_round_half_even(self):
        cases = {(1, 2): 0, (3, 2): 2, (5, 2): 2, (-1, 2): 0, (-3, 2): -2,
                 (-5, 2): -2, (7, 3): 2, (-7, 3): -2, (8, 3): 3, (0, 5): 0}
        for (n, d), want in cases.items():
            self.assertEqual(div_round_half_even(n, d), want, (n, d))
        rng = random.Random(2)
        for _ in range(2000):
            n, d = rng.randint(-10**6, 10**6), rng.randint(1, 1000)
            self.assertEqual(div_round_half_even(n, d), round(Fraction(n, d)))


class RadicalRatioTests(unittest.TestCase):
    def test_document_example(self):
        rho = RadicalRatio.ratio(45, 2300)  # 45 / sqrt(2300)
        self.assertTrue(rho > Rational(4, 5))
        self.assertTrue(rho < Rational(19, 20))
        self.assertFalse(rho.is_rational())
        lo, hi = rho.bracket(10**12)
        self.assertTrue(lo < hi and hi - lo <= Rational(1, 10**12))
        self.assertAlmostEqual(rho.to_float(), 45 / 2300 ** 0.5, places=15)

    def test_ordering_matches_sign_and_square(self):
        rng = random.Random(3)
        vals = [RadicalRatio.from_rational(rand_rational(rng, 12)[0]) for _ in range(60)]
        vals += [RadicalRatio.sqrt_of(abs(rand_rational(rng, 12)[0])) for _ in range(60)]
        vals += [-v for v in vals]
        for a in vals:
            for b in rng.sample(vals, 12):
                fa, fb = a.to_float(), b.to_float()
                if abs(fa - fb) > 1e-9 * max(1.0, abs(fa)):
                    self.assertEqual(a < b, fa < fb)
                    self.assertEqual(a > b, fa > fb)
                self.assertEqual(a == b, a.compare(b) is Ordering.EQUAL)

    def test_closed_under_mul_div(self):
        s2, s8 = RadicalRatio.sqrt_of(2), RadicalRatio.sqrt_of(8)
        self.assertEqual(s2 * s8, 4)
        self.assertEqual((s2 * s8).to_rational(), Rational(4))
        self.assertEqual(s8 / s2, 2)
        self.assertEqual(-s2 * s2, -2)
        self.assertEqual(1 / s2, RadicalRatio.sqrt_of(Rational(1, 2)))
        self.assertFalse(hasattr(s2, "__add__"))
        with self.assertRaises(ZeroDivisionError):
            s2 / RadicalRatio.from_rational(0)
        with self.assertRaises(UndefinedError):
            s2.to_rational()
        with self.assertRaises(UndefinedError):
            RadicalRatio.sqrt_of(-1)
        with self.assertRaises(StrictTypeError):
            s2 * 1.5
        with self.assertRaises(StrictTypeError):
            s2 > 1.4

    def test_equal_values_hash_equally(self):
        one = RadicalRatio.from_rational(1)
        self.assertEqual(one, 1)
        self.assertEqual(hash(one), hash(1))
        self.assertEqual(len({one, 1, Rational(1)}), 1)
        self.assertEqual({1: "present"}.get(one), "present")
        half = RadicalRatio.sqrt_of(Rational(1, 4))
        self.assertEqual(hash(half), hash(Rational(1, 2)))
        self.assertEqual(hash(-half), hash(Rational(-1, 2)))
        self.assertEqual(hash(RadicalRatio.from_rational(0)), hash(0))
        s2 = RadicalRatio.sqrt_of(2)
        self.assertEqual(hash(s2), hash(RadicalRatio.ratio(2, 2)))  # 2/sqrt(2) == sqrt(2)
        self.assertEqual(s2, RadicalRatio.ratio(2, 2))

    def test_to_float_survives_extreme_squares(self):
        big = RadicalRatio.sqrt_of(Rational(10**400))
        small = RadicalRatio.sqrt_of(Rational(1, 10**400))
        self.assertEqual(big.to_float(), 1e200)
        self.assertEqual(small.to_float(), 1e-200)
        self.assertEqual((-big).to_float(), -1e200)
        self.assertEqual(RadicalRatio.from_rational(0).to_float(), 0.0)
        rng = random.Random(56)
        for _ in range(500):
            r = Rational(rng.randint(1, 10**12), rng.randint(1, 10**12))
            got = RadicalRatio.sqrt_of(r).to_float()
            self.assertAlmostEqual(got / (r.num / r.den) ** 0.5, 1.0, places=14)
            exact = RadicalRatio.from_rational(r)       # sqrt(r^2) == r
            self.assertEqual(exact.to_float(), r.to_float())

    def test_bracket_is_certified(self):
        rng = random.Random(4)
        for _ in range(300):
            r, _ = rand_rational(rng, 30)
            v = RadicalRatio.sqrt_of(abs(r)) * rng.choice((-1, 1))
            res = rng.choice((1, 10, 10**6, 10**20))
            lo, hi = v.bracket(res)
            self.assertTrue(lo <= hi and hi - lo <= Rational(1, res))
            self.assertTrue(RadicalRatio.from_rational(lo) <= v <= RadicalRatio.from_rational(hi))
        self.assertEqual(RadicalRatio.sqrt_of(Rational(9, 4)).bracket(1000),
                         (Rational(3, 2), Rational(3, 2)))


if __name__ == "__main__":
    unittest.main()
