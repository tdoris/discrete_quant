import math
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import (BitSource, Budget, BudgetExceeded, DomainError, Ordering, Q, ResourceLimit,
                      StrictTypeError, bit_size, from_float_exact, parse_decimal)
from discrete_quant.dcm.scalar import Algebraic, Interval, Real, compare, computable, decide, enclose, sign
from discrete_quant.dcm.scalar import qpoly, semiring, symbolic as S
from discrete_quant.dcm.scalar.algebraic import nth_root, sqrt
from discrete_quant.dcm.scalar.modular import (Fixed, Mod, Overflow, checked, checked_sum, crt, egcd, exact_div,
                                factorise, inv_mod, is_prime, next_prime, ntt_prime,
                                primitive_root, rational_reconstruct, round_fraction,
                                with_fallback)


class CoreTest(unittest.TestCase):
    def test_strict_coercion(self):
        self.assertEqual(Q("0.1"), F(1, 10))
        self.assertEqual(Q("-12.50e-1"), F(-5, 4))
        self.assertEqual(Q("3/7"), F(3, 7))
        self.assertEqual(parse_decimal("1e3"), 1000)
        for bad in (0.1, True, None, 1 + 0j):
            with self.assertRaises(StrictTypeError):
                Q(bad)
        for bad in ("nan", "1.", "", "1/0", "0x10"):
            with self.assertRaises(DomainError):
                Q(bad)

    def test_decimal_text_is_not_the_float(self):
        self.assertNotEqual(Q("0.1"), from_float_exact(0.1))
        self.assertEqual(from_float_exact(0.5), F(1, 2))

    def test_budget(self):
        b = Budget(steps=2, bits=8)
        b.spend()
        b.spend()
        with self.assertRaises(BudgetExceeded):
            b.spend()
        b.check(255)
        with self.assertRaises(BudgetExceeded):
            b.check(256)
        with self.assertRaises(BudgetExceeded):
            b.check(F(1, 1 << 9))

    def test_bit_source_reproducible_and_replayable(self):
        a, b = BitSource(7), BitSource(7)
        xs = [a.bits(13) for _ in range(50)]
        self.assertEqual(xs, [b.bits(13) for _ in range(50)])
        self.assertNotEqual(xs, [BitSource(8).bits(13) for _ in range(50)])
        r = BitSource.replay(a.recorded())
        self.assertEqual(xs, [r.bits(13) for _ in range(50)])
        with self.assertRaises(BudgetExceeded):
            r.bit()
        ones = sum(BitSource("x").bit() for _ in range(1))
        self.assertIn(ones, (0, 1))
        s = BitSource(1)
        total = sum(s.bit() for _ in range(20000))
        self.assertTrue(9600 < total < 10400)

    def test_bit_size(self):
        self.assertEqual(bit_size([F(1, 2), 255]), 1 + 2 + 8)


class ModularTest(unittest.TestCase):
    def test_egcd_and_inverse(self):
        for a in range(-20, 21):
            for b in range(-20, 21):
                g, x, y = egcd(a, b)
                self.assertEqual(g, math.gcd(a, b))
                self.assertEqual(a * x + b * y, g)
        self.assertEqual(inv_mod(3, 7), 5)
        with self.assertRaises(DomainError):
            inv_mod(6, 9)
        self.assertEqual(exact_div(-12, 4), -3)
        with self.assertRaises(DomainError):
            exact_div(7, 2)

    def test_primes(self):
        sieve = [n for n in range(2, 2000) if all(n % d for d in range(2, int(n ** 0.5) + 1))]
        self.assertEqual([n for n in range(2000) if is_prime(n)], sieve)
        self.assertTrue(is_prime(2 ** 61 - 1))
        self.assertFalse(is_prime(3215031751))  # strong pseudoprime to 2, 3, 5, 7
        self.assertEqual(next_prime(100), 101)
        self.assertEqual(factorise(360), {2: 3, 3: 2, 5: 1})
        p = ntt_prime(1 << 10, above=10 ** 6)
        self.assertTrue(is_prime(p) and (p - 1) % 1024 == 0 and p > 10 ** 6)
        g = primitive_root(p)
        self.assertTrue(all(pow(g, (p - 1) // q, p) != 1 for q in factorise(p - 1)))
        self.assertEqual(pow(g, p - 1, p), 1)
        self.assertEqual(sorted(pow(primitive_root(17), k, 17) for k in range(16)), list(range(1, 17)))

    def test_crt_and_reconstruction(self):
        x, m = crt([2, 3, 2], [3, 5, 7])
        self.assertEqual((x, m), (23, 105))
        with self.assertRaises(DomainError):
            crt([1, 2], [4, 6])
        p = 1000003
        for frac in (F(3, 7), F(-22, 9), F(0), F(500, 1), F(-1, 700)):
            a = frac.numerator * inv_mod(frac.denominator, p) % p
            self.assertEqual(rational_reconstruct(a, p), frac)
        # a fraction too large for the modulus is not returned as a wrong value
        big = F(123456, 7919)
        a = big.numerator * inv_mod(big.denominator, p) % p
        self.assertNotEqual(rational_reconstruct(a, p), big)

    def test_mod_type(self):
        a, b = Mod(5, 7), Mod(3, 7)
        self.assertEqual(a + b, Mod(1, 7))
        self.assertEqual(a * b, Mod(1, 7))
        self.assertNotEqual(a * b, 1)   # an int is not a residue
        self.assertEqual(a / b, Mod(4, 7))
        self.assertEqual(a ** -1, Mod(3, 7))
        with self.assertRaises(DomainError):
            a + Mod(1, 5)
        with self.assertRaises(DomainError):
            Mod(2, 4).inverse()
        with self.assertRaises(StrictTypeError):
            a < b

    def test_fixed_point(self):
        x = Fixed.of("12.34", 100)
        self.assertEqual(x.units, 1234)
        with self.assertRaises(DomainError):
            x.rescale(10)
        self.assertEqual(x.rescale(10, "half_even").units, 123)
        self.assertEqual(Fixed(125, 100).rescale(10, "half_even").units, 12)
        self.assertEqual(Fixed(135, 100).rescale(10, "half_even").units, 14)
        self.assertEqual(Fixed(-125, 100).rescale(10, "floor").units, -13)
        self.assertEqual(Fixed(-125, 100).rescale(10, "toward_zero").units, -12)
        self.assertEqual(x.rescale(1000).units, 12340)
        self.assertEqual((x * Fixed(5, 10)).value, F(617, 100))
        with self.assertRaises(DomainError):
            x + Fixed(1, 10)
        self.assertEqual(round_fraction(F(5, 2), "half_even"), (2, False))
        self.assertEqual(round_fraction(F(-5, 2), "ceil"), (-2, False))

    def test_checked_integers(self):
        self.assertEqual(checked(2 ** 63 - 1), 2 ** 63 - 1)
        with self.assertRaises(Overflow):
            checked(2 ** 63)
        with self.assertRaises(Overflow):
            checked_sum([2 ** 62, 2 ** 62])
        values = [2 ** 62, 2 ** 62, 5]
        self.assertEqual(with_fallback(lambda: checked_sum(values), lambda: sum(values)),
                         (2 ** 63 + 5, True))
        self.assertEqual(with_fallback(lambda: checked_sum([1, 2]), lambda: 3), (3, False))


class IntervalTest(unittest.TestCase):
    def test_arithmetic_encloses(self):
        a, b = Interval(-1, 2), Interval(F(1, 2), 3)
        pts_a = [F(-1), F(0), F(1, 3), F(2)]
        pts_b = [F(1, 2), F(1), F(3)]
        for x in pts_a:
            for y in pts_b:
                self.assertTrue((a + b).contains(x + y))
                self.assertTrue((a - b).contains(x - y))
                self.assertTrue((a * b).contains(x * y))
                self.assertTrue((a / b).contains(x / y))
            self.assertTrue((a ** 2).contains(x ** 2))
            self.assertTrue((a ** 3).contains(x ** 3))
        self.assertEqual((a ** 2).lo, 0)
        with self.assertRaises(DomainError):
            b / a

    def test_rounding_is_outward(self):
        iv = Interval(F(1, 3), F(2, 3)).round_out(4)
        self.assertEqual(iv, Interval(F(5, 16), F(11, 16)))
        s = Interval(2).sqrt(20)
        self.assertTrue(s.lo ** 2 <= 2 <= s.hi ** 2 and s.width <= F(1, 1 << 20))
        self.assertEqual(Interval(F(9, 4)).sqrt(8), Interval(F(3, 2)))
        self.assertIsNone(Interval(-1, 1).sign())


class PolyTest(unittest.TestCase):
    def test_division_gcd_resultant(self):
        p = qpoly.norm([-1, 0, 1])       # x^2 - 1
        q = qpoly.norm([1, 1])           # x + 1
        quo, rem = qpoly.divmod_(p, q)
        self.assertEqual((quo, rem), (qpoly.norm([-1, 1]), ()))
        self.assertEqual(qpoly.gcd(p, qpoly.mul(q, q)), q)
        self.assertEqual(qpoly.resultant(p, q), 0)
        # res(x^2 - 2, x - 3) = 3^2 - 2
        self.assertEqual(qpoly.resultant(qpoly.norm([-2, 0, 1]), qpoly.norm([-3, 1])), 7)
        self.assertEqual(qpoly.resultant(qpoly.norm([-3, 1]), qpoly.norm([-2, 0, 1])), 7)
        self.assertEqual(qpoly.interpolate([(0, 1), (1, 3), (2, 7)]), qpoly.norm([1, 1, 1]))

    def test_isolation(self):
        # (x-1)^2 (x+2) (x^2-2) (x^2+1)
        p = qpoly.norm([1])
        for f in ([-1, 1], [-1, 1], [2, 1], [-2, 0, 1], [1, 0, 1]):
            p = qpoly.mul(p, qpoly.norm(f))
        ivs = qpoly.isolate(p)
        self.assertEqual(len(ivs), 4)
        approx = [float((lo + hi) / 2) for lo, hi in ivs]
        self.assertEqual(approx, sorted(approx))
        self.assertEqual(qpoly.isolate(qpoly.norm([1, 0, 1])), [])
        # roots at -1, 0, 1 force bisection onto an exact root
        self.assertEqual(len(qpoly.isolate(qpoly.norm([0, -1, 0, 1]))), 3)


class AlgebraicTest(unittest.TestCase):
    def test_sqrt_identities(self):
        r2, r3, r6 = sqrt(2), sqrt(3), sqrt(6)
        self.assertTrue(r2 * r3 == r6)
        self.assertTrue(r2 * r2 == 2)
        self.assertTrue((r2 + r3) ** 2 == 5 + 2 * r6)
        self.assertTrue(sqrt(F(9, 4)) == F(3, 2))
        self.assertTrue(r2 / r2 == 1)
        self.assertTrue(1 / (r2 - 1) == r2 + 1)
        self.assertTrue(r2 - r2 == 0)
        self.assertEqual((r2 - r2).sign(), 0)

    def test_order(self):
        r2, r3 = sqrt(2), sqrt(3)
        self.assertTrue(r2 < r3 and r3 > r2 and r2 <= r2 and -r3 < -r2)
        self.assertTrue(F(1414, 1000) < r2 < F(1415, 1000))
        # nearly equal: sqrt(2) + sqrt(3) against sqrt(5 + 2 sqrt 6)
        a = r2 + r3
        b = (5 + 2 * sqrt(6)).sqrt()
        self.assertIs(a.compare(b), Ordering.EQUAL)
        c = a + F(1, 10 ** 30)
        self.assertIs(c.compare(b), Ordering.GREATER)

    def test_roots(self):
        golden = Algebraic.root([-1, -1, 1], 1, 2)
        self.assertTrue(golden * golden == golden + 1)
        self.assertTrue(golden == (1 + sqrt(5)) / 2)
        roots = Algebraic.roots([-2, 0, 1])
        self.assertTrue(roots[0] == -sqrt(2) and roots[1] == sqrt(2))
        self.assertTrue(nth_root(2, 3) ** 3 == 2)
        self.assertTrue(nth_root(-8, 3) == -2)
        self.assertTrue(nth_root(F(16, 81), 4) == F(2, 3))
        with self.assertRaises(DomainError):
            sqrt(-1)
        with self.assertRaises(DomainError):
            Algebraic.of(0).reciprocal()
        with self.assertRaises(DomainError):
            Algebraic.root([-2, 0, 1], -2, 2)

    def test_enclosure(self):
        iv = sqrt(2).enclosure(F(1, 10 ** 20))
        self.assertTrue(iv.lo ** 2 < 2 < iv.hi ** 2 and iv.width <= F(1, 10 ** 20))

    def test_not_hashable(self):
        with self.assertRaises(TypeError):
            hash(sqrt(2))


class RealTest(unittest.TestCase):
    def assertClose(self, real, value, k=60):
        iv = real.enclose(k)
        self.assertLessEqual(iv.width, F(1, 1 << k))
        self.assertTrue(abs(float(iv.midpoint) - value) <= 1e-12 * max(1.0, abs(value)),
                        (float(iv.midpoint), value))

    def test_elementary_functions(self):
        for x in (F(0), F(1), F(-1), F(1, 3), F(10), F(-25, 2), F(100)):
            self.assertClose(computable.exp(x), math.exp(float(x)))
        for x in (F(1), F(2), F(1, 1000), F(123456789), F(3, 2), F(2, 3)):
            self.assertClose(computable.log(x), math.log(float(x)))
        for x in (F(0), F(1), F(-7, 3), F(20)):
            self.assertClose(computable.sin(x), math.sin(float(x)))
            self.assertClose(computable.cos(x), math.cos(float(x)))
        self.assertClose(computable.pi, math.pi)
        self.assertClose(computable.sqrt(2), math.sqrt(2))
        self.assertClose(computable.power(2, F(1, 2)), math.sqrt(2))
        self.assertClose(computable.log2(1024), 10.0)
        self.assertClose(computable.exp(computable.log(7)), 7.0)
        self.assertClose(computable.sin(computable.pi), 0.0)

    def test_enclosures_nest_around_known_values(self):
        e = computable.exp(1)
        for k in (1, 8, 64, 300):
            iv = e.enclose(k)
            self.assertLessEqual(iv.width, F(1, 1 << k))
            # e lies strictly between consecutive partial-sum bounds
            lower = sum(F(1, math.factorial(i)) for i in range(120))
            self.assertTrue(iv.lo <= lower <= iv.hi + F(1, math.factorial(119)))
        with self.assertRaises(DomainError):
            computable.log(-1).enclose(4)
        with self.assertRaises(DomainError):
            computable.sqrt(-1).enclose(4)

    def test_compare(self):
        self.assertIs(compare(computable.pi, F(22, 7)).ordering, Ordering.LESS)
        self.assertIs(compare(computable.pi, F(355, 113)).ordering, Ordering.LESS)
        self.assertIs(compare(computable.exp(1), sqrt(7)).ordering, Ordering.GREATER)
        # equal values are never declared equal from enclosures
        c = compare(computable.exp(computable.log(2)), 2, Budget(precision=64))
        self.assertIs(c.ordering, Ordering.UNDETERMINED)
        self.assertTrue(c.evidence[0].contains(2))
        with self.assertRaises(Exception):
            decide(computable.sqrt(2) ** 2, 2, Budget(precision=32))
        # separated only at high precision
        tiny = F(1, 1 << 200)
        self.assertIs(compare(computable.sqrt(2) ** 2 + tiny, 2, Budget(precision=32)).ordering,
                      Ordering.UNDETERMINED)
        self.assertIs(compare(computable.sqrt(2) ** 2 + tiny, 2, Budget(precision=256)).ordering,
                      Ordering.GREATER)
        self.assertIs(compare(F(1, 3), F(2, 6)).ordering, Ordering.EQUAL)
        self.assertIs(sign(sqrt(2) - F(3, 2)).ordering, Ordering.LESS)
        with self.assertRaises(StrictTypeError):
            computable.pi == computable.pi
        with self.assertRaises(StrictTypeError):
            compare(0.5, 1)

    def test_reciprocal_of_zero_is_unresolved(self):
        zero = computable.sqrt(2) ** 2 - 2
        c = compare(1 / zero, 0)
        self.assertIs(c.ordering, Ordering.UNDETERMINED)

    def test_enclose(self):
        iv = enclose(sqrt(F(17, 23)), F(1, 10000))
        self.assertTrue(F(8597, 10000) < iv.lo and iv.hi < F(8598, 10000) or iv.width <= F(1, 10000))
        self.assertTrue(iv.lo ** 2 <= F(17, 23) <= iv.hi ** 2)
        self.assertIsInstance(enclose(computable.pi, F(1, 1 << 300), Budget(precision=64)),
                              ResourceLimit)
        self.assertEqual(enclose(F(1, 3), F(1, 2)), Interval(F(1, 3)))


class SymbolicTest(unittest.TestCase):
    def test_structure_and_simplification(self):
        x, y = S.symbols("x y")
        self.assertEqual(x + y, y + x)
        self.assertEqual(x + x, 2 * x)
        self.assertEqual(x * x * x, x ** 3)
        self.assertEqual((x + 1) - (x + 1), S.Const(0))
        self.assertEqual(2 * (x * 3), 6 * x)
        self.assertEqual(S.free_symbols(x * S.exp(y) + 1), {"x", "y"})
        self.assertEqual(hash(x + y), hash(y + x))
        with self.assertRaises(StrictTypeError):
            x + 0.5

    def test_diff_and_subs(self):
        x, y = S.symbols("x y")
        self.assertEqual(S.diff(x ** 3 + 2 * x, x), 3 * x ** 2 + 2)
        self.assertEqual(S.diff(x * y, x), y)
        self.assertEqual(S.diff(S.exp(x * x), x), 2 * x * S.exp(x * x))
        self.assertEqual(S.diff(S.log(x), x), x ** -1)
        self.assertEqual(S.diff(S.sin(x), x), S.cos(x))
        self.assertEqual(S.subs(x ** 2 + y, {x: 3, "y": F(1, 2)}), S.Const(F(19, 2)))
        d = S.diff(S.sqrt(x), x)
        self.assertTrue(S.evaluate(d, {x: 4}) == F(1, 4))

    def test_evaluation_types(self):
        x = S.Sym("x")
        self.assertEqual(S.evaluate((x + 1) / (x - 1), {x: 3}), 2)
        self.assertIsInstance(S.evaluate(x ** 2, {x: F(1, 2)}), F)
        r = S.evaluate(S.sqrt(x) * S.sqrt(x), {x: 2})
        self.assertEqual(r, 2)
        v = S.evaluate(S.sqrt(F(17, 23)))
        self.assertIsInstance(v, Algebraic)
        e = S.evaluate(S.exp(x) * S.pi, {x: 1})
        self.assertIsInstance(e, Real)
        self.assertAlmostEqual(float(e.enclose(60).midpoint), math.e * math.pi, places=12)
        with self.assertRaises(DomainError):
            S.evaluate(1 / x, {x: 0})
        with self.assertRaises(DomainError):
            S.evaluate(S.log(x), {x: -1})
        with self.assertRaises(DomainError):
            S.evaluate(S.sqrt(x), {x: -1})
        with self.assertRaises(DomainError):
            S.evaluate(x)
        self.assertIs(compare(S.sqrt(2) + S.sqrt(3), S.sqrt(5 + 2 * S.sqrt(6))).ordering,
                      Ordering.EQUAL)


class SemiringTest(unittest.TestCase):
    def test_laws(self):
        samples = {
            "counting": [0, 1, 2, 5],
            "boolean": [False, True],
            "min-plus": [semiring.INF, 0, 1, F(-3, 2), 7],
            "max-product": [0, 1, F(1, 2), 3],
            "non-negative rational": [F(0), F(1), F(2, 3), F(5)],
            "integer": [0, 1, -2, 3],
            "rational": [F(0), F(1), F(-2, 3), F(5, 7)],
        }
        for sr in semiring.ALL:
            self.assertEqual(semiring.check_laws(sr, samples[sr.name]), [], sr.name)
        m = semiring.modular(7)
        self.assertEqual(semiring.check_laws(m, [Mod(k, 7) for k in (0, 1, 3, 6)]), [])
        self.assertTrue(m.has_division)
        self.assertFalse(semiring.modular(6).has_division)

    def test_capabilities(self):
        with self.assertRaises(DomainError):
            semiring.COUNTING.neg(1)
        with self.assertRaises(DomainError):
            semiring.INTEGER.div(1, 2)
        self.assertEqual(semiring.RATIONAL.div(F(1), F(2)), F(1, 2))
        with self.assertRaises(StrictTypeError):
            semiring.COUNTING.check(-1)
        with self.assertRaises(StrictTypeError):
            semiring.BOOLEAN.check(1)
        self.assertEqual(semiring.MIN_PLUS.sum([]), semiring.INF)
        self.assertEqual(semiring.COUNTING.product([]), 1)


if __name__ == "__main__":
    unittest.main()
