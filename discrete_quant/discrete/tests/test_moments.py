import random
import unittest
from fractions import Fraction

from discrete_quant.discrete import (
    Moments, Ordering, RadicalRatio, Rational, RollingMoments, StrictTypeError,
    UndefinedError, compare_correlation, compare_correlations, correlation_above,
    moment_bit_bounds,
)


def oracle(xs, ys):
    """Textbook definitions on Fractions, independent of the accumulator."""
    n = len(xs)
    mx, my = Fraction(sum(xs), n), Fraction(sum(ys), n)
    var_x = sum((x - mx) ** 2 for x in xs) / (n - 1)
    var_y = sum((y - my) ** 2 for y in ys) / (n - 1)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - 1)
    return mx, my, var_x, var_y, cov


def rand_series(rng, n, bound=2 * 10**6):
    xs = [rng.randint(-bound, bound) for _ in range(n)]
    ys = [x * rng.randint(-2, 3) + rng.randint(-bound, bound) for x in xs]
    return xs, ys


class DocumentExampleTests(unittest.TestCase):
    def setUp(self):
        self.m = Moments.from_pairs((1, 2, 3, 4, 5), (1, 3, 4, 4, 5))

    def test_sufficient_statistics(self):
        m = self.m
        self.assertEqual((m.n, m.sx, m.sy, m.qx, m.qy, m.qxy), (5, 15, 17, 55, 67, 60))
        self.assertEqual((m.A, m.B, m.C), (50, 46, 45))

    def test_readouts(self):
        m = self.m
        self.assertEqual(m.mean_x(), 3)
        self.assertEqual(m.mean_y(), Rational(17, 5))
        self.assertEqual(m.variance_x(), Rational(5, 2))
        self.assertEqual(m.variance_y(), Rational(23, 10))
        self.assertEqual(m.covariance(), Rational(9, 4))
        self.assertEqual(m.slope(), Rational(9, 10))
        self.assertEqual(m.correlation(), RadicalRatio.ratio(45, 2300))
        self.assertEqual(m.volatility_x() * m.volatility_x(), Rational(5, 2))

    def test_threshold_predicate(self):
        self.assertEqual(25 * 2025, 50625)
        self.assertEqual(16 * 2300, 36800)
        self.assertTrue(correlation_above(self.m, Rational(4, 5)))
        self.assertFalse(correlation_above(self.m, Rational(19, 20)))
        self.assertTrue(correlation_above(self.m, Rational(-1, 2)))
        self.assertTrue(correlation_above(self.m, 0))


class OracleAgreementTests(unittest.TestCase):
    def test_matches_fraction_oracle(self):
        rng = random.Random(11)
        for _ in range(150):
            xs, ys = rand_series(rng, rng.randint(2, 80))
            m = Moments.from_pairs(xs, ys)
            mx, my, var_x, var_y, cov = oracle(xs, ys)
            self.assertEqual(m.mean_x().as_fraction(), mx)
            self.assertEqual(m.mean_y().as_fraction(), my)
            self.assertEqual(m.variance_x().as_fraction(), var_x)
            self.assertEqual(m.variance_y().as_fraction(), var_y)
            self.assertEqual(m.covariance().as_fraction(), cov)
            self.assertLessEqual(m.C ** 2, m.A * m.B)  # Cauchy-Schwarz
            self.assertTrue(m.A >= 0 and m.B >= 0)
            if var_x and var_y:
                rho = m.correlation()
                self.assertEqual(rho.square.as_fraction(), cov * cov / (var_x * var_y))
                self.assertEqual(rho.sign, (cov > 0) - (cov < 0))
                self.assertEqual(m.slope().as_fraction(), cov / var_x)

    def test_scale_is_applied_only_at_readout(self):
        rng = random.Random(12)
        xs, ys = rand_series(rng, 50)
        sx, sy = 10**6, 10**4
        m = Moments.from_pairs(xs, ys)
        fx = [Fraction(x, sx) for x in xs]
        fy = [Fraction(y, sy) for y in ys]
        mx, my, var_x, var_y, cov = oracle(fx, fy)
        self.assertEqual(m.mean_x(sx).as_fraction(), mx)
        self.assertEqual(m.variance_x(sx).as_fraction(), var_x)
        self.assertEqual(m.variance_y(sy).as_fraction(), var_y)
        self.assertEqual(m.covariance(sx, sy).as_fraction(), cov)
        # correlation is invariant to positive rescaling of either series
        rescaled = Moments.from_pairs([7 * x for x in xs], [3 * y for y in ys])
        self.assertEqual(rescaled.correlation(), m.correlation())

    def test_predicate_agrees_with_exact_radical_and_certified_bracket(self):
        rng = random.Random(13)
        decisive = 0
        for _ in range(400):
            xs, ys = rand_series(rng, rng.randint(3, 30), bound=50)
            m = Moments.from_pairs(xs, ys)
            if not m.correlation_defined:
                continue
            rho = m.correlation()
            lo, hi = rho.bracket(10**30)
            for _ in range(8):
                t = Rational(rng.randint(-120, 120), 100)
                got = correlation_above(m, t)
                self.assertEqual(got, rho > t)
                self.assertEqual(got, compare_correlation(m, t) is Ordering.GREATER)
                if lo > t:
                    self.assertTrue(got)
                    decisive += 1
                elif hi < t:
                    self.assertFalse(got)
                    decisive += 1
        self.assertGreater(decisive, 2000)


class EdgeCaseTests(unittest.TestCase):
    def test_perfect_correlation_and_equality_branch(self):
        up = Moments.from_pairs(range(10), [3 * x + 7 for x in range(10)])
        down = Moments.from_pairs(range(10), [-3 * x for x in range(10)])
        self.assertEqual(up.correlation(), 1)
        self.assertEqual(down.correlation(), -1)
        self.assertFalse(correlation_above(up, 1))  # strict
        self.assertTrue(correlation_above(up, Rational(999999, 1000000)))
        self.assertIs(compare_correlation(up, 1), Ordering.EQUAL)
        self.assertFalse(correlation_above(down, -1))
        self.assertTrue(correlation_above(down, -2))
        self.assertIs(compare_correlation(down, -1), Ordering.EQUAL)
        self.assertFalse(correlation_above(down, Rational(-999, 1000)))

    def test_zero_correlation(self):
        m = Moments.from_pairs((-1, 0, 1), (1, 0, 1))
        self.assertEqual(m.C, 0)
        self.assertEqual(m.correlation(), 0)
        self.assertFalse(correlation_above(m, 0))
        self.assertTrue(correlation_above(m, Rational(-1, 10**9)))

    def test_negative_thresholds(self):
        m = Moments.from_pairs((1, 2, 3, 4, 5), (-1, -3, -4, -4, -5))  # rho = -45/sqrt(2300)
        self.assertTrue(correlation_above(m, Rational(-19, 20)))
        self.assertFalse(correlation_above(m, Rational(-4, 5)))
        self.assertFalse(correlation_above(m, 0))

    def test_comparing_two_correlations(self):
        strong = Moments.from_pairs((1, 2, 3, 4, 5), (1, 3, 4, 4, 5))
        weak = Moments.from_pairs((1, 2, 3, 4, 5), (2, 1, 4, 3, 5))
        neg = Moments.from_pairs((1, 2, 3, 4, 5), (-1, -3, -4, -4, -5))
        self.assertIs(compare_correlations(strong, weak), Ordering.GREATER)
        self.assertIs(compare_correlations(weak, strong), Ordering.LESS)
        self.assertIs(compare_correlations(neg, weak), Ordering.LESS)
        self.assertIs(compare_correlations(strong, strong.copy()), Ordering.EQUAL)

    def test_undefined_states_are_explicit(self):
        empty, one = Moments(), Moments.from_pairs([3], [4])
        with self.assertRaises(UndefinedError):
            empty.mean_x()
        self.assertEqual(one.mean_x(), 3)
        for m in (empty, one):
            for f in (m.variance_x, m.covariance, m.correlation, m.slope):
                with self.assertRaises(UndefinedError):
                    f()
        const = Moments.from_pairs((5, 5, 5, 5), (1, 2, 3, 4))
        self.assertFalse(const.correlation_defined)
        self.assertEqual(const.variance_x(), 0)
        self.assertEqual(const.covariance(), 0)
        for f in (const.correlation, const.slope,
                  lambda: correlation_above(const, 0)):
            with self.assertRaises(UndefinedError):
                f()

    def test_strict_inputs(self):
        m = Moments()
        for bad in ((1.0, 1), (1, 1.0), (True, 1), ("1", 1)):
            with self.assertRaises(StrictTypeError):
                m.update(*bad)
        self.assertEqual(m.n, 0)
        ok = Moments.from_pairs((1, 2, 3), (1, 2, 4))
        with self.assertRaises(StrictTypeError):
            correlation_above(ok, 0.8)
        with self.assertRaises(ValueError):
            Moments.from_pairs((1, 2), (1,))


class StateProtectionTests(unittest.TestCase):
    def test_float_assigned_to_state_is_rejected_before_arithmetic(self):
        for field in ("n", "sx", "sy", "qx", "qy", "qxy"):
            m = Moments.from_pairs((1, 2, 3, 4), (1, 3, 2, 5))
            setattr(m, field, float(getattr(m, field)))
            for use in (lambda: m.A, lambda: m.B, lambda: m.C, m.mean_x, m.variance_x,
                        m.covariance, m.correlation, m.slope,
                        lambda: correlation_above(m, Rational(1, 2)),
                        lambda: Moments().merge(m)):
                with self.assertRaises(StrictTypeError):
                    use()


class MergeRollingDeterminismTests(unittest.TestCase):
    def test_merge_is_order_and_partition_independent(self):
        rng = random.Random(14)
        xs, ys = rand_series(rng, 1000)
        whole = Moments.from_pairs(xs, ys)
        for _ in range(20):
            cuts = sorted(rng.sample(range(1, 1000), rng.randint(1, 30)))
            bounds = list(zip([0] + cuts, cuts + [1000]))
            blocks = [Moments.from_pairs(xs[a:b], ys[a:b]) for a, b in bounds]
            rng.shuffle(blocks)
            merged = Moments()
            for b in blocks:
                merged.merge(b)
            self.assertEqual(merged, whole)
            # tree reduction, as a parallel reducer would do
            while len(blocks) > 1:
                blocks = [blocks[i] + blocks[i + 1] if i + 1 < len(blocks) else blocks[i]
                          for i in range(0, len(blocks), 2)]
            self.assertEqual(blocks[0], whole)
        pairs = list(zip(xs, ys))
        rng.shuffle(pairs)
        self.assertEqual(Moments.from_pairs(*zip(*pairs)), whole)

    def test_rolling_equals_recomputation(self):
        rng = random.Random(15)
        xs, ys = rand_series(rng, 600)
        for window in (1, 2, 20, 250):
            roll = RollingMoments(window)
            for i, (x, y) in enumerate(zip(xs, ys)):
                roll.update(x, y)
                lo = max(0, i + 1 - window)
                self.assertEqual(roll.moments, Moments.from_pairs(xs[lo:i + 1], ys[lo:i + 1]))
                self.assertEqual(roll.full, i + 1 >= window)

    def test_remove_inverts_update(self):
        m = Moments.from_pairs((1, 2, 3), (4, 5, 7))
        before = m.copy()
        m.update(10**30, -10**30)
        m.remove(10**30, -10**30)
        self.assertEqual(m, before)
        with self.assertRaises(ValueError):
            Moments().remove(1, 1)

    def test_exact_where_float64_fails(self):
        # Large common offset: the naive one-pass float formula loses the
        # variance entirely; the integer accumulator is exact.
        offset = 10**9
        xs = [offset + d for d in (0, 1, 2, 3, 4)]
        m = Moments.from_pairs(xs, xs)
        self.assertEqual(m.variance_x(), Rational(5, 2))
        self.assertEqual(m.correlation(), 1)
        fx = [float(x) for x in xs]
        naive = (sum(v * v for v in fx) - sum(fx) ** 2 / 5) / 4
        self.assertNotEqual(naive, 2.5)


class CapacityTests(unittest.TestCase):
    def test_section_13_workload(self):
        b = moment_bit_bounds(10**6, 2 * 10**6)
        self.assertEqual(4 * 10**24, 10**12 * (2 * 10**6) ** 2)
        self.assertGreater(b.numerators, 63)    # 64-bit is insufficient
        self.assertLessEqual(b.numerators, 127)  # signed 128-bit holds A, B, C
        self.assertEqual(b.numerators, 82)
        self.assertEqual(b.predicate, 164)       # C^2 needs wider than 128-bit
        self.assertEqual((b.sums, b.squares), (41, 62))


if __name__ == "__main__":
    unittest.main()
