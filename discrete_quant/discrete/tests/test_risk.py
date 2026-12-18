import random
import unittest
from fractions import Fraction

from discrete_quant.discrete import (
    GramAccumulator, Moments, Ordering, RadicalRatio, Rational, StrictTypeError,
    UndefinedError, compare_portfolio_variance, diagonal_target, historical_es,
    historical_var, ols, psd_check, quadratic_form, scenario_pnl, shrink,
    solve_exact, volatility_within_budget,
)

R = Rational


def rand_rows(rng, n, m, bound=10**6):
    return [[rng.randint(-bound, bound) for _ in range(m)] for _ in range(n)]


def frac_det(a):
    if not a:
        return Fraction(1)
    return sum((-1) ** j * a[0][j] * frac_det([r[:j] + r[j + 1:] for r in a[1:]])
               for j in range(len(a)))


def frac_cov(rows):
    n, m = len(rows), len(rows[0])
    mean = [Fraction(sum(r[j] for r in rows), n) for j in range(m)]
    return [[sum((r[i] - mean[i]) * (r[j] - mean[j]) for r in rows) / (n - 1)
             for j in range(m)] for i in range(m)]


class GramTests(unittest.TestCase):
    def test_covariance_matches_fraction_oracle(self):
        rng = random.Random(41)
        for _ in range(20):
            rows = rand_rows(rng, rng.randint(2, 30), rng.randint(1, 6))
            acc = GramAccumulator.from_rows(rows)
            cov = acc.covariance()
            want = frac_cov(rows)
            for i in range(acc.m):
                for j in range(acc.m):
                    self.assertEqual(cov[i][j].as_fraction(), want[i][j])

    def test_k_is_symmetric_and_psd_on_common_rows(self):
        rng = random.Random(42)
        for _ in range(30):
            n, m = rng.randint(2, 12), rng.randint(1, 8)
            acc = GramAccumulator.from_rows(rand_rows(rng, n, m, bound=50))
            k = acc.K()
            for i in range(m):
                for j in range(m):
                    self.assertEqual(k[i][j], k[j][i])
            res = psd_check(k)
            self.assertTrue(res.is_psd)
            self.assertLessEqual(res.rank, min(m, n - 1))
            for _ in range(20):
                v = [rng.randint(-9, 9) for _ in range(m)]
                self.assertGreaterEqual(quadratic_form(k, v), 0)

    def test_quadratic_form_matches_direct_portfolio_returns(self):
        rng = random.Random(43)
        rows = rand_rows(rng, 60, 5)
        acc = GramAccumulator.from_rows(rows)
        scale, wden = 10**6, 1000
        for _ in range(50):
            v = [rng.randint(-2000, 2000) for _ in range(5)]
            z = [sum(vi * x for vi, x in zip(v, row)) for row in rows]
            direct = Moments.from_pairs(z, z)
            n = len(rows)
            self.assertEqual(quadratic_form(acc.K(), v), n * sum(t * t for t in z) - sum(z) ** 2)
            self.assertEqual(acc.portfolio_variance(v, wden, scale),
                             direct.variance_x(scale * wden))
            self.assertEqual(acc.portfolio_volatility(v, wden, scale),
                             direct.volatility_x(scale * wden))

    def test_per_instrument_scales(self):
        rng = random.Random(44)
        rows = rand_rows(rng, 25, 3, bound=1000)
        scales = [10, 300, 7]
        acc = GramAccumulator.from_rows(rows)
        frows = [[Fraction(x, s) for x, s in zip(row, scales)] for row in rows]
        want = frac_cov(frows)
        cov = acc.covariance(scales)
        for i in range(3):
            for j in range(3):
                self.assertEqual(cov[i][j].as_fraction(), want[i][j])
        v = [3, -5, 2]
        direct = sum(v[i] * v[j] * want[i][j] for i in range(3) for j in range(3))
        self.assertEqual(acc.portfolio_variance(v, 4, scales).as_fraction(), direct / 16)

    def test_merge_remove_and_pair_moments(self):
        rng = random.Random(45)
        rows = rand_rows(rng, 200, 4)
        whole = GramAccumulator.from_rows(rows)
        blocks = [GramAccumulator.from_rows(rows[i:i + 37]) for i in range(0, 200, 37)]
        rng.shuffle(blocks)
        merged = blocks[0]
        for b in blocks[1:]:
            merged = merged + b
        self.assertEqual(merged, whole)
        shuffled = rows[:]
        rng.shuffle(shuffled)
        self.assertEqual(GramAccumulator.from_rows(shuffled), whole)
        rolling = GramAccumulator.from_rows(rows[:50])
        for i in range(50, 200):
            rolling.update(rows[i])
            rolling.remove(rows[i - 50])
        self.assertEqual(rolling, GramAccumulator.from_rows(rows[150:]))
        cols = list(zip(*rows))
        self.assertEqual(GramAccumulator.from_columns(cols), whole)
        self.assertEqual(whole.pair_moments(1, 3), Moments.from_pairs(cols[1], cols[3]))

    def test_strict_and_undefined(self):
        acc = GramAccumulator(2)
        for bad in ([1.0, 2], [1, True], [1], [1, 2, 3]):
            with self.assertRaises((StrictTypeError, ValueError)):
                acc.update(bad)
        self.assertEqual(acc.n, 0)
        acc.update([1, 2])
        with self.assertRaises(UndefinedError):
            acc.covariance()
        with self.assertRaises(UndefinedError):
            acc.portfolio_variance([1, 1])
        acc.update([2, 5])
        with self.assertRaises(StrictTypeError):
            acc.portfolio_variance([0.5, 0.5])
        with self.assertRaises(ValueError):
            GramAccumulator(3).merge(acc)

    def test_matrix_helpers_reject_floats_and_fixed_width_ints(self):
        class FixedWidth(int):   # stands in for numpy.int64: an int that is not a Python int
            pass

        for bad in (0.5, True, FixedWidth(3)):
            with self.assertRaises(StrictTypeError):
                quadratic_form([[bad]], [2])
            with self.assertRaises(StrictTypeError):
                quadratic_form([[1, 0], [0, bad]], [0, 0])   # even where the weight is zero
            with self.assertRaises(StrictTypeError):
                diagonal_target([[bad]])
            with self.assertRaises(StrictTypeError):
                shrink([[bad]], [[R(1)]], R(1, 2))
            with self.assertRaises(StrictTypeError):
                shrink([[R(1)]], [[bad]], R(1, 2))
            with self.assertRaises(StrictTypeError):
                psd_check([[bad]])
        with self.assertRaises(ValueError):
            quadratic_form([[1, 2]], [1])
        self.assertEqual(quadratic_form([[R(1, 2), 0], [0, 3]], [2, 1]), 5)

    def test_float_assigned_to_accumulator_state_is_rejected(self):
        for corrupt in (lambda a: setattr(a, "n", 3.0),
                        lambda a: a.s.__setitem__(0, 1.5),
                        lambda a: a.q[1].__setitem__(0, 2.0)):
            acc = GramAccumulator.from_rows([[1, 2], [3, 5], [4, 4]])
            corrupt(acc)
            for use in (acc.K, acc.covariance, lambda: acc.portfolio_variance([1, 1]),
                        lambda: ols(acc, 1, [0])):
                with self.assertRaises(StrictTypeError):
                    use()

    def test_variance_comparison_and_budget(self):
        rng = random.Random(46)
        rows = rand_rows(rng, 100, 4, bound=20000)
        acc = GramAccumulator.from_rows(rows)
        s = 10**6
        v1, v2 = [1, 1, 1, 1], [2, 2, 2, 2]
        self.assertIs(compare_portfolio_variance(acc, v1, v2, scales=s), Ordering.LESS)
        self.assertIs(compare_portfolio_variance(acc, v1, v2, 1, 2, scales=s), Ordering.EQUAL)
        self.assertIs(compare_portfolio_variance(acc, v2, v1, scales=s), Ordering.GREATER)
        vol = acc.portfolio_volatility(v1, 4, s) * RadicalRatio.sqrt_of(252)
        lo, hi = vol.bracket(10**9)
        self.assertTrue(volatility_within_budget(acc, v1, hi, 4, s, 252))
        if lo < hi:
            self.assertFalse(volatility_within_budget(acc, v1, lo, 4, s, 252))
        # a rational volatility is met exactly at its own level
        sq = GramAccumulator.from_rows([[0], [2]])   # variance 2; times 8 periods = 16 = 4^2
        self.assertEqual(sq.portfolio_variance([1]), 2)
        self.assertTrue(volatility_within_budget(sq, [1], 4, periods=8))
        self.assertFalse(volatility_within_budget(sq, [1], R(3999, 1000), periods=8))


class PsdTests(unittest.TestCase):
    def test_known_matrices(self):
        self.assertEqual(psd_check([[2, 1], [1, 2]]), (True, 2, True))
        self.assertEqual(psd_check([[1, 1], [1, 1]]), (True, 1, False))
        self.assertEqual(psd_check([[0, 0], [0, 0]]), (True, 0, False))
        self.assertEqual(psd_check([[0, 0], [0, 5]]), (True, 1, False))
        self.assertFalse(psd_check([[1, 2], [2, 1]]).is_psd)
        self.assertFalse(psd_check([[0, 1], [1, 0]]).is_psd)
        self.assertFalse(psd_check([[1, 0], [0, -1]]).is_psd)
        self.assertFalse(psd_check([[-1]]).is_psd)
        with self.assertRaises(ValueError):
            psd_check([[1, 2], [3, 1]])
        with self.assertRaises(StrictTypeError):
            psd_check([[1.0]])

    def test_zero_pivots_between_nonunit_pivots(self):
        self.assertEqual(psd_check([[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 5]]),
                         (True, 3, False))
        # a skipped index followed by coupled, non-unit pivots
        a = [[4, 0, 2, 2], [0, 0, 0, 0], [2, 0, 5, 1], [2, 0, 1, 6]]
        self.assertEqual(psd_check(a), (True, 3, False))
        a[3][3] = 1   # det of the active 3x3 block is exactly 0: still PSD, rank drops
        self.assertEqual(psd_check(a), (True, 2, False))
        a[3][3] = 0   # Schur complement goes negative: not PSD
        self.assertFalse(psd_check(a).is_psd)
        self.assertFalse(psd_check([[2, 0, 0], [0, 0, 1], [0, 1, 3]]).is_psd)

    def test_pairwise_deletion_can_break_psd(self):
        # each pairwise correlation is attainable, but not all three together
        c = [[R(1), R(9, 10), R(-9, 10)],
             [R(9, 10), R(1), R(9, 10)],
             [R(-9, 10), R(9, 10), R(1)]]
        self.assertFalse(psd_check(c).is_psd)

    def test_agrees_with_principal_minors(self):
        rng = random.Random(47)

        def det(a):
            if not a:
                return 1
            return sum((-1) ** j * a[0][j] * det([r[:j] + r[j + 1:] for r in a[1:]])
                       for j in range(len(a)))

        def psd_by_minors(a):
            m = len(a)
            for mask in range(1, 1 << m):
                idx = [i for i in range(m) if mask >> i & 1]
                if det([[a[i][j] for j in idx] for i in idx]) < 0:
                    return False
            return True

        seen = set()
        for _ in range(400):
            m = rng.randint(1, 4)
            if rng.random() < 0.5:   # a Gram matrix, possibly perturbed
                b = [[rng.randint(-3, 3) for _ in range(rng.randint(1, m))] for _ in range(m)]
                a = [[sum(x * y for x, y in zip(b[i], b[j])) for j in range(m)] for i in range(m)]
                if rng.random() < 0.5:
                    i = rng.randrange(m)
                    a[i][i] += rng.choice((-1, 1))
            else:
                a = [[0] * m for _ in range(m)]
                for i in range(m):
                    for j in range(i, m):
                        a[i][j] = a[j][i] = rng.randint(-2, 3)
            got = psd_check(a).is_psd
            self.assertEqual(got, psd_by_minors(a), a)
            seen.add(got)
        self.assertEqual(seen, {True, False})

    def test_singular_covariance_has_exact_rank(self):
        rng = random.Random(48)
        acc = GramAccumulator.from_rows(rand_rows(rng, 6, 10))  # n=6 < m=10
        res = psd_check(acc.covariance(10**6))
        self.assertEqual(res, (True, 5, False))

    def test_shrinkage_preserves_psd_and_restores_full_rank(self):
        rng = random.Random(49)
        acc = GramAccumulator.from_rows(rand_rows(rng, 5, 7, bound=1000))
        cov = acc.covariance(10**4)
        target = diagonal_target(cov)
        self.assertEqual(shrink(cov, target, 0), cov)
        self.assertEqual(shrink(cov, target, 1), target)
        for lam in (R(1, 10), R(1, 2), R(99, 100)):
            s = shrink(cov, target, lam)
            self.assertEqual(psd_check(s), (True, 7, True))
            self.assertEqual(s[0][0], cov[0][0])
            self.assertEqual(s[0][1], cov[0][1] * (1 - lam))
        for bad in (R(-1, 10), R(11, 10)):
            with self.assertRaises(ValueError):
                shrink(cov, target, bad)
        with self.assertRaises(StrictTypeError):
            shrink(cov, target, 0.5)


class SolveAndOlsTests(unittest.TestCase):
    def test_solve_matches_construction(self):
        rng = random.Random(50)
        seen = set()
        for _ in range(300):
            m = rng.randint(1, 5)
            a = [[R(rng.randint(-2, 2), rng.randint(1, 3)) for _ in range(m)] for _ in range(m)]
            x = [R(rng.randint(-9, 9), rng.randint(1, 7)) for _ in range(m)]
            b = [sum((a[i][j] * x[j] for j in range(m)), R(0)) for i in range(m)]
            singular = frac_det([[v.as_fraction() for v in row] for row in a]) == 0
            seen.add(singular)
            if singular:
                with self.assertRaises(UndefinedError):
                    solve_exact(a, b)
            else:
                self.assertEqual(solve_exact(a, b), x)
        self.assertEqual(seen, {True, False})

    def test_solve_needs_row_exchange_and_detects_singularity(self):
        self.assertEqual(solve_exact([[0, 1], [1, 0]], [3, 4]), [R(4), R(3)])
        # the exchange is needed at the second pivot, after a non-unit first pivot
        self.assertEqual(solve_exact([[2, 4, 1], [1, 2, 3], [3, 1, 2]], [7, 6, 6]),
                         [R(1), R(1), R(1)])
        with self.assertRaises(StrictTypeError):
            solve_exact([[1.0]], [1])
        with self.assertRaises(StrictTypeError):
            solve_exact([[1]], [0.5])
        with self.assertRaises(UndefinedError):
            solve_exact([[1, 2], [2, 4]], [1, 2])

    def test_ols_recovers_exact_linear_relation(self):
        rng = random.Random(51)
        cols = [[rng.randint(-1000, 1000) for _ in range(40)] for _ in range(3)]
        y = [3 * a - 2 * b + 5 * c + 7 for a, b, c in zip(*cols)]
        acc = GramAccumulator.from_columns(cols + [y])
        res = ols(acc, 3, [0, 1, 2])
        self.assertEqual(res.betas, [R(3), R(-2), R(5)])
        self.assertEqual(res.intercept, R(7))
        self.assertEqual(res.r_squared, R(1))

    def test_ols_single_regressor_is_the_moment_slope(self):
        rng = random.Random(52)
        x = [rng.randint(-10**6, 10**6) for _ in range(80)]
        y = [v // 3 + rng.randint(-10**5, 10**5) for v in x]
        acc = GramAccumulator.from_columns([x, y])
        res = ols(acc, 1, [0])
        m = Moments.from_pairs(x, y)
        self.assertEqual(res.betas, [m.slope()])
        self.assertEqual(res.r_squared, m.correlation().square)
        self.assertEqual(res.intercept, m.mean_y() - m.slope() * m.mean_x())
        # per-instrument scales rescale the slope and intercept exactly
        scaled = ols(acc, 1, [0], scales=[100, 10])
        self.assertEqual(scaled.betas, [m.slope() * 10])
        self.assertEqual(scaled.intercept, res.intercept / 10)
        self.assertEqual(scaled.r_squared, res.r_squared)

    def test_minimum_variance_hedge(self):
        rng = random.Random(53)
        x = [rng.randint(-20000, 20000) for _ in range(120)]
        y = [2 * v + rng.randint(-3000, 3000) for v in x]
        acc = GramAccumulator.from_columns([x, y])
        h = ols(acc, 1, [0]).betas[0]            # hedge ratio a/b
        a, b = h.num, h.den
        best = acc.portfolio_variance([-a, b], b)   # y - (a/b) x
        for da in (-1, 1):
            other = acc.portfolio_variance([-(a + da), b], b)
            self.assertGreater(other, best)

    def test_ols_undefined_cases(self):
        acc = GramAccumulator.from_columns([[1, 2, 3], [2, 4, 6], [1, 5, 2], [4, 4, 4]])
        with self.assertRaises(UndefinedError):
            ols(acc, 2, [0, 1])       # collinear regressors
        with self.assertRaises(UndefinedError):
            ols(acc, 3, [0])          # constant response
        with self.assertRaises(ValueError):
            ols(acc, 0, [0])


class ScenarioTests(unittest.TestCase):
    def test_scenario_pnl(self):
        pnl = scenario_pnl([100, -50], [[3, 4], [R(1, 2), -2], [0, 0]])
        self.assertEqual(pnl, [R(100), R(150), R(0)])
        with self.assertRaises(StrictTypeError):
            scenario_pnl([1.5], [[1]])
        with self.assertRaises(StrictTypeError):
            scenario_pnl([1], [[0.1]])
        with self.assertRaises(ValueError):
            scenario_pnl([1, 2], [[1]])

    def test_var_and_es_textbook_case(self):
        losses = list(range(1, 101))
        self.assertEqual(historical_var(losses, R(95, 100)), 95)
        self.assertEqual(historical_es(losses, R(95, 100)), R(98))   # mean of 96..100
        self.assertEqual(historical_var(losses, R(99, 100)), 99)
        self.assertEqual(historical_es(losses, R(99, 100)), 100)
        # fractional boundary: alpha*n = 97.5 -> k = 98, half weight on L_98
        self.assertEqual(historical_var(losses, R(975, 1000)), 98)
        self.assertEqual(historical_es(losses, R(975, 1000)),
                         (R(98, 2) + 99 + 100) / R(5, 2))

    def test_es_matches_replicated_scenario_oracle(self):
        rng = random.Random(54)
        for _ in range(200):
            n = rng.randint(1, 40)
            losses = [R(rng.randint(-10**6, 10**6), rng.randint(1, 50)) for _ in range(n)]
            den = rng.choice((2, 4, 10, 20, 40, 100, 200))
            alpha = R(rng.randint(1, den - 1), den)
            # replicate every scenario `den` times: the tail is then a whole
            # number of equally likely points
            expanded = sorted(x.as_fraction() for x in losses for _ in range(alpha.den))
            total = len(expanded)
            tail = total - alpha.num * (total // alpha.den)
            want_es = sum(expanded[total - tail:]) / tail
            es = historical_es(losses, alpha)
            var = historical_var(losses, alpha)
            self.assertEqual(es.as_fraction(), want_es)
            # VaR is the lower alpha-quantile: the last point at or below the tail boundary
            self.assertEqual(var.as_fraction(), expanded[total - tail - 1])
            self.assertGreaterEqual(es, var)
            self.assertLessEqual(es, max(losses))

    def test_invalid_inputs(self):
        for bad in (R(0), R(1), R(3, 2), 1, 0.95):
            with self.assertRaises(ValueError):
                historical_var([1, 2, 3], bad)
        with self.assertRaises(UndefinedError):
            historical_es([], R(1, 2))
        with self.assertRaises(StrictTypeError):
            historical_var([1.0, 2.0], R(1, 2))


if __name__ == "__main__":
    unittest.main()
