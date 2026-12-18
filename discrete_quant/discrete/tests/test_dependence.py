import math
import random
import unittest
from fractions import Fraction

from discrete_quant.discrete import (
    DIRECTIONS, MISSING, Bands, CountTable, CountTensor, Direction, Ordering,
    RadicalRatio, Rational, StrictTypeError, UndefinedError, compare_kendall,
    compare_mutual_information, direction, directional_agreement, kendall_counts,
    kendall_tau_b, lagged_table,
)

R = Rational
D, U, Z = Direction.DOWN, Direction.UP, Direction.UNCHANGED


def table_from(counts, xa=DIRECTIONS, ya=DIRECTIONS):
    t = CountTable(xa, ya)
    for i, row in enumerate(counts):
        for j, c in enumerate(row):
            t.counts[i][j] = c
    return t


def doc_table():
    # Section 05 synthetic table, rows X = down/unchanged/up
    return table_from([[240, 40, 40], [40, 180, 40], [40, 40, 340]])


def rand_table(rng, rows=3, cols=3, top=30):
    return table_from([[rng.randint(0, top) for _ in range(cols)] for _ in range(rows)],
                      tuple(range(rows)), tuple(range(cols)))


class SymbolTests(unittest.TestCase):
    def test_direction(self):
        self.assertEqual([direction(v) for v in (-3, 0, 7, R(-1, 9), R(1, 10**30))],
                         [D, Z, U, D, U])
        self.assertIs(direction(MISSING), MISSING)
        for bad in (0.0, -0.5, True, None, "up"):
            with self.assertRaises(StrictTypeError):
                direction(bad)

    def test_bands_use_exact_edges(self):
        b = Bands([R(-1, 100), 0, R(1, 100)])
        self.assertEqual(b.alphabet, (0, 1, 2, 3))
        self.assertEqual([b(v) for v in (R(-2, 100), R(-1, 100), R(-1, 1000), 0,
                                         R(1, 10**40), R(1, 100), 5)],
                         [0, 1, 1, 2, 2, 3, 3])
        self.assertIs(b(MISSING), MISSING)
        # 0.1 + 0.2 lands exactly on a 0.3 edge, which a float comparison misses
        edge = Bands([R(3, 10)])
        self.assertEqual(edge(R(1, 10) + R(2, 10)), 1)
        self.assertFalse(0.1 + 0.2 < 0.3 or 0.1 + 0.2 == 0.3)
        with self.assertRaises(StrictTypeError):
            b(0.005)
        for bad in ([], [1, 1], [2, 1]):
            with self.assertRaises(ValueError):
                Bands(bad)
        with self.assertRaises(StrictTypeError):
            Bands([0.01])


class DocumentExampleTests(unittest.TestCase):
    def test_counts_and_directional_agreement(self):
        t = doc_table()
        self.assertEqual(t.total, 1000)
        self.assertEqual(t.row_totals(), [320, 260, 420])
        self.assertEqual(t.column_totals(), [320, 260, 420])
        a = directional_agreement(t)
        self.assertEqual((a.same, a.opposite), (580, 80))
        self.assertEqual(a.value, R(25, 33))
        self.assertEqual(a.coverage, R(660, 1000))

    def test_conditional_probabilities(self):
        t = doc_table()
        self.assertEqual(t.conditional(D, D), R(3, 4))
        self.assertEqual(t.conditional(U, U), R(340, 420))
        for x in DIRECTIONS:
            self.assertEqual(sum((t.conditional(x, y) for y in DIRECTIONS), R(0)), 1)

    def test_departure_and_total_variation(self):
        t = doc_table()
        r = t.departure()
        self.assertEqual(r[0][0], 1000 * 240 - 320 * 320)
        self.assertEqual(sum(sum(row) for row in r), 0)
        for row in r:
            self.assertEqual(sum(row), 0)
        self.assertEqual(t.total_variation(),
                         R(sum(abs(v) for row in r for v in row), 2 * 1000 * 1000))
        self.assertEqual(t.total_variation(), R(4136, 10000))   # half of 0.8272, by hand


class StatisticTests(unittest.TestCase):
    def test_independent_table(self):
        t = table_from([[2 * a * b for b in (1, 3, 5)] for a in (2, 3, 7)])
        self.assertTrue(all(v == 0 for row in t.departure() for v in row))
        self.assertEqual(t.total_variation(), 0)
        self.assertEqual(t.chi_squared(), 0)
        self.assertEqual(t.mutual_information_exp(), 1)
        self.assertEqual(t.mutual_information_float(), 0.0)

    def test_perfect_dependence(self):
        for k in (2, 3, 5):
            alpha = tuple(range(k))
            t = table_from([[7 if i == j else 0 for j in alpha] for i in alpha], alpha, alpha)
            self.assertEqual(t.total_variation(), R(k - 1, k))
            self.assertEqual(t.chi_squared(), 7 * k * (k - 1))
            self.assertEqual(t.mutual_information_exp(), k ** (7 * k))   # MI = log k
            self.assertAlmostEqual(t.mutual_information_float(), math.log(k), places=12)

    def test_against_fraction_oracle(self):
        rng = random.Random(61)
        for _ in range(300):
            t = rand_table(rng, rng.randint(1, 4), rng.randint(1, 4))
            n = t.total
            if n == 0:
                continue
            rows, cols = t.row_totals(), t.column_totals()
            tv = chi = Fraction(0)
            mi = 0.0
            for i, row in enumerate(t.counts):
                for j, c in enumerate(row):
                    p, q = Fraction(c, n), Fraction(rows[i] * cols[j], n * n)
                    tv += abs(p - q) / 2
                    if q:
                        chi += n * (p - q) ** 2 / q
                    if c:
                        mi += float(p) * math.log(float(p / q))
            self.assertEqual(t.total_variation().as_fraction(), tv)
            self.assertEqual(t.chi_squared().as_fraction(), chi)
            self.assertTrue(0 <= t.total_variation() < 1)
            self.assertAlmostEqual(t.mutual_information_float(), mi, places=10)
            e = t.mutual_information_exp()
            self.assertGreaterEqual(e, 1)
            self.assertAlmostEqual(math.log(e.num) - math.log(e.den), n * mi, places=7)
            self.assertEqual(e == 1, tv == 0)

    def test_degrees_of_freedom_ignore_empty_symbols(self):
        self.assertEqual(doc_table().degrees_of_freedom(), 4)
        self.assertEqual(table_from([[1, 2, 0], [3, 4, 0], [0, 0, 0]]).degrees_of_freedom(), 1)

    def test_mutual_information_comparison_is_exact(self):
        rng = random.Random(62)
        decided = 0
        for _ in range(60):
            a, b = rand_table(rng, top=12), rand_table(rng, top=12)
            if a.total == 0 or b.total == 0:
                continue
            fa, fb = a.mutual_information_float(), b.mutual_information_float()
            got = compare_mutual_information(a, b)
            self.assertIs(compare_mutual_information(b, a), got.reverse())
            if abs(fa - fb) > 1e-9:
                self.assertIs(got, Ordering.GREATER if fa > fb else Ordering.LESS)
                decided += 1
        self.assertGreater(decided, 40)
        # scaling every count leaves MI unchanged; N differs, the comparison must say equal
        a = doc_table()
        b = table_from([[3 * c for c in row] for row in a.counts])
        self.assertIs(compare_mutual_information(a, b), Ordering.EQUAL)
        self.assertIs(compare_mutual_information(a, table_from([[1, 1, 1]] * 3)), Ordering.GREATER)

    def test_undefined_states(self):
        empty = CountTable(DIRECTIONS, DIRECTIONS)
        for f in (empty.departure, empty.total_variation, empty.chi_squared,
                  empty.mutual_information_exp, lambda: directional_agreement(empty)):
            with self.assertRaises(UndefinedError):
                f()
        t = table_from([[0, 0, 0], [0, 5, 0], [0, 0, 0]])
        with self.assertRaises(UndefinedError):
            t.conditional(U, U)
        with self.assertRaises(UndefinedError):
            directional_agreement(t)
        self.assertEqual(t.conditional(Z, Z), 1)
        t.counts[1][1] = 5.0
        with self.assertRaises(StrictTypeError):
            t.total_variation()


class SmoothingTests(unittest.TestCase):
    def test_uniform_and_pooled_priors(self):
        t = doc_table()
        self.assertEqual(t.smoothed_conditional(D, D, 0), t.conditional(D, D))
        self.assertEqual(t.smoothed_conditional(D, D, R(1, 2)), R(240 * 2 + 1, 320 * 2 + 3))
        for prior in ("uniform", "pooled"):
            for alpha in (R(0), R(1, 3), R(5), R(10**6)):
                for x in DIRECTIONS:
                    total = sum((t.smoothed_conditional(x, y, alpha, prior) for y in DIRECTIONS), R(0))
                    self.assertEqual(total, 1)
        # heavy smoothing converges to the prior
        big = R(10**12)
        self.assertLess(abs(t.smoothed_conditional(D, D, big) - R(1, 3)), R(1, 10**9))
        self.assertLess(abs(t.smoothed_conditional(D, D, big, "pooled") - R(320, 1000)), R(1, 10**9))
        before = [row[:] for row in t.counts]
        t.smoothed_conditional(U, D, R(7))
        self.assertEqual(t.counts, before)      # counts are stored separately from smoothing

    def test_empty_row_is_defined_only_with_smoothing(self):
        t = table_from([[0, 0, 0], [1, 2, 3], [4, 5, 6]])
        with self.assertRaises(UndefinedError):
            t.smoothed_conditional(D, U, 0)
        self.assertEqual(t.smoothed_conditional(D, U, 1), R(1, 3))
        self.assertEqual(t.smoothed_conditional(D, U, 1, "pooled"), R(9, 21))
        with self.assertRaises(ValueError):
            t.smoothed_conditional(D, U, R(-1))
        with self.assertRaises(StrictTypeError):
            t.smoothed_conditional(D, U, 0.5)
        with self.assertRaises(ValueError):
            t.smoothed_conditional(D, U, 1, "jeffreys")


class AccumulationTests(unittest.TestCase):
    def streams(self, rng, n):
        xs = [rng.choice(DIRECTIONS) for _ in range(n)]
        ys = [x if rng.random() < 0.6 else rng.choice(DIRECTIONS) for x in xs]
        return xs, ys

    def test_merge_partition_and_rolling(self):
        rng = random.Random(63)
        xs, ys = self.streams(rng, 500)
        whole = CountTable.from_symbols(xs, ys, DIRECTIONS, DIRECTIONS)
        self.assertEqual(whole.total, 500)
        blocks = [CountTable.from_symbols(xs[i:i + 77], ys[i:i + 77], DIRECTIONS, DIRECTIONS)
                  for i in range(0, 500, 77)]
        rng.shuffle(blocks)
        merged = blocks[0]
        for b in blocks[1:]:
            merged = merged + b
        self.assertEqual(merged, whole)
        roll = CountTable.from_symbols(xs[:100], ys[:100], DIRECTIONS, DIRECTIONS)
        for i in range(100, 500):
            roll.update(xs[i], ys[i])
            roll.remove(xs[i - 100], ys[i - 100])
        self.assertEqual(roll, CountTable.from_symbols(xs[400:], ys[400:], DIRECTIONS, DIRECTIONS))
        with self.assertRaises(ValueError):
            CountTable(DIRECTIONS, DIRECTIONS).remove(U, U)

    def test_missing_is_excluded_and_tallied_by_default(self):
        t = CountTable.from_symbols([U, MISSING, D, U], [U, U, MISSING, D], DIRECTIONS, DIRECTIONS)
        self.assertEqual((t.total, t.excluded), (2, 2))
        t.remove(MISSING, U)
        self.assertEqual(t.excluded, 1)
        # zero is a real observation, never a stand-in for missing
        self.assertEqual(direction(0), Z)
        self.assertIsNot(direction(0), MISSING)

    def test_missing_can_be_classified_explicitly(self):
        alpha = DIRECTIONS + (MISSING,)
        t = CountTable.from_symbols([U, MISSING, D], [U, U, MISSING], alpha, alpha, "classify")
        self.assertEqual((t.total, t.excluded), (3, 0))
        self.assertEqual(t.count(MISSING, U), 1)
        strict = CountTable(DIRECTIONS, DIRECTIONS, "classify")
        with self.assertRaises(ValueError):
            strict.update(MISSING, U)      # not in the alphabet: must be declared

    def test_alphabet_and_policy_are_enforced(self):
        t = CountTable(DIRECTIONS, DIRECTIONS)
        for bad in ((2, U), (U, "up"), (0.0, 7)):
            with self.assertRaises(ValueError):
                t.update(*bad)
        with self.assertRaises(ValueError):
            t.merge(CountTable(DIRECTIONS, DIRECTIONS, "classify"))
        with self.assertRaises(ValueError):
            t.merge(CountTable((0, 1), DIRECTIONS))
        for bad in ((), (1, 1)):
            with self.assertRaises(ValueError):
                CountTable(bad, DIRECTIONS)
        with self.assertRaises(ValueError):
            CountTable(DIRECTIONS, DIRECTIONS, "zero-fill")
        with self.assertRaises(ValueError):
            CountTable.from_symbols([U], [U, D], DIRECTIONS, DIRECTIONS)

    def test_lagged_table(self):
        xs = [U, D, U, U, D, Z]
        ys = [Z, U, D, U, U, D]          # y repeats x one step later
        lead = lagged_table(xs, ys, 1, DIRECTIONS, DIRECTIONS)
        self.assertEqual(lead.total, 5)
        self.assertEqual(directional_agreement(lead).value, 1)
        self.assertEqual(lagged_table(xs, ys, 0, DIRECTIONS, DIRECTIONS),
                         CountTable.from_symbols(xs, ys, DIRECTIONS, DIRECTIONS))
        self.assertEqual(lagged_table(xs, ys, 6, DIRECTIONS, DIRECTIONS).total, 0)
        self.assertEqual(lagged_table(xs, ys, 9, DIRECTIONS, DIRECTIONS).total, 0)
        with self.assertRaises(ValueError):
            lagged_table(xs, ys, -1, DIRECTIONS, DIRECTIONS)


class TensorTests(unittest.TestCase):
    def test_slices_and_marginals(self):
        rng = random.Random(64)
        tensor = CountTensor(("x", "y", "regime", "lag"))
        obs = [(rng.choice(DIRECTIONS), rng.choice(DIRECTIONS), rng.choice(("calm", "stress")),
                rng.choice((0, 1))) for _ in range(400)]
        for o in obs:
            tensor.update(o)
        self.assertEqual(tensor.total, 400)
        for regime in ("calm", "stress"):
            for lag in (0, 1):
                got = tensor.table("x", "y", DIRECTIONS, DIRECTIONS, regime=regime, lag=lag)
                sub = [o for o in obs if o[2] == regime and o[3] == lag]
                want = CountTable.from_symbols([o[0] for o in sub], [o[1] for o in sub],
                                               DIRECTIONS, DIRECTIONS, "classify")
                self.assertEqual(got, want)
        pooled = tensor.table("x", "y", DIRECTIONS, DIRECTIONS)
        self.assertEqual(pooled.total, 400)
        calm = tensor.table("x", "y", DIRECTIONS, DIRECTIONS, regime="calm")
        stress = tensor.table("x", "y", DIRECTIONS, DIRECTIONS, regime="stress")
        self.assertEqual(calm + stress, pooled)
        self.assertEqual(tensor.marginal(("regime",)).cells,
                         {(r,): sum(o[2] == r for o in obs) for r in ("calm", "stress")})
        other = tensor.table("regime", "lag", ("calm", "stress"), (0, 1))
        self.assertEqual(other.total, 400)

    def test_sparse_storage_merge_and_errors(self):
        a, b = CountTensor(("x", "y")), CountTensor(("x", "y"))
        a.update((U, U), 3)
        b.update((U, U), 2)
        b.update((D, U))
        a.merge(b)
        self.assertEqual(a.cells, {(U, U): 5, (D, U): 1})
        a.update((D, U), -1)
        self.assertEqual(a.cells, {(U, U): 5})       # empty cells are not stored
        with self.assertRaises(ValueError):
            a.update((D, U), -1)
        with self.assertRaises(ValueError):
            a.update((U,))
        with self.assertRaises(StrictTypeError):
            a.update((U, U), 1.0)
        with self.assertRaises(ValueError):
            a.merge(CountTensor(("y", "x")))
        with self.assertRaises(ValueError):
            a.table("x", "y", (D,), DIRECTIONS)      # a cell outside the alphabet
        with self.assertRaises(ValueError):
            a.table("x", "y", DIRECTIONS, DIRECTIONS, x=U)
        with self.assertRaises(ValueError):
            CountTensor(("x", "x"))


def brute_kendall(xs, ys):
    c = d = tx = ty = tb = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx == 0 and dy == 0:
                tb += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                c += 1
            else:
                d += 1
    return (len(xs), c, d, tx, ty, tb)


class KendallTests(unittest.TestCase):
    def test_matches_quadratic_enumeration_with_ties(self):
        rng = random.Random(65)
        for _ in range(300):
            n = rng.randint(0, 40)
            spread = rng.choice((2, 5, 1000))
            xs = [R(rng.randint(-spread, spread), rng.randint(1, 3)) for _ in range(n)]
            ys = [R(rng.randint(-spread, spread), rng.randint(1, 3)) for _ in range(n)]
            k = kendall_counts(xs, ys)
            self.assertEqual(tuple(k), brute_kendall(xs, ys))
            self.assertEqual(k.concordant + k.discordant + k.ties_x + k.ties_y + k.ties_both,
                             n * (n - 1) // 2)

    def test_known_values(self):
        self.assertEqual(kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]), 1)
        self.assertEqual(kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]), -1)
        k = kendall_counts([1, 2, 3, 4, 5], [1, 3, 4, 4, 5])
        self.assertEqual((k.concordant, k.discordant, k.ties_x, k.ties_y, k.ties_both),
                         (9, 0, 0, 1, 0))
        self.assertEqual(k.tau_b(), RadicalRatio.ratio(9, 90))       # 9 / sqrt(9 * 10)
        self.assertEqual(k.tau_a(), R(9, 10))
        self.assertTrue(R(94, 100) < k.tau_b() < R(95, 100))

    def test_invariant_under_monotone_maps(self):
        rng = random.Random(66)
        prev = [rng.randint(1000, 9000) for _ in range(60)]
        cur_x = [p + rng.randint(-300, 300) for p in prev]
        cur_y = [p + rng.randint(-300, 300) for p in prev]
        net_x = [R(c - p, p) for p, c in zip(prev, cur_x)]
        net_y = [R(c - p, p) for p, c in zip(prev, cur_y)]
        gross_x = [r + 1 for r in net_x]
        gross_y = [r + 1 for r in net_y]
        cubed_y = [r ** 3 for r in gross_y]              # strictly increasing on positives
        base = kendall_counts(net_x, net_y)
        self.assertEqual(kendall_counts(gross_x, gross_y), base)
        self.assertEqual(kendall_counts(gross_x, cubed_y), base)
        flipped = kendall_counts(net_x, [-r for r in net_y])
        self.assertEqual((flipped.concordant, flipped.discordant),
                         (base.discordant, base.concordant))
        self.assertEqual(flipped.tau_b(), -base.tau_b())

    def test_comparison_and_undefined(self):
        strong = kendall_counts([1, 2, 3, 4, 5], [1, 2, 3, 5, 4])
        weak = kendall_counts([1, 2, 3, 4, 5], [2, 1, 4, 3, 5])
        self.assertIs(compare_kendall(strong, weak), Ordering.GREATER)
        self.assertIs(compare_kendall(weak, strong), Ordering.LESS)
        self.assertIs(compare_kendall(strong, strong), Ordering.EQUAL)
        constant = kendall_counts([1, 1, 1], [1, 2, 3])
        self.assertEqual((constant.ties_x, constant.ties_both), (3, 0))
        with self.assertRaises(UndefinedError):
            constant.tau_b()
        self.assertEqual(constant.tau_a(), 0)
        for short in ([], [1]):
            with self.assertRaises(UndefinedError):
                kendall_counts(short, short).tau_b()
        with self.assertRaises(StrictTypeError):
            kendall_counts([0.1, 0.2], [1, 2])
        with self.assertRaises(ValueError):
            kendall_counts([1, 2], [1])


if __name__ == "__main__":
    unittest.main()
