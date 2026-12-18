"""The finance package on top of the foundation (``dcm``).

Two things are checked. First, the types interoperate: a ``Rational`` is a
Fraction, so the foundation accepts it and its results come back usable.
Second, every routine this package delegates agrees with an independent
route in the foundation (a different algorithm, or the pairwise definition).
"""

import random
import unittest
from fractions import Fraction

from discrete_quant import dcm
from discrete_quant.dcm.certify import LinearSystem, SymmetricMatrix, Valid, verify
from discrete_quant.dcm.core import DcmError, DomainError, Q
from discrete_quant.dcm.core import Ordering as CoreOrdering
from discrete_quant.dcm.core import StrictTypeError as CoreStrictTypeError
from discrete_quant.dcm.operators import linalg, modsolve
from discrete_quant.dcm.scalar import semiring
from discrete_quant.dcm.stats import rank
from discrete_quant.dcm.stats.sufficient import Gram
from discrete_quant.discrete import (
    CountTable, DiscreteError, GramAccumulator, Moments, Ordering, RadicalRatio, Rational,
    StrictTypeError, UndefinedError, compare_correlations, compare_mutual_information,
    correlation_above, kendall_counts, psd_check, quadratic_form, solve_exact,
)
from discrete_quant.discrete import dynamics


class SharedTypes(unittest.TestCase):
    def test_rational_is_a_strict_fraction(self):
        r = Rational(3, 6)
        self.assertIsInstance(r, Fraction)
        self.assertIs(Q(r), r)                                   # accepted by the foundation as it is
        self.assertEqual((r, hash(r)), (Fraction(1, 2), hash(Fraction(1, 2))))
        for value in (r + 1, 1 - r, r * Fraction(2, 3), Fraction(2, 3) / r, -r, abs(r), r ** -2):
            self.assertIs(type(value), Rational)
        for bad in (0.5, True):
            for op in (lambda: r + bad, lambda: bad * r, lambda: r == bad, lambda: r < bad):
                with self.assertRaises(StrictTypeError):
                    op()
        with self.assertRaises(StrictTypeError):
            float(r)
        with self.assertRaises(StrictTypeError):
            Rational(Fraction(1, 2))

    def test_one_error_hierarchy_and_one_ordering(self):
        self.assertIs(StrictTypeError, CoreStrictTypeError)
        self.assertIs(DiscreteError, DcmError)
        self.assertIs(Ordering, CoreOrdering)
        self.assertTrue(issubclass(UndefinedError, DomainError))
        self.assertTrue(issubclass(UndefinedError, ArithmeticError))

    def test_foundation_routines_take_rationals(self):
        a = [[Rational(1, 2), Rational(1, 3)], [Rational(1, 4), Rational(1)]]
        h = [Rational(1), Rational(2)]
        res = dcm.solve(a, h)
        self.assertIsInstance(verify(LinearSystem(tuple(map(tuple, a)), tuple(h)), res), Valid)
        self.assertEqual(solve_exact(a, h), list(res.solution))
        self.assertTrue(all(type(x) is Rational for x in solve_exact(a, h)))
        self.assertIs(dcm.compare(Rational(1, 3), Fraction(1, 3)).ordering, Ordering.EQUAL)
        self.assertIs(RadicalRatio.sqrt_of(Rational(2)).compare(Rational(3, 2)), Ordering.LESS)


class DelegatedRoutines(unittest.TestCase):
    def test_definiteness_against_the_certified_check(self):
        rng = random.Random(1)
        for _ in range(80):
            n, k = rng.randint(1, 6), rng.randint(1, 7)
            b = [[rng.randint(-4, 4) for _ in range(n)] for _ in range(k)]
            g = [[sum(b[r][i] * b[r][j] for r in range(k)) for j in range(n)] for i in range(n)]
            if rng.random() < 0.4:
                i = rng.randrange(n)
                g[i][i] -= rng.randint(1, 30)
            ours, full = psd_check(g), linalg.psd_check(g)
            self.assertIsInstance(verify(SymmetricMatrix(tuple(map(tuple, g))), full), Valid)
            self.assertEqual((ours.is_psd, ours.is_pd), (full.is_psd, full.is_pd))
            if ours.is_psd:
                self.assertEqual(ours.rank, full.rank)

    def test_solve_against_p_adic_lifting(self):
        rng = random.Random(2)
        for _ in range(60):
            n = rng.randint(1, 6)
            a = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(n)]
            h = [rng.randint(-9, 9) for _ in range(n)]
            if linalg.det(a) == 0:
                with self.assertRaises(UndefinedError):
                    solve_exact(a, h)
            else:
                self.assertEqual(tuple(solve_exact(a, h)), modsolve.solve_dixon(a, h).solution)

    def test_kendall_against_the_pairwise_definition(self):
        rng = random.Random(3)
        for _ in range(60):
            n = rng.randint(2, 30)
            xs = [Rational(rng.randint(0, 6), rng.randint(1, 3)) for _ in range(n)]
            ys = [rng.randint(0, 6) for _ in range(n)]
            ours, ref = kendall_counts(xs, ys), rank.kendall_direct(xs, ys)
            self.assertEqual(ours[1:], (ref.concordant, ref.discordant, ref.ties_x, ref.ties_y,
                                        ref.ties_both))
            self.assertEqual(ours.n, n)

    def test_gram_and_correlation_against_the_foundation_statistics(self):
        rng = random.Random(4)
        rows = [[rng.randint(-9, 9) for _ in range(3)] for _ in range(12)]
        acc, gram = GramAccumulator.from_rows(rows), Gram.of(rows)
        cov = acc.covariance()
        for i in range(3):
            for j in range(3):
                self.assertEqual(cov[i][j], gram.covariance(i, j, sample=True))
        m01 = Moments.from_pairs([r[0] for r in rows], [r[1] for r in rows])
        m02 = Moments.from_pairs([r[0] for r in rows], [r[2] for r in rows])
        self.assertIs(compare_correlations(m01, m02), gram.correlation(0, 1).compare(gram.correlation(0, 2)))
        for t in (Rational(-1, 2), Rational(0), Rational(1, 3)):
            self.assertEqual(correlation_above(m01, t), m01.correlation().compare(t) is Ordering.GREATER)
        v = [2, -1, 3]
        self.assertEqual(quadratic_form(acc.K(), v), linalg.quadratic_form(acc.K(), v))
        self.assertIs(type(quadratic_form(acc.K(), v)), int)

    def test_mutual_information_against_the_product_formula(self):
        rng = random.Random(5)
        tables = []
        for _ in range(6):
            t = CountTable((0, 1, 2), (0, 1))
            for _ in range(rng.randint(5, 25)):
                t.update(rng.randint(0, 2), rng.randint(0, 1))
            tables.append(t)
        for t in tables:
            n, rows, cols = t.total, t.row_totals(), t.column_totals()
            want = Fraction(1)
            for i, row in enumerate(t.counts):
                for j, c in enumerate(row):
                    if c:
                        want *= Fraction(n * c, rows[i] * cols[j]) ** c
            self.assertEqual(t.mutual_information_exp(), want)
        for a in tables:
            for b in tables:
                ea, eb = a.mutual_information_exp() ** b.total, b.mutual_information_exp() ** a.total
                self.assertEqual(compare_mutual_information(a, b).value, (ea > eb) - (ea < eb))

    def test_graph_operators_keep_integers(self):
        lap = dynamics.weighted_laplacian(4, {(0, 1): 2, (1, 2): 1, (2, 3): 5})
        f = [1, 4, 2, 7]
        self.assertTrue(all(type(x) is int for row in lap for x in row))
        energy = 2 * 9 + 1 * 4 + 5 * 25
        self.assertEqual(dynamics.dirichlet_energy(lap, f), energy)
        self.assertIs(type(dynamics.dirichlet_energy(lap, f)), int)
        adj = [[0, 1, 1], [1, 0, 0], [1, 0, 0]]
        self.assertEqual(dynamics.walk_counts(adj, 4), linalg.matpow(adj, 4, semiring.INTEGER))
        half = dynamics.weighted_laplacian(2, {(0, 1): Rational(1, 2)})
        self.assertIs(type(half[0][0]), Rational)


class ReviewOfTheRefactor(unittest.TestCase):
    """One test for each defect found in review of the move onto dcm."""

    def test_fraction_components_must_be_python_ints(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        f = Fraction(np.int64(2 ** 62))
        for call in (lambda: Rational.from_fraction(f), lambda: Rational(1) + f, lambda: Rational(1) == f):
            with self.assertRaises(StrictTypeError):
                call()

    def test_comparisons_accept_rational_moments(self):
        from discrete_quant.discrete import RationalMoments, compare_correlation
        m = RationalMoments.from_pairs([Rational(1), Rational(2)], [Rational(1), Rational(2)])
        self.assertIs(compare_correlation(m, 0), Ordering.GREATER)
        self.assertIs(compare_correlations(m, m), Ordering.EQUAL)
        flat = RationalMoments.from_pairs([Rational(1), Rational(1)], [Rational(1), Rational(2)])
        with self.assertRaises(UndefinedError):
            compare_correlation(flat, 0)

    def test_inherited_fraction_methods_stay_strict(self):
        r = Rational(7, 2)
        self.assertEqual(divmod(r, 2), (1, Rational(3, 2)))
        self.assertIs(type(divmod(r, 2)[1]), Rational)
        self.assertEqual(divmod(7, Rational(2)), (3, Rational(1)))
        self.assertEqual((round(r), round(Rational(5, 2))), (4, 2))
        self.assertIs(type(round(Rational(1, 3), 2)), Rational)
        self.assertIs(type(Rational(5, 7).limit_denominator(2)), Rational)
        for call in (lambda: divmod(r, True), lambda: divmod(True, r), lambda: round(r, True),
                     lambda: round(r, 1) + 0.25, lambda: r.limit_denominator(2.0),
                     lambda: Rational.from_decimal(True), lambda: Rational.from_float(0.5),
                     lambda: r // 0.5, lambda: r % 0.5, lambda: 2.0 ** r):
            with self.assertRaises(StrictTypeError):
                call()

    def test_mixed_int_and_rational_entries_keep_their_own_types(self):
        half = Rational(1, 2)
        out = dynamics.apply_matrix([[1, 0], [0, half]], [2, 0])
        self.assertEqual([type(x) for x in out], [int, Rational])   # as before the refactor
        self.assertEqual(out, [2, 0])
        self.assertIs(type(quadratic_form([[half]], [0])), int)
        self.assertIs(type(quadratic_form([[half]], [3])), Rational)
        lap = dynamics.weighted_laplacian(3, {(0, 1): half})
        self.assertEqual([type(x) for x in lap[2]], [int, int, int])
        self.assertIs(type(lap[0][0]), Rational)

    def test_empty_products_stay_rational_in_the_foundation(self):
        from discrete_quant.dcm.learn.lasso import lasso
        self.assertIs(type(linalg.dot([], [])), Fraction)
        self.assertIs(type(lasso([], [], 1).objective), Fraction)

    def test_bit_budget_covers_integerisation(self):
        from discrete_quant.dcm.core import Budget, ResourceLimit
        a = [[Fraction(4, 3), Fraction(5, 7)], [Fraction(3, 2), Fraction(4, 5)]]
        self.assertIsInstance(linalg.solve(a, [0, 0], Budget(bits=4)), ResourceLimit)
        self.assertIsInstance(linalg.solve(a, [0, 0], Budget(bits=64)), linalg.Unique)

    def test_pickles_from_the_standalone_class_still_load(self):
        import pickle
        r = Rational.__new__(Rational)
        r.__setstate__((None, {"_num": 6, "_den": -4}))
        self.assertEqual((r, type(r)), (Rational(-3, 2), Rational))
        self.assertEqual(pickle.loads(pickle.dumps(Rational(1, 2))), Rational(1, 2))


if __name__ == "__main__":
    unittest.main()
