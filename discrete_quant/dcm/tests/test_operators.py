import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import Budget, DimensionError, DomainError, ResourceLimit, StrictTypeError
from discrete_quant.dcm.operators import aggregate, calculus, combinatorics as C, linalg as L, modsolve, spectral
from discrete_quant.dcm.operators import transform as T
from discrete_quant.dcm.scalar import qpoly, semiring as SR
from discrete_quant.dcm.scalar.algebraic import sqrt


def rand_matrix(rng, rows, cols, lo=-5, hi=5, den=1):
    return [[F(rng.randint(lo, hi), rng.randint(1, den)) for _ in range(cols)] for _ in range(rows)]


def naive_det(a):
    n = len(a)
    if n == 0:
        return F(1)
    if n == 1:
        return a[0][0]
    total = F(0)
    for j in range(n):
        minor = [row[:j] + row[j + 1:] for row in a[1:]]
        total += (-1) ** j * a[0][j] * naive_det(minor)
    return total


class LinalgTest(unittest.TestCase):
    def test_det_and_rank_against_naive(self):
        rng = random.Random(1)
        for _ in range(60):
            n = rng.randint(1, 5)
            a = rand_matrix(rng, n, n, den=4)
            if rng.random() < 0.3 and n > 1:
                a[-1] = [x + y for x, y in zip(a[0], a[1 % n])]
            self.assertEqual(L.det(a), naive_det(a))
            rref, piv = L.rref(a)
            self.assertEqual(L.rank(a), len(piv))
        self.assertEqual(L.bareiss([[0, 1], [1, 0]]), (-1, 2))
        self.assertEqual(L.bareiss([[1, 2, 3], [2, 4, 6]]), (None, 1))
        with self.assertRaises(StrictTypeError):
            L.matrix([[0.5]])
        with self.assertRaises(DimensionError):
            L.matrix([[1, 2], [3]])

    def test_solve_outcomes(self):
        rng = random.Random(2)
        seen = set()
        for _ in range(200):
            rows, cols = rng.randint(1, 5), rng.randint(1, 5)
            a = rand_matrix(rng, rows, cols, -3, 3, 3)
            if rng.random() < 0.5 and rows > 1:
                a[-1] = [2 * x for x in a[0]]
            h = [F(rng.randint(-4, 4)) for _ in range(rows)]
            if rng.random() < 0.5:
                h = L.matvec(a, [F(rng.randint(-3, 3)) for _ in range(cols)])
            res = L.solve(a, h)
            seen.add(type(res).__name__)
            if isinstance(res, L.Unique):
                self.assertEqual(L.matvec(a, list(res.solution)), h)
                self.assertEqual(L.rank(a), cols)
            elif isinstance(res, L.AffineFamily):
                self.assertEqual(L.matvec(a, list(res.particular)), h)
                for v in res.basis:
                    self.assertTrue(all(x == 0 for x in L.matvec(a, list(v))))
                self.assertEqual(len(res.basis), cols - L.rank(a))
                self.assertEqual(res.rank, L.rank(a))
            else:
                y = list(res.witness)
                self.assertTrue(all(x == 0 for x in L.matvec(L.transpose(a), y)))
                self.assertNotEqual(L.dot(y, h), 0)
        self.assertEqual(seen, {"Unique", "AffineFamily", "Inconsistent"})

    def test_solve_budget(self):
        rng = random.Random(3)
        a = rand_matrix(rng, 8, 8, -99, 99, 97)
        h = [F(1)] * 8
        self.assertIsInstance(L.solve(a, h, Budget(steps=3)), ResourceLimit)
        self.assertIsInstance(L.solve(a, h, Budget(bits=16)), ResourceLimit)
        self.assertIsInstance(L.solve(a, h), L.Unique)

    def test_inverse_and_integer_solution(self):
        a = [[2, 1], [5, 3]]
        self.assertEqual(L.matmul(L.inverse(a), L.matrix(a)), L.identity(2))
        with self.assertRaises(DomainError):
            L.inverse([[1, 2], [2, 4]])
        b, d = L.solve_integer([[2, 1], [1, 3]], [1, 2])
        self.assertEqual(d, 5)
        self.assertEqual([2 * b[0] + b[1], b[0] + 3 * b[1]], [d * 1, d * 2])

    def test_semiring_products(self):
        adj = [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
        self.assertEqual(L.matmul(adj, adj, SR.COUNTING), [[0, 0, 1], [0, 0, 0], [0, 0, 0]])
        badj = [[bool(x) for x in row] for row in adj]
        self.assertEqual(L.closure(badj, SR.BOOLEAN),
                         [[True, True, True], [False, True, True], [False, False, True]])
        self.assertEqual(L.closure(adj, SR.COUNTING), [[1, 1, 2], [0, 1, 1], [0, 0, 1]])
        inf = SR.INF
        cost = [[inf, 4, 1], [inf, inf, inf], [inf, 2, inf]]
        self.assertEqual(L.matmul(cost, cost, SR.MIN_PLUS)[0][1], 3)
        self.assertEqual(L.closure(cost, SR.MIN_PLUS)[0], [0, 3, 1])
        with self.assertRaises(DomainError):
            L.closure([[inf, -1], [0, inf]], SR.MIN_PLUS)
        with self.assertRaises(DomainError):
            L.closure([[0, 1], [1, 0]], SR.COUNTING)
        stoch = [[F(1, 2), F(1, 2)], [F(1, 4), F(3, 4)]]
        two = L.matpow(stoch, 2)
        self.assertEqual([sum(r) for r in two], [1, 1])
        self.assertEqual(L.matpow(stoch, 0), L.identity(2))

    def test_charpoly(self):
        self.assertEqual(L.charpoly([[2, 1], [1, 2]]), [3, -4, 1])
        rng = random.Random(4)
        for _ in range(20):
            n = rng.randint(1, 4)
            a = rand_matrix(rng, n, n, den=3)
            cp = L.charpoly(a)
            self.assertEqual(cp[0], (-1) ** n * naive_det(a))
            self.assertEqual(cp[-2], -L.trace(a))
            # Cayley-Hamilton
            acc = [[F(0)] * n for _ in range(n)]
            for c in reversed(cp):
                acc = L.matmul(acc, a)
                for i in range(n):
                    acc[i][i] += c
            self.assertTrue(all(x == 0 for row in acc for x in row))

    def test_psd(self):
        rng = random.Random(5)
        for _ in range(100):
            n = rng.randint(1, 5)
            k = rng.randint(1, 6)
            b = rand_matrix(rng, k, n, -3, 3, 2)
            g = L.matmul(L.transpose(b), b)
            res = L.psd_check(g)
            self.assertTrue(res.is_psd)
            self.assertEqual(res.rank, L.rank(b))
            self.assertEqual(res.is_pd, L.rank(b) == n)
            t = [list(r) for r in res.congruence]
            d = L.matmul(L.matmul(t, g), L.transpose(t))
            self.assertEqual([d[i][i] for i in range(n)], list(res.diagonal))
            self.assertTrue(all(d[i][j] == 0 for i in range(n) for j in range(n) if i != j))
            # perturb to an indefinite matrix
            i = rng.randrange(n)
            g[i][i] -= sum(abs(x) for x in g[i]) + 1
            bad = L.psd_check(g)
            self.assertFalse(bad.is_psd)
            self.assertLess(L.quadratic_form(g, bad.witness), 0)
        res = L.psd_check([[0, 1], [1, 0]])
        self.assertFalse(res.is_psd)
        self.assertLess(L.quadratic_form([[0, 1], [1, 0]], res.witness), 0)
        self.assertTrue(L.psd_check([[0, 0], [0, 0]]).is_psd)
        with self.assertRaises(DomainError):
            L.psd_check([[1, 2], [3, 4]])

    def test_smith(self):
        self.assertEqual(L.smith_invariants([[2, 4, 4], [-6, 6, 12], [10, -4, -16]]), [2, 6, 12])
        self.assertEqual(L.smith_invariants([[2, 0], [0, 3]]), [1, 6])
        self.assertEqual(L.smith_invariants([[0, 0], [0, 0]]), [])
        rng = random.Random(6)
        for _ in range(40):
            n = rng.randint(1, 4)
            a = [[rng.randint(-6, 6) for _ in range(n)] for _ in range(n)]
            inv = L.smith_invariants(a)
            prod = 1
            for d in inv:
                prod *= d
            self.assertEqual(len(inv), L.rank(a))
            if len(inv) == n:
                self.assertEqual(prod, abs(L.det(a)))
            for x, y in zip(inv, inv[1:]):
                self.assertEqual(y % x, 0)


class ModularSolveTest(unittest.TestCase):
    def test_agree_with_rational_solver(self):
        rng = random.Random(7)
        for _ in range(40):
            n = rng.randint(1, 6)
            a = [[rng.randint(-50, 50) for _ in range(n)] for _ in range(n)]
            h = [rng.randint(-50, 50) for _ in range(n)]
            exact = L.solve(a, h)
            if not isinstance(exact, L.Unique):
                continue
            self.assertEqual(modsolve.solve_multimodular(a, h).solution, exact.solution)
            self.assertEqual(modsolve.solve_dixon(a, h).solution, exact.solution)
            self.assertEqual(modsolve.solve_multimodular(a, h, start=5).solution, exact.solution)
            self.assertEqual(modsolve.det_multimodular(a), L.det(a))
            self.assertEqual(modsolve.det_multimodular(a, start=3), L.det(a))

    def test_large_entries(self):
        a = [[10 ** 30 + 7, 3], [5, 10 ** 25 + 1]]
        h = [1, -2]
        exact = L.solve(a, h)
        self.assertEqual(modsolve.solve_dixon(a, h).solution, exact.solution)
        self.assertEqual(modsolve.solve_multimodular(a, h).solution, exact.solution)

    def test_singular(self):
        with self.assertRaises(DomainError):
            modsolve.solve_multimodular([[1, 2], [2, 4]], [1, 1])
        with self.assertRaises(DomainError):
            modsolve.solve_dixon([[1, 2], [2, 4]], [1, 1])
        self.assertEqual(modsolve.det_multimodular([[1, 2], [2, 4]]), 0)
        self.assertIsInstance(modsolve.solve_dixon([[3, 1], [1, 2]], [10 ** 40, 1], budget=Budget(steps=1)),
                              ResourceLimit)


class SpectralTest(unittest.TestCase):
    def test_path_laplacian(self):
        lap = [[1, -1, 0], [-1, 2, -1], [0, -1, 1]]
        sp = spectral.spectrum(lap)
        self.assertTrue(sp.all_real)
        self.assertEqual(sp.multiplicities, (1, 1, 1))
        self.assertTrue(sp.eigenvalues[0] == 0 and sp.eigenvalues[1] == 1 and sp.eigenvalues[2] == 3)
        self.assertEqual(spectral.eigenvectors(lap, 0), [[1, 1, 1]])
        self.assertEqual(spectral.eigenvectors(lap, 5), [])

    def test_repeated_and_irrational(self):
        sp = spectral.spectrum([[2, 0, 0], [0, 2, 0], [0, 0, 5]])
        self.assertEqual(sp.multiplicities, (2, 1))
        top, mult, gap = spectral.spectral_gap([[2, 1], [1, 3]])
        self.assertTrue(top == (5 + sqrt(5)) / 2 and mult == 1 and gap == sqrt(5))
        rot = spectral.spectrum([[0, -1], [1, 0]])
        self.assertEqual((rot.eigenvalues, rot.complex_count), ((), 2))
        self.assertTrue(spectral.explained_share_exceeds([[2, 1], [1, 3]], 1, F(72, 100)))
        self.assertFalse(spectral.explained_share_exceeds([[2, 1], [1, 3]], 1, F(73, 100)))
        with self.assertRaises(DomainError):
            spectral.explained_share_exceeds([[1, 0], [0, 1]], 1, F(1, 2))

    def test_yun(self):
        p = qpoly.norm([1])
        for f, k in (([-1, 1], 3), ([2, 1], 1), ([1, 0, 1], 2)):
            for _ in range(k):
                p = qpoly.mul(p, qpoly.norm(f))
        got = {k: f for f, k in qpoly.squarefree_factors(p)}
        self.assertEqual(got, {1: qpoly.norm([2, 1]), 2: qpoly.norm([1, 0, 1]), 3: qpoly.norm([-1, 1])})


class CalculusTest(unittest.TestCase):
    def test_differences(self):
        sq = [k * k for k in range(8)]
        self.assertEqual(calculus.difference(sq), [2 * k + 1 for k in range(7)])
        self.assertEqual(calculus.difference(sq, 2), [2] * 6)
        self.assertEqual(calculus.delta(lambda k: k ** 3, 3)(11), 6)
        self.assertEqual(calculus.difference(calculus.cumulative(sq, 5)), sq)
        self.assertEqual(calculus.cumulative(calculus.difference(sq), sq[0]), sq)
        for r in range(1, 6):
            for k in range(-3, 6):
                self.assertEqual(calculus.falling(k + 1, r) - calculus.falling(k, r),
                                 r * calculus.falling(k, r - 1))
        f, g = (lambda k: k * k + 1), (lambda k: 3 * k - 2)
        self.assertTrue(all(calculus.product_rule_holds(f, g, k) for k in range(-5, 6)))

    def test_polynomial_sums(self):
        s = calculus.poly_sum([0, 0, 1])  # sum of k^2
        for n in range(10):
            self.assertEqual(qpoly.evaluate(tuple(s), F(n)), sum(k * k for k in range(n)))
        self.assertEqual(calculus.poly_difference(s), [0, 0, 1])
        c = calculus.to_falling_basis([0, 0, 0, 1])
        self.assertEqual(c, [0, 1, 3, 1])  # Stirling numbers of the second kind
        self.assertEqual(list(calculus.from_falling_basis(c)), [0, 0, 0, 1])
        self.assertEqual(c[1:], [C.stirling2(3, k) for k in (1, 2, 3)])

    def test_irregular_grid(self):
        xs, f = [0, 1, 3, 7], (lambda x: 2 * x * x - x + 4)
        dd = calculus.divided_differences(xs, [f(x) for x in xs])
        self.assertEqual(dd, [4, 1, 2, 0])
        self.assertEqual(calculus.newton_interpolate(xs, [f(x) for x in xs]), [4, -1, 2])
        with self.assertRaises(DomainError):
            calculus.divided_differences([0, 0], [1, 2])


class TransformTest(unittest.TestCase):
    def test_walsh_hadamard(self):
        rng = random.Random(8)
        v = [rng.randint(-9, 9) for _ in range(16)]
        self.assertEqual(T.inverse_walsh_hadamard(T.walsh_hadamard(v), exact_integers=True), v)
        a = [rng.randint(-9, 9) for _ in range(8)]
        b = [rng.randint(-9, 9) for _ in range(8)]
        want = [0] * 8
        for i in range(8):
            for j in range(8):
                want[i ^ j] += a[i] * b[j]
        self.assertEqual(T.xor_convolution(a, b), want)
        self.assertEqual(T.inverse_walsh_hadamard([1, 0]), [F(1, 2), F(1, 2)])
        with self.assertRaises(DomainError):
            T.inverse_walsh_hadamard([1, 0], exact_integers=True)
        with self.assertRaises(DimensionError):
            T.walsh_hadamard([1, 2, 3])

    def test_ntt_and_convolution(self):
        rng = random.Random(9)
        v = [rng.randrange(97) for _ in range(16)]
        self.assertEqual(T.ntt(T.ntt(v, 97), 97, inverse=True), v)
        with self.assertRaises(DomainError):
            T.ntt(v, 101)
        for _ in range(20):
            a = [rng.randint(-10 ** 12, 10 ** 12) for _ in range(rng.randint(1, 40))]
            b = [rng.randint(-10 ** 12, 10 ** 12) for _ in range(rng.randint(1, 40))]
            self.assertEqual(T.convolve(a, b), T.convolve_direct(a, b))
        self.assertEqual(T.convolve([], [1]), [])
        self.assertEqual(T.cyclic_convolve([1, 2, 3], [0, 1, 0]), [3, 1, 2])


class CombinatoricsTest(unittest.TestCase):
    def test_counts_match_enumeration(self):
        for n in range(7):
            self.assertEqual(C.partition_count(n), len(list(C.integer_partitions(n))))
            self.assertEqual(C.bell(n), len(list(C.set_partitions(range(n)))))
            self.assertEqual(len(list(C.subsets(range(n)))), 2 ** n)
            self.assertEqual(C.derangements(n),
                             sum(1 for p in C.permutations(range(n)) if all(p[i] != i for i in range(n))))
            for k in range(n + 1):
                self.assertEqual(C.stirling2(n, k),
                                 sum(1 for p in C.set_partitions(range(n)) if len(p) == k))
                self.assertEqual(len(list(C.compositions(n, k))), C.binomial(n + k - 1, k - 1) if k else int(n == 0))
        self.assertEqual(C.partition_count(100), 190569292)
        self.assertEqual(C.multinomial([2, 1, 1]), 12)
        self.assertEqual(C.binomial(-3, 2), 6)
        self.assertEqual([C.catalan(n) for n in range(6)], [1, 1, 2, 5, 14, 42])
        self.assertEqual(sum(C.stirling1(5, k) for k in range(6)), 120)

    def test_recurrences_and_series(self):
        fib = [0, 1]
        for _ in range(60):
            fib.append(fib[-1] + fib[-2])
        for n in (0, 1, 2, 10, 61):
            self.assertEqual(C.linear_recurrence([1, 1], [0, 1], n), fib[n])
        # 1 / (1 - x - x^2) generates the Fibonacci numbers
        self.assertEqual(C.series_inverse([1, -1, -1], 10), fib[1:11])
        self.assertEqual(C.series_mul([1, 1], [1, 1], 3), [1, 2, 1])
        with self.assertRaises(DomainError):
            C.series_inverse([0, 1], 3)


class AggregateTest(unittest.TestCase):
    def test_identities_and_ties(self):
        self.assertEqual(aggregate.total([]), 0)
        self.assertEqual(aggregate.product([]), 1)
        self.assertEqual(aggregate.total([], SR.MIN_PLUS), SR.INF)
        with self.assertRaises(DomainError):
            aggregate.minimum([])
        self.assertEqual(aggregate.minimum([], default=None), None)
        self.assertEqual(aggregate.argmax([3, 1, 3]), [0, 2])
        self.assertEqual(aggregate.mean([1, 2]), F(3, 2))
        self.assertEqual(aggregate.weighted_mean([1, 3], [1, 3]), F(5, 2))
        with self.assertRaises(DomainError):
            aggregate.weighted_mean([1], [0])
        with self.assertRaises(StrictTypeError):
            aggregate.total([0.5])


class FastKernelsTest(unittest.TestCase):
    """The fraction-free paths against the general rational ones."""

    def test_square_solve_matches_modular_solver_and_certifies(self):
        from discrete_quant.dcm.certify import LinearSystem, Valid, verify
        rng = random.Random(11)
        seen = set()
        for _ in range(150):
            n = rng.randint(1, 6)
            a = [[F(rng.randint(-6, 6), rng.randint(1, 4)) for _ in range(n)] for _ in range(n)]
            if rng.random() < 0.3 and n > 1:
                a[-1] = [2 * x for x in a[0]]                     # singular
            h = [F(rng.randint(-6, 6), rng.randint(1, 3)) for _ in range(n)]
            res = L.solve(a, h)
            seen.add(type(res).__name__)
            self.assertIsInstance(verify(LinearSystem(tuple(map(tuple, a)), tuple(h)), res), Valid)
            if isinstance(res, L.Unique):
                self.assertEqual([sum(x * y for x, y in zip(row, res.solution)) for row in a], h)
                ints, _ = L.integerise([row + [v] for row, v in zip(a, h)])
                dix = modsolve.solve_dixon([r[:-1] for r in ints], [r[-1] for r in ints])
                self.assertEqual(dix.solution, res.solution)
        self.assertEqual(seen, {"Unique", "AffineFamily", "Inconsistent"})

    def test_square_solve_budgets(self):
        a = [[F(1, 3), 2, 1], [5, 7, 2], [1, 1, 9]]
        self.assertIsInstance(L.solve(a, [1, 1, 1], Budget(steps=1)), ResourceLimit)
        self.assertIsInstance(L.solve(a, [1, 1, 1], Budget(bits=3)), ResourceLimit)
        self.assertIsInstance(L.solve(a, [1, 1, 1], Budget(steps=1000, bits=200)), L.Unique)

    def test_psd_decide_agrees_with_certified_check(self):
        rng = random.Random(12)
        for _ in range(200):
            n, k = rng.randint(1, 6), rng.randint(1, 7)
            b = [[rng.randint(-4, 4) for _ in range(n)] for _ in range(k)]
            g = [[F(sum(b[r][i] * b[r][j] for r in range(k)), 3) for j in range(n)] for i in range(n)]
            if rng.random() < 0.4:
                i = rng.randrange(n)
                g[i][i] -= rng.randint(1, 30)
            fast, full = L.psd_decide(g), L.psd_check(g)
            self.assertEqual((fast.is_psd, fast.is_pd), (full.is_psd, full.is_pd))
            if fast.is_psd:
                self.assertEqual(fast.rank, full.rank)
        self.assertEqual(L.psd_decide([[0, 1], [1, 0]]), (False, 0, False))
        self.assertEqual(L.psd_decide([[0, 0], [0, 0]]), (True, 0, False))
        with self.assertRaises(DomainError):
            L.psd_decide([[1, 2], [3, 4]])
        with self.assertRaises(StrictTypeError):
            L.psd_decide([[1.0]])


if __name__ == "__main__":
    unittest.main()
