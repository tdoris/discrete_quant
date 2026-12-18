import random
import unittest

try:
    import numpy as np
    from discrete_quant.discrete.native import psd as P
    READY = P.MODULAR and P.GMP
except ImportError:
    READY = False

from discrete_quant.discrete import GramAccumulator, Moments, Rational, psd_check


def gram_of(rng, m, n, span=50):
    rows = [[rng.randint(-span, span) for _ in range(m)] for _ in range(n)]
    return GramAccumulator.from_rows(rows).K() if n >= 1 else [[0] * m for _ in range(m)]


@unittest.skipUnless(READY, "GMP and modular extensions not built (sh discrete_quant/discrete/native/build.sh)")
class NativePsdTests(unittest.TestCase):
    """risk.psd_check is the oracle: both fast versions must return its exact
    PsdResult, including the pivot count for matrices that are not PSD."""

    def both(self, matrix):
        want = psd_check(matrix)
        self.assertEqual(P.psd_check_gmp(matrix, threads=3), want)
        self.assertEqual(P.psd_check_modular(matrix, threads=3), want)
        return want

    def test_hand_cases(self):
        self.assertEqual(self.both([[2, 1], [1, 2]]), (True, 2, True))
        self.assertEqual(self.both([[1, 1], [1, 1]]), (True, 1, False))
        self.assertEqual(self.both([[0, 0], [0, 0]]), (True, 0, False))
        self.assertEqual(self.both([[0, 0], [0, 5]]), (True, 1, False))      # zero pivot, then a pivot
        self.assertEqual(self.both([[0, 1], [1, 0]]), (False, 0, False))     # zero pivot beside non-zero
        self.assertEqual(self.both([[-1]]), (False, 0, False))
        self.assertEqual(self.both([[1, 2], [2, 1]]), (False, 1, False))     # second pivot negative
        self.assertEqual(self.both([[1, 0, 0], [0, 0, 1], [0, 1, 0]]), (False, 1, False))
        self.assertEqual(self.both([[Rational(1, 2), Rational(1, 3)], [Rational(1, 3), Rational(1, 4)]]),
                         (True, 2, True))
        with self.assertRaises(ValueError):
            P.psd_check_modular([[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            P.psd_check_gmp([[1, 2], [3, 4]])

    def test_random_gram_matrices_full_and_deficient_rank(self):
        rng = random.Random(101)
        for _ in range(60):
            m = rng.randint(1, 12)
            n = rng.randint(1, 16)                 # n <= m gives a singular matrix
            want = self.both(gram_of(rng, m, n))
            self.assertTrue(want.is_psd)
            self.assertLessEqual(want.rank, min(m, max(n - 1, 0)))

    def test_random_symmetric_matrices_mostly_not_psd(self):
        rng = random.Random(102)
        seen = set()
        for _ in range(300):
            m = rng.randint(1, 7)
            a = [[0] * m for _ in range(m)]
            for i in range(m):
                for j in range(i, m):
                    a[i][j] = a[j][i] = rng.choice((0, 0, 1, -1, 2, 3)) if i != j else rng.choice((0, 1, 2, 5))
            seen.add(self.both(a).is_psd)
        self.assertEqual(seen, {True, False})

    def test_perturbed_gram_matrices(self):
        rng = random.Random(103)
        for _ in range(60):
            m = rng.randint(3, 9)
            k = gram_of(rng, m, rng.randint(2, 12), span=9)
            i = rng.randrange(m)
            k[i][i] -= rng.choice((1, 10**6))      # usually breaks PSD, late in the walk
            self.both(k)
            j = rng.randrange(m)
            if j != i:
                k[i][j] += 1
                k[j][i] += 1
                self.both(k)

    def test_wide_integers(self):
        rng = random.Random(104)
        for bits in (70, 300, 2000):
            m = 6
            rows = [[rng.getrandbits(bits) - 2**(bits - 1) for _ in range(m)] for _ in range(rng.choice((4, 9)))]
            info = {}
            k = GramAccumulator.from_rows(rows).K()
            want = psd_check(k)
            self.assertEqual(P.psd_check_modular(k, details=info), want)
            self.assertEqual(P.psd_check_gmp(k), want)
            self.assertGreater(info["primes"] * 61, info["bound_bits"])

    def test_a_proposal_that_is_wrong_is_caught(self):
        # [[p, 0], [0, 1]] with p the proposing prime looks singular to that
        # prime; the certificate must reject the proposal, not report rank 1.
        proposer = P.primes_below(random.Random(0).randrange(1 << 60, 1 << 61), 1)[0]
        matrix = [[proposer, 0], [0, 1]]
        self.assertEqual(list(P._modular.discover(*P.pack(matrix), proposer)), [0, 1])
        self.assertEqual(P.psd_check_modular(matrix, seed=0), (True, 2, True))
        self.assertEqual(P.psd_check_modular([[proposer, 1], [1, 1]], seed=0), psd_check([[proposer, 1], [1, 1]]))

    def test_primes_and_bound(self):
        ps = P.primes_below(1 << 62, 5)
        self.assertTrue(all(P.is_prime(p) and (1 << 61) < p < (1 << 62) for p in ps))
        self.assertEqual(len(set(ps)), 5)
        self.assertEqual([n for n in range(60) if P.is_prime(n)],
                         [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59])
        self.assertFalse(P.is_prime(3215031751))                    # strong pseudoprime to 2, 3, 5, 7
        a = [[3, -4], [5, 12]]
        self.assertGreater(2 ** P.hadamard_bits(a), abs(3 * 12 + 20))
        crt = P._Crt(ps[:2])
        for x in (-10**30, -1, 0, 7, 10**30):
            self.assertEqual(crt.signed([x % p for p in ps[:2]]), x)

    def test_big_pair_moments(self):
        rng = random.Random(105)
        cols = [[rng.getrandbits(900) - 2**899 for _ in range(30)] for _ in range(5)]
        pairs = [(i, j) for i in range(5) for j in range(5)]
        got = P.pair_moments_big(cols, pairs, 2, 27, threads=3)
        for (i, j), g in zip(pairs, got):
            self.assertEqual(g, Moments.from_pairs(cols[i][2:27], cols[j][2:27]))
        with self.assertRaises(ValueError):
            P.pair_moments_big(cols, [(0, 9)])


if __name__ == "__main__":
    unittest.main()


class BackendSelectionTests(unittest.TestCase):
    """auto.* must equal the core whatever is built (also runs with nothing built)."""

    def test_auto_matches_core(self):
        from discrete_quant.discrete import DIRECTIONAL, DISPLACEMENT, VIRTUAL, ClockSpec, PathStats, event_stream
        from discrete_quant.discrete.dependence import kendall_counts
        from discrete_quant.discrete.native import auto
        rng = random.Random(106)
        for bits in (20, 62, 400):                  # int64, overflowing 128-bit sums, wide
            cols = [[rng.getrandbits(bits) - 2**(bits - 1) for _ in range(40)] for _ in range(4)]
            pairs = [(0, 1), (2, 2), (3, 0)]
            got = auto.pair_moments(cols, pairs, 3, 33)
            self.assertEqual(got, [Moments.from_pairs(cols[i][3:33], cols[j][3:33]) for i, j in pairs])
            fast, slow = auto.gram(cols), GramAccumulator.from_columns(cols)
            self.assertEqual((fast.n, fast.s, fast.q), (slow.n, slow.s, slow.q))
            self.assertEqual(auto.psd_check(slow.K()), psd_check(slow.K()))
        self.assertEqual(auto.pair_moments([[1, 2]], []), [])
        xs = [rng.randint(-5, 5) for _ in range(50)]
        ys = [rng.randint(-5, 5) for _ in range(50)]
        self.assertEqual(auto.kendall_counts(xs, ys), kendall_counts(xs, ys))
        path = [0]
        for _ in range(60):
            path.append(path[-1] + rng.choice((0, 1, -2, 5)))
        s = PathStats.from_path(path)
        summary = auto.path_summary(path)
        self.assertEqual(summary, {k: getattr(s, k) for k in summary})
        for kind in (DISPLACEMENT, VIRTUAL, DIRECTIONAL):
            self.assertEqual(auto.event_count(path, kind, 3),
                             sum(1 for _ in event_stream(enumerate(path), ClockSpec(kind, 3))))
        self.assertTrue(auto.BACKEND)

    def test_auto_never_coerces(self):
        from discrete_quant.discrete import StrictTypeError
        from discrete_quant.discrete.native import auto
        for bad in ([[1.9, 2.1]], [[True, False]], [["1", "2"]]):
            with self.assertRaises(StrictTypeError):
                auto.pair_moments(bad, [(0, 0)])
            with self.assertRaises(StrictTypeError):
                auto.gram(bad)
        for f in (auto.path_summary, lambda p: auto.event_count(p, "displacement", 1)):
            with self.assertRaises(StrictTypeError):
                f([1.0, 2.0])
        with self.assertRaises(StrictTypeError):
            auto.kendall_counts([1.5, 2.5], [1, 2])
        with self.assertRaises(ValueError):
            auto.gram([[1, 2], [1]])
        # a threshold beyond int64 is answered by the core, and a bad one refused as the core refuses it
        self.assertEqual(auto.event_count([0, 1], "displacement", 2**63), 0)
        self.assertEqual(auto.event_count([0, 2**64], "displacement", 2**63), 1)
        for bad in (0, -1, 1.5):
            with self.assertRaises((ValueError, StrictTypeError)):
                auto.event_count([0, 1], "displacement", bad)

    @unittest.skipUnless(READY, "needs numpy and the native extensions")
    def test_auto_accepts_numpy_integers_and_survives_overflow(self):
        from discrete_quant.discrete.native import auto
        big = np.full((1, 40), 2**62, dtype=np.int64)        # overflows the 128-bit sums
        want = GramAccumulator.from_columns([[2**62] * 40])
        got = auto.gram(big)
        self.assertEqual((got.n, got.s, got.q), (want.n, want.s, want.q))
        self.assertTrue(all(type(v) is int for v in got.s))
        cols = np.array([[3, -4, 5], [1, 2, 3]], dtype=np.int64)
        self.assertEqual(auto.pair_moments(cols, [(0, 1)]),
                         [Moments.from_pairs([3, -4, 5], [1, 2, 3])])
