import random
import unittest

try:
    import numpy as np
    from discrete_quant.discrete import native
    READY = native.AVAILABLE
except ImportError:
    READY = False

from discrete_quant.discrete import (
    DIRECTIONAL, DISPLACEMENT, VIRTUAL, ClockSpec, GramAccumulator, Moments, PathStats,
    StrictTypeError, event_stream,
)
from discrete_quant.discrete.dependence import kendall_counts


@unittest.skipUnless(READY, "native kernels not built (sh discrete_quant/discrete/native/build.sh) or numpy missing")
class NativeKernelTests(unittest.TestCase):
    """The Python core is the oracle: every kernel must return identical integers."""

    def test_moments(self):
        rng = random.Random(91)
        for bits in (8, 31, 59):      # 200 squares of 2^59 still fit in 127 bits
            for _ in range(40):
                n = rng.randint(0, 200)
                xs = [rng.randint(-2**bits, 2**bits) for _ in range(n)]
                ys = [rng.randint(-2**bits, 2**bits) for _ in range(n)]
                self.assertEqual(native.moments(xs, ys), Moments.from_pairs(xs, ys))
                self.assertEqual(native.moments(np.array(xs, dtype=np.int64), ys),
                                 Moments.from_pairs(xs, ys))

    def test_overflow_is_an_error_never_a_wrong_answer(self):
        big = [2**62] * 40          # each square is 2^124; forty of them exceed 2^127
        with self.assertRaises(OverflowError):
            native.moments(big, big)
        with self.assertRaises(OverflowError):
            native.gram([big, big])
        with self.assertRaises(OverflowError):
            native.moments([2**63], [1])            # does not fit int64 at all
        ok = [2**62] * 7
        self.assertEqual(native.moments(ok, ok), Moments.from_pairs(ok, ok))

    def test_strict_inputs(self):
        for bad in ([1.0, 2.0], [True, False], np.array([1.5]), np.array([1], dtype=np.uint64)):
            with self.assertRaises(StrictTypeError):
                native.moments(bad, bad)
        with self.assertRaises(ValueError):
            native.moments([1, 2], [1])
        with self.assertRaises(ValueError):
            native.event_count([1, 2], DISPLACEMENT, 0)
        with self.assertRaises(StrictTypeError):
            native.event_count([1, 2], DISPLACEMENT, 1.0)

    def test_gram_and_pair_moments(self):
        rng = random.Random(92)
        for threads in (1, 4):
            m, n = rng.randint(1, 9), rng.randint(2, 60)
            cols = [[rng.randint(-10**9, 10**9) for _ in range(n)] for _ in range(m)]
            fast, slow = native.gram(cols, threads), GramAccumulator.from_columns(cols)
            self.assertEqual((fast.n, fast.s, fast.q), (slow.n, slow.s, slow.q))
            self.assertEqual(fast.K(), slow.K())
            pairs = [(i, j) for i in range(m) for j in range(m)]
            lo, hi = 1, n - 1
            for (i, j), got in zip(pairs, native.pair_moments(cols, pairs, lo, hi)):
                self.assertEqual(got, Moments.from_pairs(cols[i][lo:hi], cols[j][lo:hi]))
        with self.assertRaises(ValueError):
            native.pair_moments([[1, 2]], [(0, 3)])

    def test_kendall_with_ties(self):
        rng = random.Random(93)
        for _ in range(200):
            n = rng.randint(0, 60)
            span = rng.choice((2, 5, 10**6))
            xs = [rng.randint(-span, span) for _ in range(n)]
            ys = [rng.randint(-span, span) for _ in range(n)]
            self.assertEqual(native.kendall_counts(xs, ys), kendall_counts(xs, ys))

    def test_path_summary_and_event_counts(self):
        rng = random.Random(94)
        for _ in range(200):
            path = [rng.randint(-50, 50)]
            for _ in range(rng.randint(0, 80)):
                path.append(path[-1] + rng.choice((0, 1, -1, 3, -7, 20)))
            s = PathStats.from_path(path)
            got = native.path_summary(path)
            self.assertEqual(got, {k: getattr(s, k) for k in got})
            for kind in (DISPLACEMENT, VIRTUAL, DIRECTIONAL):
                h = rng.randint(1, 9)
                want = sum(1 for _ in event_stream(enumerate(path), ClockSpec(kind, h)))
                self.assertEqual(native.event_count(path, kind, h), want, (kind, h, path))
        self.assertEqual(native.event_count([], DISPLACEMENT, 1), 0)

    def test_int64_extremes_raise_or_are_exact(self):
        lo, hi = -2**63, 2**63 - 1
        # the jump is 2^64 - 1; its square does not fit 128 bits
        with self.assertRaises(OverflowError):
            native.path_summary([lo, hi])
        self.assertEqual(native.path_summary([lo, 0])["v2"], 2**126)
        # more than 2^63 virtual events in one observation, and by accumulation
        self.assertEqual(native.event_count([lo, hi], VIRTUAL, 1), 2**64 - 1)
        self.assertEqual(native.event_count([0, hi, 0], VIRTUAL, 1), 2**64 - 2)
        self.assertEqual(native.event_count([lo, hi, lo, hi], VIRTUAL, 3),
                         sum(1 for _ in []) + 3 * ((2**64 - 1) // 3))
        for kind in (DISPLACEMENT, DIRECTIONAL):
            path = [lo, hi, lo, 0, hi]
            want = sum(1 for _ in event_stream(enumerate(path), ClockSpec(kind, 7)))
            self.assertEqual(native.event_count(path, kind, 7), want)
        from discrete_quant.discrete.native import auto
        s = PathStats.from_path([lo, hi])
        self.assertEqual(auto.path_summary([lo, hi])["v2"], s.v2)      # falls back to the core
        self.assertEqual(native.path_summary([5])["v1"], 0)


if __name__ == "__main__":
    unittest.main()
