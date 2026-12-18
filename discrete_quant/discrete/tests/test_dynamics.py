import random
import unittest
from fractions import Fraction
from itertools import combinations, product
from math import comb

from discrete_quant.discrete import Rational, StrictTypeError, UndefinedError
from discrete_quant.discrete.dynamics import (
    HoldingTimes, SubsequenceCounter, TransitionCounts, TransitionMatrix, apply_matrix,
    compare_orders, dirichlet_energy, gradient, ladder_laplacian, polynomial_filter,
    transition_graph, walk_counts, weighted_laplacian, word_counts,
)

R = Rational
UD = ("U", "D")


def chain(rng, n, stay=0.8, states=UD):
    s, out = states[0], []
    for _ in range(n):
        out.append(s)
        if rng.random() > stay:
            s = rng.choice([x for x in states if x != s])
    return out


class TransitionCountTests(unittest.TestCase):
    def test_counts_and_exact_probabilities(self):
        t = TransitionCounts.from_sequence("UUDUDDUU", UD)
        self.assertEqual([t.count(a, b) for a in UD for b in UD], [2, 2, 2, 1])
        self.assertEqual(t.total, 7)
        self.assertEqual(t.probability("U", "D"), R(1, 2))
        self.assertEqual(t.probability("D", "U"), R(2, 3))
        m = t.matrix()
        self.assertEqual(m.rows, [[R(1, 2), R(1, 2)], [R(2, 3), R(1, 3)]])

    def test_unseen_context_is_undefined_unless_smoothed(self):
        t = TransitionCounts.from_sequence("UUU", ("U", "D", "F"))
        with self.assertRaises(UndefinedError):
            t.probability("D", "U")
        with self.assertRaises(UndefinedError):
            t.matrix()
        self.assertEqual(t.probability("D", "U", R(1)), R(1, 3))
        self.assertEqual(t.probability("U", "U", R(1, 2)), R(5, 7))
        self.assertEqual(sum((t.probability("U", s, R(1, 2)) for s in t.alphabet), R(0)), 1)
        for bad in (1, 0.5, R(0), R(-1)):
            with self.assertRaises(StrictTypeError):
                t.probability("U", "U", bad)

    def test_reset_and_merge(self):
        whole = TransitionCounts.from_sequence("UDUUDD", UD)
        a = TransitionCounts.from_sequence("UDU", UD)
        b = TransitionCounts.from_sequence("UDD", UD)
        merged = a.merge(b)
        self.assertEqual(merged.total, whole.total - 1)       # no transition across the join
        broken = TransitionCounts(UD)
        for s in "UDU":
            broken.update(s)
        broken.reset()
        for s in "UDD":
            broken.update(s)
        self.assertEqual(broken.counts, merged.counts)
        with self.assertRaises(ValueError):
            a.merge(TransitionCounts(UD, 2))
        with self.assertRaises(ValueError):
            a.update("X")
        with self.assertRaises(ValueError):
            TransitionCounts(("U", "U"))

    def test_higher_order_and_lifted_matrix(self):
        rng = random.Random(81)
        seq = chain(rng, 400)
        t2 = TransitionCounts.from_sequence(seq, UD, 2)
        want = sum(1 for i in range(len(seq) - 2) if tuple(seq[i:i + 3]) == ("U", "U", "D"))
        self.assertEqual(t2.count(("U", "U"), "D"), want)
        self.assertEqual(t2.total, len(seq) - 2)
        lifted = t2.lifted_matrix(R(1))
        self.assertEqual(len(lifted), 4)
        # a context can only move to a context that shifts it by one state
        for i, c in enumerate(lifted.states):
            for j, d in enumerate(lifted.states):
                if c[1:] != d[:1]:
                    self.assertEqual(lifted.rows[i][j], 0)
        with self.assertRaises(UndefinedError):
            t2.matrix()
        with self.assertRaises(ValueError):
            t2.count("U", "D")

    def test_exact_likelihood_and_order_comparison(self):
        t = TransitionCounts.from_sequence("UUDUDDUU", UD)
        like = t.likelihood("UDDU", R(1))
        want = t.probability("U", "D", R(1)) * t.probability("D", "D", R(1)) * t.probability("D", "U", R(1))
        self.assertEqual(like, want)
        # a second-order source: next = the state two steps back, with noise
        rng = random.Random(82)
        seq = ["U", "D"]
        for _ in range(3000):
            seq.append(seq[-2] if rng.random() < 0.9 else rng.choice(UD))
        scores = compare_orders(seq[:2000], seq[2000:], UD, (1, 2, 3), R(1))
        self.assertGreater(scores[2], scores[1])
        self.assertGreater(scores[2], scores[3])              # order 3 only adds noise
        self.assertTrue(all(isinstance(v, Rational) and 0 < v < 1 for v in scores.values()))
        # a first-order source: order 1 should not lose to order 3
        seq = chain(rng, 3000)
        scores = compare_orders(seq[:2000], seq[2000:], UD, (1, 3), R(1))
        self.assertGreater(scores[1], scores[3])


class TransitionMatrixTests(unittest.TestCase):
    def setUp(self):
        self.t = TransitionMatrix([[R(9, 10), R(1, 10)], [R(1, 2), R(1, 2)]], UD)

    def test_validation(self):
        with self.assertRaises(ValueError):
            TransitionMatrix([[R(1, 2), R(1, 3)], [R(1, 2), R(1, 2)]])
        with self.assertRaises(ValueError):
            TransitionMatrix([[R(3, 2), R(-1, 2)], [R(1, 2), R(1, 2)]])
        with self.assertRaises(StrictTypeError):
            TransitionMatrix([[0.5, 0.5], [0.5, 0.5]])
        with self.assertRaises(ValueError):
            TransitionMatrix([[R(1)], [R(1)]])

    def test_exact_powers(self):
        self.assertEqual(self.t.power(0).rows, [[R(1), R(0)], [R(0), R(1)]])
        self.assertEqual(self.t.power(1), self.t)
        self.assertEqual(self.t.power(2).rows, [[R(43, 50), R(7, 50)], [R(7, 10), R(3, 10)]])
        rng = random.Random(83)
        for _ in range(20):
            n = rng.randint(2, 4)
            rows = []
            for _ in range(n):
                w = [rng.randint(0, 5) for _ in range(n)]
                w[rng.randrange(n)] += 1
                rows.append([R(x, sum(w)) for x in w])
            t = TransitionMatrix(rows)
            h = rng.randint(0, 12)
            slow = t.power(0)
            for _ in range(h):
                slow = slow @ t
            fast = t.power(h)
            self.assertEqual(fast, slow)
            self.assertTrue(all(sum(r, R(0)) == 1 for r in fast.rows))
            p = [R(1)] + [R(0)] * (n - 1)
            for _ in range(h):
                p = t.step(p)
            self.assertEqual(p, fast.rows[0])

    def test_certified_bounds_contain_the_exact_power(self):
        for h in (1, 2, 7, 50):
            for scale in (10**3, 10**9, 2**40):
                lo, hi = self.t.power_bounds(h, scale)
                exact = self.t.power(h)
                for i in range(2):
                    for j in range(2):
                        self.assertLessEqual(R(lo[i][j], scale), exact.rows[i][j])
                        self.assertGreaterEqual(R(hi[i][j], scale), exact.rows[i][j])
        lo, hi = self.t.power_bounds(10**6, 10**30)           # far beyond exact reach
        pi = self.t.stationary()
        for i in range(2):
            for j in range(2):
                self.assertLessEqual(R(lo[i][j], 10**30), pi[j])
                self.assertGreaterEqual(R(hi[i][j], 10**30), pi[j])
                self.assertLess(hi[i][j] - lo[i][j], 10**12)  # width reported, here tiny
        self.assertLess(max(max(r) for r in hi), 10**31)

    def test_stationary_distribution(self):
        pi = self.t.stationary()
        self.assertEqual(pi, [R(5, 6), R(1, 6)])
        self.assertEqual(self.t.step(pi), pi)
        flip = TransitionMatrix([[R(0), R(1)], [R(1), R(0)]])  # periodic, still unique
        self.assertEqual(flip.stationary(), [R(1, 2), R(1, 2)])
        two_classes = TransitionMatrix([[R(1), R(0)], [R(0), R(1)]])
        with self.assertRaises(UndefinedError):
            two_classes.stationary()
        absorbing = TransitionMatrix([[R(1, 2), R(1, 2)], [R(0), R(1)]])
        self.assertEqual(absorbing.stationary(), [R(0), R(1)])


class ReviewRegressionTests(unittest.TestCase):
    def test_matrices_with_different_state_order_do_not_multiply(self):
        a = TransitionMatrix([[R(0), R(1)], [R(1), R(0)]], ("U", "D"))
        b = TransitionMatrix([[R(1), R(0)], [R(1), R(0)]], ("D", "U"))
        with self.assertRaises(ValueError):
            a @ b
        same = TransitionMatrix([[R(0), R(1)], [R(0), R(1)]], ("U", "D"))   # everything to D
        self.assertEqual((a @ same).rows, [[R(0), R(1)], [R(0), R(1)]])

    def test_tuple_valued_states(self):
        states = [("U", "A"), ("D", "A"), ("U", "B")]
        seq = [states[0], states[1], states[0], states[2], states[1], states[1]]
        t = TransitionCounts.from_sequence(seq, states)
        self.assertEqual(t.count(states[0], states[1]), 1)
        self.assertEqual(t.probability(states[1], states[1]), R(1, 2))
        m = t.matrix(alpha=R(1))
        self.assertEqual(m.states, tuple(states))
        self.assertEqual(m.rows[0][1], R(2, 5))
        t2 = TransitionCounts.from_sequence(seq, states, 2)
        self.assertEqual(t2.count((states[0], states[1]), states[0]), 1)
        self.assertEqual(len(t2.lifted_matrix(R(1))), 9)
        self.assertGreater(t.likelihood(seq, R(1)), 0)

    def test_power_bounds_stay_bounded_at_a_coarse_scale(self):
        half = TransitionMatrix([[R(1, 2), R(1, 2)], [R(1, 2), R(1, 2)]])
        for scale in (1, 3, 10):
            lo, hi = half.power_bounds(1000, scale)
            for row_lo, row_hi in zip(lo, hi):
                for l, h in zip(row_lo, row_hi):
                    self.assertTrue(0 <= l and h <= scale)
                    self.assertTrue(R(l, scale) <= R(1, 2) <= R(h, scale))

    def test_none_is_an_ordinary_state_for_holding_times(self):
        h = HoldingTimes.from_sequence([None, None, "U", None], [None, "U"])
        self.assertEqual(dict(h.histogram[None]), {2: 1})
        self.assertEqual(dict(h.histogram["U"]), {1: 1})
        self.assertEqual((h.jumps.count(None, "U"), h.jumps.count("U", None), h.jumps.count(None, None)),
                         (1, 1, 0))
        self.assertEqual(h.censored, [(None, 1)])


class HoldingTimeTests(unittest.TestCase):
    def test_runs_censoring_and_jump_chain(self):
        h = HoldingTimes.from_sequence("UUUDDUDDDD", UD)
        self.assertEqual(dict(h.histogram["U"]), {3: 1, 1: 1})
        self.assertEqual(dict(h.histogram["D"]), {2: 1})
        self.assertEqual(h.censored, [("D", 4)])              # open at the end: a lower bound
        self.assertEqual(h.mean("U"), 2)
        self.assertEqual(h.survival("U", 2), R(1, 2))
        self.assertEqual((h.jumps.count("U", "D"), h.jumps.count("D", "U"),
                          h.jumps.count("U", "U")), (2, 1, 0))
        with self.assertRaises(UndefinedError):
            HoldingTimes.from_sequence("UUU", UD).mean("U")

    def test_calendar_durations_differ_from_observation_counts(self):
        h = HoldingTimes.from_sequence("UUDDU", UD, times=[0, 1, 50, 51, 60])
        self.assertEqual(dict(h.histogram["U"]), {50: 1})
        self.assertEqual(dict(h.histogram["D"]), {10: 1})
        self.assertEqual(h.censored, [("U", 0)])
        with self.assertRaises(ValueError):
            HoldingTimes.from_sequence("UD", UD, times=[5, 4])
        with self.assertRaises(ValueError):
            HoldingTimes.from_sequence("UD", UD, times=[5])
        mixed = HoldingTimes(UD)
        mixed.update("U", 0)
        with self.assertRaises(ValueError):
            mixed.update("U")

    def test_reset_censors_the_open_run(self):
        h = HoldingTimes(UD)
        for s in "UUD":
            h.update(s)
        h.reset()
        for s in "DDU":
            h.update(s)
        h.close()
        self.assertEqual(h.censored, [("D", 1), ("U", 1)])
        self.assertEqual(dict(h.histogram["D"]), {2: 1})
        self.assertEqual(h.jumps.total, 2)                    # U->D, then D->U; none across the break


class GraphTests(unittest.TestCase):
    def test_ladder_laplacian(self):
        lap = ladder_laplacian(4)
        self.assertEqual(lap, [[1, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 1]])
        f = [3, 5, 4, 9]
        out = apply_matrix(lap, f)
        self.assertEqual(out[1], 2 * f[1] - f[0] - f[2])
        self.assertEqual(gradient(f), [2, -1, 5])
        self.assertEqual(dirichlet_energy(lap, f), 4 + 1 + 25)
        self.assertEqual(apply_matrix(lap, [7, 7, 7, 7]), [0, 0, 0, 0])
        weighted = ladder_laplacian(3, [2, R(1, 2)])
        self.assertEqual(dirichlet_energy(weighted, [0, 1, 3]), 2 * 1 + R(1, 2) * 4)
        with self.assertRaises(ValueError):
            ladder_laplacian(3, [1])
        with self.assertRaises(ValueError):
            weighted_laplacian(3, {(0, 1): -1})
        with self.assertRaises(StrictTypeError):
            weighted_laplacian(3, {(0, 1): 0.5})

    def test_energy_matches_edge_sum_and_is_never_negative(self):
        rng = random.Random(84)
        for _ in range(100):
            n = rng.randint(2, 7)
            edges = {(i, j): rng.randint(0, 5) for i, j in combinations(range(n), 2)}
            lap = weighted_laplacian(n, edges)
            f = [rng.randint(-9, 9) for _ in range(n)]
            want = sum(w * (f[i] - f[j]) ** 2 for (i, j), w in edges.items())
            self.assertEqual(dirichlet_energy(lap, f), want)
            self.assertTrue(all(sum(row) == 0 for row in lap))

    def test_polynomial_filter_and_walk_counts(self):
        lap = ladder_laplacian(5)
        f = [0, 0, 1, 0, 0]
        l1 = apply_matrix(lap, f)
        l2 = apply_matrix(lap, l1)
        self.assertEqual(polynomial_filter(lap, [3], f), [0, 0, 3, 0, 0])
        self.assertEqual(polynomial_filter(lap, [1, -2, 5], f),
                         [a - 2 * b + 5 * c for a, b, c in zip(f, l1, l2)])
        self.assertEqual(l2, [1, -4, 6, -4, 1])               # support grows one state per power
        path = [[int(abs(i - j) == 1) for j in range(5)] for i in range(5)]
        w = walk_counts(path, 4)
        self.assertEqual(w[2][2], 6)                          # C(4, 2) balanced walks in the interior
        self.assertEqual(w[0][0], 2)
        self.assertEqual(walk_counts(path, 0)[1], [0, 1, 0, 0, 0])
        with self.assertRaises(StrictTypeError):
            walk_counts([[0.0]], 2)

    def test_learned_graph_is_distinct_from_the_ladder(self):
        states = (0, 1, 2)
        t = TransitionCounts.from_sequence([0, 2, 0, 2, 1, 2, 2], states)
        lap = transition_graph(t)
        self.assertEqual(lap, [[3, 0, -3], [0, 2, -2], [-3, -2, 5]])   # 0-2 jump edge, no 0-1 edge
        self.assertNotEqual(lap, ladder_laplacian(3))
        with self.assertRaises(StrictTypeError):
            transition_graph(TransitionCounts(states, 2))


class PathWordTests(unittest.TestCase):
    def test_same_up_down_counts_different_motifs(self):
        a, b = "UUUUDDDD", "UDUDUDUD"
        ca, cb = word_counts(a, 2), word_counts(b, 2)
        self.assertEqual((ca[("U", "D")], ca[("D", "U")]), (1, 0))
        self.assertEqual((cb[("U", "D")], cb[("D", "U")]), (4, 3))
        sa = SubsequenceCounter.from_sequence(a, UD, 2)
        sb = SubsequenceCounter.from_sequence(b, UD, 2)
        self.assertEqual((sa.count("U"), sa.count("D")), (sb.count("U"), sb.count("D")))
        self.assertEqual((sa.count("UD"), sa.count("DU")), (16, 0))     # every U precedes every D
        self.assertEqual((sb.count("UD"), sb.count("DU")), (10, 6))
        # consecutive and subsequence counts are different statistics
        self.assertNotEqual(cb[("U", "D")], sb.count("UD"))

    def test_subsequence_counts_match_brute_force(self):
        rng = random.Random(85)
        alphabet = ("U", "D", "F")
        for _ in range(60):
            seq = [rng.choice(alphabet) for _ in range(rng.randint(0, 11))]
            counter = SubsequenceCounter.from_sequence(seq, alphabet, 3)
            for m in (1, 2, 3):
                brute = {}
                for idx in combinations(range(len(seq)), m):
                    w = tuple(seq[i] for i in idx)
                    brute[w] = brute.get(w, 0) + 1
                for w in product(alphabet, repeat=m):
                    self.assertEqual(counter.count(w), brute.get(w, 0), (seq, w))
                self.assertEqual(sum(counter.count(w) for w in product(alphabet, repeat=m)),
                                 comb(len(seq), m))
            self.assertEqual(sum(word_counts(seq, 2).values()), max(len(seq) - 1, 0))

    def test_limits(self):
        c = SubsequenceCounter(UD, 2)
        with self.assertRaises(ValueError):
            c.update("X")
        with self.assertRaises(ValueError):
            c.count("UDU")
        with self.assertRaises(ValueError):
            word_counts("UD", 0)
        self.assertEqual(c.count("UD"), 0)


if __name__ == "__main__":
    unittest.main()
