"""The summary contract (issue 8): the laws on every instance, partition
and merge invariance, and counterexamples for what a summary cannot do."""

import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import DomainError, StrictTypeError
from discrete_quant.dcm.stats import summary as S
from discrete_quant.dcm.stats.schema import Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import Gram


def values(seed, n=40, lo=-6, hi=6):
    rng = random.Random(seed)
    return [rng.randint(lo, hi) for _ in range(n)]


def rows(seed, n=30, k=3):
    rng = random.Random(seed)
    return [tuple(rng.randint(-9, 9) for _ in range(k)) for _ in range(n)]


def partitions(data, seed, parts=5):
    """The data cut into contiguous blocks at random places."""
    rng = random.Random(seed)
    cuts = sorted(rng.randint(0, len(data)) for _ in range(parts - 1))
    return [data[a:b] for a, b in zip([0] + cuts, cuts + [len(data)])]


SCALAR_DATA = [[], [3], [2, 2, 2], values(1), values(2, n=7), [F(1, 2), F(-3, 4), 2, F(1, 2)]]
ROW_DATA = [[], [(1, 2, 3)], rows(1), rows(2, n=5), [(F(1, 2), 1, 0), (2, F(1, 3), 1), (0, 0, 1)]]
SEQUENCES = [[], ["u"], list("uuddudu"), list("abacabadabacaba"), values(3, lo=0, hi=2)]

QUERY_ARGS = {
    "gram": {"sum": [(0,), (2,)], "cross": [(0, 1), (2, 2)], "mean": [(1,)],
             "covariance": [(0, 1), (1, 1)], "slope": [(2, 0)]},
    "histogram": {"count_of": [(2,), (99,)], "cdf": [(0,), (-100,)], "moment": [(1,), (3,)],
                  "quantile": [(F(1, 4),), (F(9, 10),), (1,)]},
    "power_sums": {"moment": [(1,), (2,)], "central_moment": [(2,)]},
    "transitions": {"transition": [("u", "d"), ("a", "b"), (0, 0)], "count_of": [("u",), ("a",), (1,)]},
}


class Laws(unittest.TestCase):
    def assertLaws(self, summary, datasets, args=None):
        self.assertEqual(S.check_laws(summary, datasets, args), [], summary.name)

    def test_exact_unordered_summaries_satisfy_every_law(self):
        self.assertLaws(S.gram(3), ROW_DATA, QUERY_ARGS["gram"])
        self.assertLaws(S.histogram(), SCALAR_DATA, QUERY_ARGS["histogram"])
        self.assertLaws(S.power_sums(4), SCALAR_DATA, {"moment": [(1,), (4,)], "central_moment": [(2,), (3,), (4,)]})
        self.assertLaws(S.extremes(), SCALAR_DATA)

    def test_the_ordered_summary_satisfies_the_ordered_laws(self):
        t = S.transitions()
        self.assertTrue(t.ordered)
        self.assertLaws(t, SEQUENCES, QUERY_ARGS["transitions"])

    def test_the_checker_finds_real_violations(self):
        broken = S.histogram()
        lossy = S.Summary("lossy", "x", broken.identity, broken.lift, broken.combine,
                          {"median": S.Query(lambda s: 0, broken.queries["median"].direct)})
        found = {v.law for v in S.check_laws(lossy, [[1, 2, 3]])}
        self.assertEqual(found, {"L5 preservation"})
        last_wins = S.Summary("last", "x", lambda: None, lambda x: x, lambda a, b: a if b is None else b, {})
        self.assertIn("L3 commutativity", {v.law for v in S.check_laws(last_wins, [[1, 2, 3]])})
        ordered = S.Summary("last", "x", lambda: None, lambda x: x, lambda a, b: a if b is None else b,
                            {}, ordered=True)
        self.assertEqual(S.check_laws(ordered, [[1, 2, 3]]), [])       # the same summary, declared ordered
        self.assertEqual(S.check_laws(S.histogram(), [[1, 2, 3]]), [])  # queries needing arguments are skipped
        no_unit = S.Summary("count+1", "x", lambda: 1, lambda x: 1, lambda a, b: a + b, {})
        self.assertIn("L1 identity", {v.law for v in S.check_laws(no_unit, [[1, 2]])})
        subtract = S.Summary("minus", "x", lambda: 0, lambda x: x, lambda a, b: a - b, {}, ordered=True)
        self.assertIn("L2 associativity", {v.law for v in S.check_laws(subtract, [[5, 3, 1]])})
        bad_remove = S.Summary("sum", "x", lambda: 0, lambda x: x, lambda a, b: a + b, {},
                               remove=lambda s, x: s)
        self.assertIn("L6 removal", {v.law for v in S.check_laws(bad_remove, [[1, 2, 3]])})

    def test_declarations(self):
        for name, make in S.INSTANCES.items():
            s = make(2) if name in ("gram", "power_sums") else make()
            self.assertIn(s.exactness, (S.EXACT, S.APPROXIMATE))
            self.assertTrue(s.observation and s.complexity and s.queries, name)
            self.assertIn("count", s.queries)
        self.assertEqual([n for n, m in S.INSTANCES.items()
                          if (m(2) if n in ("gram", "power_sums") else m()).exactness == S.APPROXIMATE],
                         ["float_moments"])
        self.assertEqual([n for n, m in S.INSTANCES.items()
                          if (m(2) if n in ("gram", "power_sums") else m()).ordered],
                         ["transitions", "runs"])
        self.assertFalse(S.extremes().removable)
        self.assertFalse(S.transitions().removable)
        with self.assertRaises(DomainError):
            S.Summary("x", "x", None, None, None, {}, exactness="roughly")


class PartitionAndMergeInvariance(unittest.TestCase):
    def test_any_partition_in_any_merge_order_gives_the_same_state(self):
        cases = [(S.gram(3), rows(5, n=60)), (S.histogram(), values(5, n=60)),
                 (S.power_sums(5), values(6, n=60)), (S.extremes(), values(7, n=60))]
        for summary, data in cases:
            whole = summary.compile(data)
            for seed in range(8):
                rng = random.Random(seed)
                shuffled = data[:]
                rng.shuffle(shuffled)
                blocks = [summary.compile(b) for b in partitions(shuffled, seed)]
                rng.shuffle(blocks)
                self.assertEqual(summary.merge(blocks), whole, summary.name)
                # a different bracketing: right to left
                acc = summary.identity()
                for b in reversed(blocks):
                    acc = summary.combine(b, acc)
                self.assertEqual(acc, whole, summary.name)

    def test_ordered_summary_is_invariant_under_partition_but_not_reordering(self):
        t, seq = S.transitions(), list("abacabadabacaba")
        whole = t.compile(seq)
        for seed in range(8):
            blocks = [t.compile(b) for b in partitions(seq, seed)]
            self.assertEqual(t.merge(blocks), whole)
        a, b = t.compile(list("ab")), t.compile(list("c"))
        self.assertNotEqual(t.combine(a, b), t.combine(b, a))           # "abc" is not "cab"
        self.assertEqual(t.query(t.combine(a, b), "transition", "b", "c"), 1)
        self.assertEqual(t.query(t.combine(b, a), "transition", "c", "a"), 1)
        self.assertEqual(t.query(t.combine(b, a), "transition", "b", "c"), 0)

    def test_gram_summary_is_the_package_gram(self):
        data = rows(8)
        g = S.gram(3)
        self.assertEqual(g.compile(data), Gram.of(data))
        self.assertEqual(g.query(g.compile(data), "covariance", 0, 1), Gram.of(data).covariance(0, 1))
        schema = Schema(("a", "b", "c"))
        named = S.gram(schema)
        self.assertEqual(named.query(named.compile(data), "mean", "b"), Gram.of(data).mean(1))
        with self.assertRaises(SchemaError):
            named.combine(named.compile(data), g.compile(data))


class UnsupportedQueries(unittest.TestCase):
    """Datasets with equal states and different answers: the query is not a
    function of the state, so the summary cannot support it."""

    def test_the_median_is_not_a_function_of_the_gram(self):
        d1, d2 = [(1,), (5,), (6,)], [(2,), (3,), (7,)]
        g = S.gram(1)
        self.assertTrue(g.equivalent(d1, d2))                           # same n, sum and sum of squares
        median = lambda d: sorted(r[0] for r in d)[len(d) // 2]
        self.assertEqual((median(d1), median(d2)), (5, 3))
        self.assertTrue(S.separates(g, d1, d2, median))
        third = lambda d: sum(r[0] ** 3 for r in d)
        self.assertTrue(S.separates(g, d1, d2, third))                  # nor is the third moment
        self.assertTrue(S.separates(g, d1, d2, max))
        with self.assertRaises(S.UnsupportedQuery):
            g.query(g.compile(d1), "median")
        self.assertFalse(S.separates(g, d1, d2, lambda d: sum(r[0] for r in d)))

    def test_higher_moments_need_higher_power_sums(self):
        d1, d2 = [1, 5, 6], [2, 3, 7]
        self.assertTrue(S.power_sums(2).equivalent(d1, d2))
        self.assertFalse(S.power_sums(3).equivalent(d1, d2))
        p2 = S.power_sums(2)
        with self.assertRaises(S.UnsupportedQuery):
            p2.query(p2.compile(d1), "moment", 3)
        with self.assertRaises(S.UnsupportedQuery):
            p2.query(p2.compile(d1), "skewness")
        p3 = S.power_sums(3)
        self.assertEqual(p3.query(p3.compile(d1), "central_moment", 3), sum((F(x) - 4) ** 3 for x in d1) / 3)
        self.assertNotEqual(p3.query(p3.compile(d1), "central_moment", 3),
                            p3.query(p3.compile(d2), "central_moment", 3))

    def test_order_is_not_a_function_of_the_histogram(self):
        h, t = S.histogram(), S.transitions()
        up_down, blocks = [0, 1, 0, 1], [0, 0, 1, 1]
        self.assertTrue(h.equivalent(up_down, blocks))
        runs = t.queries["runs"].direct
        self.assertEqual((runs(up_down), runs(blocks)), (4, 2))
        self.assertTrue(S.separates(h, up_down, blocks, runs))
        self.assertFalse(t.equivalent(up_down, blocks))

    def test_three_step_patterns_are_not_a_function_of_the_transitions(self):
        t = S.transitions()
        d1, d2 = list("abaca"), list("acaba")
        self.assertTrue(t.equivalent(d1, d2))
        pattern = lambda d: sum(1 for i in range(len(d) - 2) if d[i:i + 3] == list("bac"))
        self.assertEqual((pattern(d1), pattern(d2)), (1, 0))
        self.assertTrue(S.separates(t, d1, d2, pattern))

    def test_the_minimum_is_not_a_function_of_the_power_sums(self):
        self.assertTrue(S.separates(S.power_sums(2), [1, 5, 6], [2, 3, 7], min))


class DatasetEquivalence(unittest.TestCase):
    def test_refinement_between_summaries(self):
        pool = [[1, 5, 6], [2, 3, 7], [6, 5, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 2, 3], [1, 3, 3], [1], []]
        h, p2, p3, e, t = S.histogram(), S.power_sums(2), S.power_sums(3), S.extremes(), S.transitions()
        for fine, coarse in ((h, p2), (h, p3), (h, e), (p3, p2), (t, h), (t, e)):
            self.assertEqual(S.refines(fine, coarse, pool), (True, None), (fine.name, coarse.name))
        ok, witness = S.refines(p2, h, pool)
        self.assertFalse(ok)
        self.assertEqual(witness, ([1, 5, 6], [2, 3, 7]))
        self.assertFalse(S.refines(h, t, pool)[0])
        self.assertFalse(S.refines(e, p2, pool)[0])
        self.assertFalse(S.refines(p2, e, pool)[0])                     # neither refines the other

    def test_declared_queries_are_constant_on_a_class(self):
        g = S.gram(2)
        d1 = [(1, 0), (5, 0), (6, 1)]
        d2 = [(6, 1), (1, 0), (5, 0)]
        self.assertTrue(g.equivalent(d1, d2))
        for name, args in (("mean", (0,)), ("covariance", (0, 1)), ("slope", (1, 0))):
            self.assertEqual(g.queries[name].direct(d1, *args), g.queries[name].direct(d2, *args))

    def test_equal_states_do_not_mean_equal_data(self):
        self.assertTrue(S.gram(1).equivalent([(1,), (5,), (6,)], [(2,), (3,), (7,)]))
        self.assertTrue(S.extremes().equivalent([1, 2, 3], [1, 3, 3]))
        self.assertTrue(S.histogram().equivalent([1, 2, 2], [2, 1, 2]))


class Removal(unittest.TestCase):
    def test_removal_is_exact_where_the_observation_was_present(self):
        h, data = S.histogram(), values(9)
        state = h.compile(data)
        for x in data[:10]:
            state = h.without(state, x)
        self.assertEqual(state, h.compile(data[10:]))
        g, table = S.gram(3), rows(9)
        self.assertEqual(g.without(g.compile(table), table[4]), g.compile(table[:4] + table[5:]))

    def test_histogram_detects_an_absent_value(self):
        h = S.histogram()
        with self.assertRaises(S.NotRemovable):
            h.without(h.compile([1, 2, 2]), 3)
        with self.assertRaises(S.NotRemovable):
            h.without(h.without(h.compile([1]), 1), 1)

    def test_gram_detects_some_absent_rows_and_not_others(self):
        g = S.gram(1)
        with self.assertRaises(S.NotRemovable):
            g.without(g.compile([(1,), (1,)]), (5,))                    # what is left is impossible
        with self.assertRaises(S.NotRemovable):
            g.without(g.identity(), (0,))
        # 2 was never in {1, 5, 6}; what is left is the state of {3, 7}, so nothing can object
        after = g.without(g.compile([(1,), (5,), (6,)]), (2,))
        self.assertEqual(after, g.compile([(3,), (7,)]))

    def test_power_sums_cannot_detect_an_absent_value(self):
        p = S.power_sums(2)
        after = p.without(p.compile([1, 5]), 2)
        self.assertEqual(after, (1, 4, 22))                             # one value, 4, with square 22
        self.assertNotEqual(after[1] ** 2, after[0] * after[2])         # the state of no dataset
        with self.assertRaises(S.NotRemovable):
            p.without(p.identity(), 0)

    def test_extremes_cannot_be_removable(self):
        e = S.extremes()
        d1, d2 = [1, 2, 3], [1, 3, 3]
        self.assertEqual(e.compile(d1), e.compile(d2))                  # one state...
        self.assertNotEqual(e.compile(d1[1:]), e.compile(d2[1:]))       # ...two answers after removing 1
        with self.assertRaises(S.NotRemovable):
            e.without(e.compile(d1), 1)

    def test_merging_needs_no_inverse(self):
        e = S.extremes()
        self.assertEqual(e.merge([e.compile([4, 9]), e.compile([]), e.compile([-2])]), (3, -2, 9))


class Approximate(unittest.TestCase):
    def test_float_moments_break_the_laws_and_say_so(self):
        f = S.float_moments()
        self.assertEqual(f.exactness, S.APPROXIMATE)
        data = [10 ** 16, 1, -10 ** 16, 1]
        laws = {v.law for v in S.check_laws(f, [data])}
        self.assertIn("L3 commutativity", laws)
        self.assertIn("L5 preservation", laws)
        self.assertNotEqual(f.compile(data), f.compile(data[::-1]))
        exact = S.power_sums(2)
        self.assertEqual(S.check_laws(exact, [data], QUERY_ARGS["power_sums"]), [])
        self.assertEqual(exact.query(exact.compile(data), "moment", 1), F(1, 2))
        self.assertEqual(exact.compile(data), exact.compile(data[::-1]))

    def test_one_pass_float_variance_can_lose_every_digit(self):
        data = [10 ** 9 + d for d in (0, 1, 2)]
        f, p = S.float_moments(), S.power_sums(2)
        self.assertEqual(p.query(p.compile(data), "central_moment", 2), F(2, 3))
        approx = f.query(f.compile(data), "variance")
        self.assertGreater(abs(approx - 2 / 3), 0.1)

    def test_exact_summaries_refuse_floats(self):
        for s in (S.histogram(), S.power_sums(2)):
            with self.assertRaises(StrictTypeError):
                s.lift(0.5)
        with self.assertRaises(StrictTypeError):
            S.gram(1).lift((0.5,))


class Queries(unittest.TestCase):
    def test_histogram_answers(self):
        h = S.histogram()
        state = h.compile([3, 1, 2, 2, 5, 2, 1])
        self.assertEqual(h.query(state, "median"), 2)
        self.assertEqual(h.query(state, "quantile", F(1, 7)), 1)
        self.assertEqual(h.query(state, "quantile", 1), 5)
        self.assertEqual(h.query(state, "mode"), 2)
        self.assertEqual(h.query(state, "cdf", 2), 5)
        self.assertEqual((h.query(state, "min"), h.query(state, "max"), h.query(state, "distinct")), (1, 5, 4))
        with self.assertRaises(DomainError):
            h.query(state, "quantile", 0)
        with self.assertRaises(DomainError):
            h.query(h.identity(), "median")
        with self.assertRaises(S.UnsupportedQuery):
            h.query(state, "runs")

    def test_transition_answers(self):
        t = S.transitions()
        state = t.compile(list("uuddudu"))
        self.assertEqual(t.query(state, "transition", "u", "d"), 2)
        self.assertEqual(t.query(state, "runs"), 5)
        self.assertEqual((t.query(state, "first"), t.query(state, "last")), ("u", "u"))
        self.assertEqual(t.query(state, "count_of", "u"), 4)
        self.assertEqual(t.query(t.identity(), "runs"), 0)


if __name__ == "__main__":
    unittest.main()
