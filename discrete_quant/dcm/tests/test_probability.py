import itertools
import random
import unittest
from collections import Counter
from fractions import Fraction as F
from math import comb, factorial

from discrete_quant.dcm.core import BitSource, DomainError, StrictTypeError
from discrete_quant.dcm.probability import bayes, inference, markov, sampling
from discrete_quant.dcm.probability.space import (Space, binomial_cdf, binomial_pmf, geometric_pmf,
                                   hypergeometric_pmf, multinomial_pmf, negative_binomial_pmf)
from discrete_quant.dcm.scalar import semiring as SR
from discrete_quant.dcm.structure.tensor import Tensor
from discrete_quant.dcm.structure.weighted import Distribution


class SpaceTest(unittest.TestCase):
    def test_dice(self):
        die = Space.uniform(range(1, 7))
        two = die.product(die)
        total = two.map(sum)
        self.assertEqual(total.p(7), F(1, 6))
        self.assertEqual(two.prob(lambda o: o[0] == o[1]), F(1, 6))
        self.assertEqual(die.expectation(), F(7, 2))
        self.assertEqual(die.variance(), F(35, 12))
        self.assertEqual(two.covariance(lambda o: o[0], lambda o: o[1]), 0)
        self.assertEqual(two.covariance(lambda o: o[0], sum), F(35, 12))
        self.assertTrue(two.independent(lambda o: o[0] % 2 == 0, lambda o: o[1] > 4))
        self.assertFalse(two.independent(lambda o: o[0] == 6, lambda o: sum(o) == 12))
        self.assertTrue(two.independent(lambda o: o[0] == 3, lambda o: sum(o) == 7))
        cond = two.given(lambda o: sum(o) >= 10)
        self.assertEqual(cond.prob(lambda o: o[0] == 6), F(1, 2))
        with self.assertRaises(DomainError):
            two.given(lambda o: sum(o) > 12)
        self.assertEqual(die.power(3).map(sum).p(3), F(1, 216))
        self.assertEqual(die.quantile(F(1, 2)), 3)
        self.assertEqual(die.cdf(2), F(1, 3))
        self.assertEqual(die.quantile(1), 6)

    def test_families(self):
        self.assertEqual(sum(binomial_pmf(10, k, F(3, 10)) for k in range(11)), 1)
        self.assertEqual(binomial_cdf(4, 1, F(1, 2)), F(5, 16))
        self.assertEqual(sum(hypergeometric_pmf(20, 7, 5, k) for k in range(6)), 1)
        self.assertEqual(hypergeometric_pmf(5, 2, 2, 2), F(1, 10))
        self.assertEqual(multinomial_pmf([1, 1], [F(1, 2), F(1, 2)]), F(1, 2))
        self.assertEqual(geometric_pmf(3, F(1, 2)), F(1, 8))
        self.assertEqual(negative_binomial_pmf(0, 2, F(1, 2)), F(1, 4))
        coin = Space({1: 3, 0: 7}).power(5).map(sum)
        for k in range(6):
            self.assertEqual(coin.p(k), binomial_pmf(5, k, F(3, 10)))
        with self.assertRaises(DomainError):
            binomial_pmf(3, 1, F(3, 2))
        with self.assertRaises(StrictTypeError):
            binomial_pmf(3, 1, 0.5)


class BayesTest(unittest.TestCase):
    def test_worked_example(self):
        b = bayes.Belief({"A": 1, "B": 9})
        b1 = b.update({"A": 8, "B": 1})
        self.assertEqual(b1.weights, {"A": 8, "B": 9})
        b2 = b1.update({"A": 8, "B": 1})
        self.assertEqual((b2.weights, b2.observations), ({"A": 64, "B": 9}, 2))
        self.assertEqual(b2.p("A"), F(64, 73))
        self.assertEqual(b2.odds("A", "B"), F(64, 9))
        # rational likelihoods and order independence
        x = b.update({"A": F(4, 5), "B": F(1, 10)}).update({"A": F(1, 3), "B": F(2, 3)})
        y = b.update({"A": F(1, 3), "B": F(2, 3)}).update({"A": F(4, 5), "B": F(1, 10)})
        self.assertEqual(x.posterior(), y.posterior())
        self.assertEqual(x.reduced().posterior(), x.posterior())
        with self.assertRaises(DomainError):
            b.update({"A": 1})
        with self.assertRaises(DomainError):
            bayes.Belief({"A": 1, "B": 0}).update({"A": 0, "B": 1})

    def test_urn_matches_beta_bernoulli(self):
        def beta(a, b):
            return F(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))

        urn = bayes.Urn(2, 3)
        self.assertEqual(urn.predictive(), F(2, 5))
        for seq in itertools.product((0, 1), repeat=5):
            s, f = sum(seq), 5 - sum(seq)
            self.assertEqual(urn.sequence_probability(seq), beta(2 + s, 3 + f) / beta(2, 3))
        after = urn.observe_all([1, 1, 0])
        self.assertEqual((after.success, after.failure), (4, 4))
        self.assertEqual(after.evidence().counts, {1: 2, 0: 1})
        self.assertEqual(sum(urn.sequence_probability(s) for s in itertools.product((0, 1), repeat=4)), 1)
        with self.assertRaises(DomainError):
            bayes.Urn(0, 1)


class MarkovTest(unittest.TestCase):
    def test_evolution_and_stationary(self):
        k = markov.Kernel([[F(1, 2), F(1, 2)], [F(1, 4), F(3, 4)]], states="ab")
        self.assertEqual((k.matrix, k.denominator), ([[2, 2], [1, 3]], 4))
        w, d = k.evolve("a", 3)
        self.assertEqual(d, 64)
        self.assertEqual(sum(w), 64)
        p = [[F(1, 2), F(1, 2)], [F(1, 4), F(3, 4)]]
        v = [F(1), F(0)]
        for _ in range(3):
            v = [v[0] * p[0][j] + v[1] * p[1][j] for j in range(2)]
        self.assertEqual([F(x, d) for x in w], v)
        pi = k.stationary()
        self.assertEqual(pi, Distribution({"a": 1, "b": 2}))
        self.assertEqual(k.after(pi, 5), pi)
        self.assertTrue(k.is_irreducible())
        self.assertEqual(k.p("a", "b"), F(1, 2))
        self.assertEqual(markov.Kernel([[2, 2], [1, 3]]).matrix, [[2, 2], [1, 3]])
        with self.assertRaises(DomainError):
            markov.Kernel([[1, 2], [1, 1]])
        with self.assertRaises(DomainError):
            markov.Kernel([[1, 0], [0, 1]]).stationary()

    def test_gamblers_ruin(self):
        n = 5
        rows = []
        for i in range(n + 1):
            row = [0] * (n + 1)
            if i in (0, n):
                row[i] = 2
            else:
                row[i - 1] = row[i + 1] = 1
            rows.append(row)
        k = markov.Kernel(rows)
        self.assertEqual(k.absorbing_states(), [0, n])
        win = k.absorption({n})
        self.assertEqual([win[i] for i in range(n + 1)], [F(i, n) for i in range(n + 1)])
        self.assertFalse(k.is_irreducible())


class SamplingTest(unittest.TestCase):
    def test_uniform_is_exact_over_all_bit_strings(self):
        # enumerate every 6-bit string: accepted draws are equally divided
        counts = Counter()
        for value in range(64):
            src = BitSource.replay([(value >> (5 - i)) & 1 for i in range(6)])
            try:
                counts[sampling.uniform_int(5, src)] += F(1, 2 ** src.used)
            except Exception:
                pass
        self.assertEqual(len(set(counts.values())), 1)

    def test_samplers_match_their_distributions(self):
        dist = Distribution({"a": 1, "b": 2, "c": 5})
        roller = sampling.Fldr(dist)
        for draw in (lambda s: sampling.sample(dist, s), roller.draw):
            src = BitSource(11)
            got = Counter(draw(src) for _ in range(16000))
            for k, w in dist.weights.items():
                self.assertAlmostEqual(got[k] / 16000, w / 8, delta=0.02)
        src = BitSource(3)
        hits = sum(sampling.bernoulli(F(1, 3), src) for _ in range(30000))
        self.assertAlmostEqual(hits / 30000, 1 / 3, delta=0.01)
        self.assertTrue(sampling.bernoulli(1, src))
        self.assertFalse(sampling.bernoulli(0, src))

    def test_fldr_exact_by_enumeration(self):
        dist = Distribution({"a": 1, "b": 2, "c": 3})   # total 6, k = 3
        roller = sampling.Fldr(dist)
        # One round reads at most k = 3 bits. Over the 8 equally likely
        # 3-bit strings, outcome i must be returned on exactly w_i of them
        # and the remaining 8 - 6 must restart (and run out of replay bits).
        mass, depth = Counter(), 3
        for value in range(1 << depth):
            src = BitSource.replay([(value >> (depth - 1 - i)) & 1 for i in range(depth)])
            try:
                mass[roller.draw(src)] += 1
            except Exception:
                mass[None] += 1
        self.assertEqual(mass[None], 2)
        for k, w in dist.weights.items():
            self.assertEqual(mass[k], w)

    def test_reproducible_and_structural(self):
        a = sampling.shuffle(range(20), BitSource(5))
        self.assertEqual(a, sampling.shuffle(range(20), BitSource(5)))
        self.assertEqual(sorted(a), list(range(20)))
        pick = sampling.choose(range(10), 4, BitSource(6))
        self.assertEqual((len(pick), pick), (4, sorted(pick)))
        counts = Counter()
        src = BitSource(9)
        for _ in range(6000):
            counts[tuple(sampling.choose("abc", 2, src))] += 1
        self.assertEqual(len(counts), 3)
        self.assertTrue(all(abs(v / 6000 - 1 / 3) < 0.03 for v in counts.values()))
        self.assertEqual(len(sampling.bootstrap_indices(7, src)), 7)
        self.assertEqual(sampling.expected_bits(Distribution(1, 1, 1)), F(8, 3))
        with self.assertRaises(StrictTypeError):
            sampling.uniform_int(3, random.Random(1))


class InferenceTest(unittest.TestCase):
    def test_elimination_matches_brute_force(self):
        rng = random.Random(4)
        for _ in range(25):
            names = "abcde"[:rng.randint(2, 5)]
            card = {v: rng.randint(2, 3) for v in names}
            factors = []
            for _ in range(rng.randint(1, 4)):
                scope = rng.sample(names, rng.randint(1, min(3, len(names))))
                shape = [card[v] for v in scope]
                size = 1
                for s in shape:
                    size *= s
                factors.append(Tensor(scope, shape, [F(rng.randint(0, 4)) for _ in range(size)], F(0)))
            used = [v for v in names if any(v in f.axes for f in factors)]
            total = F(0)
            best = F(0)
            for assign in itertools.product(*[range(card[v]) for v in used]):
                env = dict(zip(used, assign))
                val = F(1)
                for f in factors:
                    val *= f[tuple(env[a] for a in f.axes)]
                total += val
                best = max(best, val)
            self.assertEqual(inference.eliminate(factors), total)
            self.assertEqual(inference.eliminate(factors, order=list(reversed(used))), total)
            self.assertEqual(inference.eliminate(factors, (), SR.MAX_PRODUCT), best)
            keep = (used[0],)
            table = inference.eliminate(factors, keep)
            self.assertEqual(sum(v for _, v in table.items()), total)
            assign, value = inference.most_probable(factors, {v: card[v] for v in used})
            self.assertEqual(value, best)
            val = F(1)
            for f in factors:
                val *= f[tuple(assign[a] for a in f.axes)]
            self.assertEqual(val, best)

    def test_model_counting(self):
        clauses = [[1, 2], [-1, 3], [-2, -3]]
        brute = sum(1 for bits in itertools.product((0, 1), repeat=3)
                    if all(any(bits[abs(l) - 1] == (l > 0) for l in c) for c in clauses))
        self.assertEqual(inference.model_count(3, clauses), brute)
        self.assertEqual(inference.model_count(2, []), 4)
        self.assertEqual(inference.model_count(1, [[1], [-1]]), 0)
        w = {1: F(1, 4), -1: F(3, 4), 2: F(1, 2), -2: F(1, 2)}
        self.assertEqual(inference.model_count(2, [[1, 2]], w), 1 - F(3, 4) * F(1, 2))

    def test_bayes_net_and_intervention(self):
        # Z confounds X and Y; X has no effect on Y.
        net = inference.BayesNet()
        net.add("z", 2, (), {(): [1, 1]})
        net.add("x", 2, ("z",), {0: [9, 1], 1: [1, 9]})
        net.add("y", 2, ("z",), {0: [8, 2], 1: [2, 8]})
        self.assertEqual(net.marginal(["y"]).p((1,)), F(1, 2))
        seen = net.marginal(["y"], {"x": 1}).p((1,))
        done = net.do({"x": 1}).marginal(["y"]).p((1,))
        self.assertEqual(seen, F(37, 50))       # association through the confounder
        self.assertEqual(done, F(1, 2))         # no causal effect
        self.assertEqual(net.probability({"x": 1, "y": 1}), F(1, 2) * F(1, 10) * F(2, 10) + F(1, 2) * F(9, 10) * F(8, 10))
        joint = net.marginal(["x", "y", "z"])
        self.assertEqual(sum(joint.p(o) for o in joint.outcomes), 1)
        with self.assertRaises(DomainError):
            net.add("w", 2, ("nope",), {})
        with self.assertRaises(DomainError):
            net.add("w", 2, ("z",), {0: [1, 1]})
        with self.assertRaises(DomainError):
            net.marginal(["x"], {"x": 1})


if __name__ == "__main__":
    unittest.main()
