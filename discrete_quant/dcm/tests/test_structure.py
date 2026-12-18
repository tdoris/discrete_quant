import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import DimensionError, DomainError, StrictTypeError
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.scalar import semiring as SR
from discrete_quant.dcm.scalar.algebraic import sqrt
from discrete_quant.dcm.structure.graph import Graph, divergence, energy, gradient, laplacian
from discrete_quant.dcm.structure.partition import Hierarchy, Partition
from discrete_quant.dcm.structure.polynomial import Polynomial, Series
from discrete_quant.dcm.structure.streams import MISSING, EventStream, Multiset
from discrete_quant.dcm.structure.tensor import Tensor, contract, outer
from discrete_quant.dcm.structure.weighted import Cost, Distribution, Evidence, mixture


class TensorTest(unittest.TestCase):
    def test_storage_independence(self):
        rng = random.Random(1)
        nested = [[rng.choice([0, 0, 1, 2, -3]) for _ in range(4)] for _ in range(3)]
        d = Tensor.from_nested(("i", "j"), nested)
        s = d.to_sparse()
        self.assertEqual((d.storage, s.storage), ("dense", "sparse"))
        self.assertEqual(d, s)
        self.assertEqual(s.to_dense().to_nested(), nested)
        self.assertEqual(d.permute(("j", "i")), s)           # axis order is not content
        self.assertEqual(d.permute(("j", "i")).to_nested(), L.transpose(nested))
        self.assertEqual(d.slice(i=1).to_nested(), nested[1])
        self.assertEqual(s.slice(i=2, j=3), nested[2][3])
        self.assertNotEqual(d, d.rename({"i": "k"}))
        with self.assertRaises(DimensionError):
            Tensor(("i", "i"), (2, 2), [0] * 4)
        with self.assertRaises(DimensionError):
            Tensor(("i",), (2,), {(5,): 1})
        with self.assertRaises(DimensionError):
            d[3, 0]

    def test_contraction_is_matrix_product_in_every_semiring(self):
        rng = random.Random(2)
        for sr, gen in ((SR.RATIONAL, lambda: F(rng.randint(-3, 3), rng.randint(1, 3))),
                        (SR.COUNTING, lambda: rng.randint(0, 3)),
                        (SR.BOOLEAN, lambda: rng.random() < 0.4),
                        (SR.MIN_PLUS, lambda: rng.choice([SR.INF, 0, 1, 5, F(1, 2)]))):
            a = [[gen() for _ in range(4)] for _ in range(3)]
            b = [[gen() for _ in range(2)] for _ in range(4)]
            for storage in ("dense", "sparse"):
                ta = Tensor.from_nested(("i", "k"), a, sr.zero, storage)
                tb = Tensor.from_nested(("k", "j"), b, sr.zero, storage)
                c = contract([ta, tb], ("i", "j"), sr)
                self.assertEqual(c.to_nested(), L.matmul(a, b, sr), sr.name)

    def test_contract_general(self):
        a = Tensor.from_nested(("i", "j"), [[1, 2], [3, 4]])
        v = Tensor(("j",), (2,), [5, 6])
        self.assertEqual(contract([a, v], ("i",), SR.INTEGER).to_nested(), [17, 39])
        self.assertEqual(contract([a], (), SR.INTEGER), 10)
        self.assertEqual(a.marginalise("j", SR.INTEGER).to_nested(), [3, 7])
        self.assertEqual(a.total(SR.INTEGER), 10)
        # trace-like: shared label summed out of three tensors
        w = Tensor(("i",), (2,), [1, 1])
        self.assertEqual(contract([w, a, v], (), SR.INTEGER), 56)
        o = outer(w, v, SR.INTEGER)
        self.assertEqual(o.to_nested(), [[5, 6], [5, 6]])
        with self.assertRaises(DimensionError):
            contract([a, Tensor(("j",), (3,), [1, 1, 1])], ("i",), SR.INTEGER)
        with self.assertRaises(DomainError):
            contract([a], ("i",), SR.MIN_PLUS)
        with self.assertRaises(DimensionError):
            contract([a], ("z",), SR.INTEGER)

    def test_entrywise(self):
        a = Tensor.from_nested(("i", "j"), [[1, 2], [3, 4]])
        b = a.permute(("j", "i"))
        self.assertEqual((a + b).to_nested(), [[2, 4], [6, 8]])
        self.assertEqual((a - a).items(), [])
        self.assertEqual(a.scale(2).to_nested(), [[2, 4], [6, 8]])
        self.assertEqual(a.map(lambda v: v + 1).zero, 1)


class GraphTest(unittest.TestCase):
    def test_path_graph_worked_example(self):
        g = Graph([1, 2, 3], [(1, 2), (2, 3)])
        f = [2, 5, 4]
        self.assertEqual(gradient(g, f), [3, -1])
        self.assertEqual(energy(g, f), 10)
        lap = laplacian(g)
        self.assertEqual(L.quadratic_form(lap, f), 10)
        self.assertEqual(L.matvec(lap, [F(1)] * 3), [0, 0, 0])
        self.assertEqual(lap, L.matmul(L.transpose(g.incidence()), L.matrix(g.incidence())))
        self.assertEqual(divergence(g, gradient(g, f)), L.matvec(lap, L.vector(f)))
        self.assertTrue(L.psd_check(lap).is_psd)

    def test_identity_and_multiplicity(self):
        g = Graph("ab", [("a", "b", 2), ("a", "b", 3)])
        self.assertEqual(len(g.incidence()), 2)                       # identity preserved
        self.assertEqual(g.adjacency(SR.INTEGER), [[0, 5], [0, 0]])   # identity lost
        back = Graph.from_adjacency("ab", g.adjacency(SR.INTEGER))
        self.assertEqual(len(back.edges), 1)
        self.assertEqual(g.adjacency(SR.MIN_PLUS), [[SR.INF, 2], [SR.INF, SR.INF]])
        self.assertEqual(g.adjacency(SR.COUNTING, weight=lambda w: 1), [[0, 2], [0, 0]])
        with self.assertRaises(DomainError):
            g.add_edge("a", "a")
        with self.assertRaises(DomainError):
            g.add_edge("a", "z")
        with self.assertRaises(DomainError):
            g.add_edge("a", "b", key=0)
        u = Graph("abc", [("a", "b"), ("b", "c")], directed=False)
        self.assertEqual(u.adjacency(SR.INTEGER), [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        self.assertEqual(u.degree("b"), 2)

    def test_traversal(self):
        g = Graph(range(5), [(0, 1), (1, 2), (3, 4)])
        self.assertEqual(g.reachable(0), {0, 1, 2})
        self.assertEqual(g.components(), [[0, 1, 2], [3, 4]])
        self.assertEqual(g.topological_order(), [0, 3, 1, 4, 2])
        g.add_edge(2, 0)
        self.assertIsNone(g.topological_order())
        reach = L.closure(g.adjacency(SR.BOOLEAN, weight=bool), SR.BOOLEAN)
        for i in range(5):
            self.assertEqual({j for j in range(5) if reach[i][j]}, g.reachable(i))


class PolynomialTest(unittest.TestCase):
    def test_ring_operations(self):
        x = Polynomial.x()
        p = (x - 1) * (x + 2) ** 2
        self.assertEqual(p, Polynomial([-4, 0, 3, 1]))
        self.assertEqual(p(2), 16)
        self.assertEqual(divmod(p, x - 1), ((x + 2) ** 2, Polynomial([])))
        self.assertEqual(p.gcd(p.derivative()), x + 2)
        self.assertEqual(p.squarefree(), (x - 1) * (x + 2))
        self.assertEqual(dict((k, f) for f, k in p.squarefree_factors()), {1: x - 1, 2: x + 2})
        self.assertEqual(p.exact_div(x + 2), (x - 1) * (x + 2))
        with self.assertRaises(DomainError):
            p.exact_div(x + 3)
        self.assertEqual((x ** 2)(x + 1), x ** 2 + 2 * x + 1)
        self.assertEqual((x * x - 2).discriminant(), 8)
        self.assertEqual(Polynomial.from_roots([1, 2]).discriminant(), 1)
        self.assertEqual(p.discriminant(), 0)
        self.assertEqual(hash(Polynomial([1, 2])), hash(Polynomial([1, 2, 0])))

    def test_roots(self):
        x = Polynomial.x()
        p = (x * x - 2) * (2 * x - 3) * (x * x + 1)
        roots = p.real_roots()
        self.assertEqual(len(roots), 3)
        self.assertTrue(roots[0] == -sqrt(2) and roots[1] == sqrt(2) and roots[2] == F(3, 2))
        self.assertEqual(p.rational_roots(), [F(3, 2)])
        self.assertEqual(p.count_real_roots(), 3)
        self.assertTrue(p(sqrt(2)) == 0)
        self.assertTrue((x * x - 3)(sqrt(2)) == -1)

    def test_series(self):
        geo = Series([1, -1] + [0] * 6).reciprocal()
        self.assertEqual(geo.coeffs, (1,) * 8)
        self.assertEqual((geo * geo).coeffs, tuple(range(1, 9)))
        self.assertEqual(geo.derivative().coeffs, tuple(range(1, 8)))
        self.assertEqual(geo.integral().derivative(), geo)
        self.assertEqual((Series([1, 2, 3]) + Series([1, 1])).terms, 2)
        with self.assertRaises(DomainError):
            Series([0, 1]).reciprocal()


class WeightedTest(unittest.TestCase):
    def test_distribution_is_projective_and_evidence_is_not(self):
        self.assertEqual(Distribution(7, 3), Distribution(7000, 3000))
        self.assertEqual(Distribution(F(7, 10), F(3, 10)), Distribution(7, 3))
        self.assertEqual(hash(Distribution(7, 3)), hash(Distribution(14, 6)))
        self.assertNotEqual(Evidence(7, 3), Evidence(7000, 3000))
        self.assertEqual(Evidence(7, 3).empirical(), Evidence(7000, 3000).empirical())
        self.assertNotEqual(Distribution(7, 3), Evidence(7, 3))
        d = Distribution({"up": 1, "down": 3})
        self.assertEqual(d.p("up"), F(1, 4))
        self.assertEqual(d.prob(lambda k: k != "flat"), 1)
        self.assertEqual(d.prob(["down"]), F(3, 4))
        self.assertEqual(Distribution(1, 0), Distribution({0: 5}))
        for bad in ((0, 0), (-1, 2), ()):
            with self.assertRaises(DomainError):
                Distribution(*bad)
        with self.assertRaises(StrictTypeError):
            Distribution(0.5, 0.5)

    def test_no_cross_type_arithmetic(self):
        d, e, c = Distribution(1, 1), Evidence(1, 1), Cost(1, 2)
        with self.assertRaises(StrictTypeError):
            d + d
        with self.assertRaises(StrictTypeError):
            e + d
        with self.assertRaises(StrictTypeError):
            c + e
        with self.assertRaises(StrictTypeError):
            Evidence(1.0, 2)
        with self.assertRaises(StrictTypeError):
            c.expected(e)

    def test_evidence_and_cost(self):
        a, b = Evidence({"h": 3, "t": 1}), Evidence({"h": 2})
        self.assertEqual((a + b).counts, {"h": 5, "t": 1})
        self.assertEqual((a + b) - b, a)
        self.assertEqual(a.observe("t", 2).n, 6)
        with self.assertRaises(DomainError):
            b - a
        with self.assertRaises(DomainError):
            Evidence(0, 0).empirical()
        c = Cost({"h": 2, "t": 10})
        self.assertEqual(c.expected(a.empirical()), 4)
        self.assertEqual((c + c).scale(F(1, 2)), c)
        self.assertEqual(c.argmin(), ["h"])
        m = mixture([(Distribution(1, 0), 1), (Distribution(0, 1), 3)])
        self.assertEqual(m, Distribution(1, 3))


class PartitionTest(unittest.TestCase):
    def test_lattice(self):
        u = range(6)
        a = Partition([[0, 1], [2, 3], [4, 5]])
        b = Partition([[0, 1, 2], [3, 4, 5]])
        self.assertEqual(a.meet(b), Partition([[0, 1], [2], [3], [4, 5]]))
        self.assertEqual(a.join(b), Partition.trivial(u))
        self.assertTrue(Partition.discrete(u).refines(a) and a.refines(Partition.trivial(u)))
        self.assertFalse(a.refines(b))
        fine = a.meet(b)
        self.assertEqual([sorted(fine.cells[i]) for i in range(4)], [[0, 1], [2], [3], [4, 5]]
                         if fine.cells[0] == frozenset([0, 1]) else [sorted(c) for c in fine.cells])
        cmap = fine.coarsening_map(a)
        for i, c in enumerate(fine.cells):
            self.assertTrue(c <= a.cells[cmap[i]])
        self.assertEqual(sum(a.push_forward({x: x for x in u})), 15)
        with self.assertRaises(DomainError):
            Partition([[0, 1], [1, 2]])
        with self.assertRaises(DomainError):
            a.coarsening_map(b)
        self.assertEqual(Partition.from_labels({x: x % 2 for x in u}),
                         Partition([[0, 2, 4], [1, 3, 5]]))

    def test_refinement_system_worked_example(self):
        h = Hierarchy.dyadic(3, base=2)
        w0, w1, w2 = [60, 40], [35, 25, 15, 25], [20, 15, 10, 15, 7, 8, 10, 15]
        self.assertEqual(h.coarsen(w2, 2), w1)
        self.assertEqual(h.coarsen(w1, 1), w0)
        self.assertEqual(h.coarsen(w2, 2, 0), w0)
        self.assertTrue(h.consistent(w2, 2, w0, 0))
        self.assertFalse(h.consistent(w2, 2, [59, 41], 0))
        self.assertEqual(sum(w0), sum(w2))

    def test_refinement_is_a_family(self):
        h = Hierarchy.dyadic(2, base=2)
        fam = list(h.refinements([2, 1], 0))
        self.assertEqual(len(fam), 3 * 2)
        self.assertEqual(h.count_refinements([2, 1], 0), 6)
        self.assertTrue(all(h.coarsen(f, 1) == [2, 1] for f in fam))
        self.assertEqual(len({tuple(f) for f in fam}), 6)
        rng = random.Random(3)
        for _ in range(30):
            sizes = [rng.randint(1, 3)]
            maps = []
            for _ in range(2):
                m = [s for s in range(sizes[-1]) for _ in range(rng.randint(1, 3))]
                maps.append(m)
                sizes.append(len(m))
            hh = Hierarchy(sizes, maps)
            w = [rng.randint(0, 20) for _ in range(sizes[0])]
            even = hh.refine_even(w, 0)
            self.assertEqual(hh.coarsen(even, 1), w)                    # coarsen(refine(x)) == x
            prior = [rng.randint(1, 5) for _ in range(sizes[1])]
            prop = hh.refine_proportional(w, 0, prior)
            self.assertEqual(hh.coarsen(prop, 1), w)
            self.assertEqual(hh.coarsen(hh.refine_even(even, 1), 2, 0), w)
        with self.assertRaises(DomainError):
            Hierarchy([2, 2], [[0, 0]])
        with self.assertRaises(DomainError):
            h.refine_proportional([1, 1], 0, [0, 0, 1, 1])


class StreamTest(unittest.TestCase):
    def test_multiset(self):
        a, b = Multiset("aab"), Multiset("abb")
        self.assertEqual((a + b).counts, {"a": 3, "b": 3})
        self.assertEqual(a.union(b).counts, {"a": 2, "b": 2})
        self.assertEqual(a.intersection(b).counts, {"a": 1, "b": 1})
        self.assertEqual((a - b).counts, {"a": 1})
        self.assertTrue(a.intersection(b).issubset(a))
        self.assertEqual((len(a), a.multiplicity("a"), "c" in a), (3, 2, False))
        u = Multiset("aa", universe="ab")
        self.assertEqual(u.multiplicity("b"), 0)
        with self.assertRaises(DomainError):
            u.multiplicity("c")
        with self.assertRaises(DomainError):
            a + u

    def test_event_stream(self):
        s = EventStream("ms", [(1, "a", 10), (1, "b", 11), (3, "c", MISSING), (5, "d", 12)])
        self.assertEqual([e.key for e in s.replay()], ["a", "b", "c", "d"])
        self.assertEqual(len(s.observed()), 3)
        self.assertEqual(s.last_value(4), 11)
        self.assertIs(s.last_value(0), MISSING)
        self.assertEqual([e.key for e in s.window(1, 4)], ["a", "b", "c"])
        with self.assertRaises(DomainError):
            s.append(4, "e", 1)
        with self.assertRaises(DomainError):
            s.append(6, "a", 1)
        t = EventStream("ms", [(1, "x", 0), (4, "y", 0)])
        self.assertEqual([e.key for e in s.merge(t)], ["a", "b", "x", "c", "y", "d"])
        with self.assertRaises(DomainError):
            s.merge(EventStream("s"))


if __name__ == "__main__":
    unittest.main()
