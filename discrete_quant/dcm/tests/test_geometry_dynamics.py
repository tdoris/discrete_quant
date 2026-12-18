import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import Budget, DomainError, ResourceLimit
from discrete_quant.dcm.dynamics import decision, system
from discrete_quant.dcm.geometry import predicates as G
from discrete_quant.dcm.geometry.complex import SimplicialComplex


class PredicateTest(unittest.TestCase):
    def test_orientation_degeneracies(self):
        self.assertEqual(G.orient2d((0, 0), (1, 0), (0, 1)), 1)
        self.assertEqual(G.orient2d((0, 0), (0, 1), (1, 0)), -1)
        self.assertEqual(G.orient2d((0, 0), (1, 1), (2, 2)), 0)
        # a point off the line by 1e-30: no tolerance is involved
        tiny = F(1, 10 ** 30)
        self.assertEqual(G.orient2d((0, 0), (1, 1), (2, 2 + tiny)), 1)
        self.assertEqual(G.orient2d(("0.1", "0.1"), ("0.2", "0.2"), ("0.3", "0.3")), 0)
        self.assertEqual(G.orient3d((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), 1)
        self.assertEqual(G.orient3d((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)), 0)

    def test_incircle(self):
        a, b, c = (0, 0), (2, 0), (0, 2)
        self.assertEqual(G.incircle(a, b, c, (1, 1)), 1)
        self.assertEqual(G.incircle(a, b, c, (2, 2)), 0)       # cocircular
        self.assertEqual(G.incircle(a, b, c, (3, 3)), -1)
        self.assertEqual(G.incircle(a, c, b, (1, 1)), 1)       # orientation-independent
        with self.assertRaises(DomainError):
            G.incircle((0, 0), (1, 1), (2, 2), (0, 1))

    def test_segments(self):
        C = G.Crossing
        self.assertEqual(G.segment_intersection((0, 0), (2, 2), (0, 2), (2, 0)), (C.POINT, (1, 1)))
        self.assertEqual(G.segment_intersection((0, 0), (1, 1), (1, 1), (2, 0)), (C.POINT, (1, 1)))
        self.assertEqual(G.segment_intersection((0, 0), (1, 0), (0, 1), (1, 1))[0], C.NONE)
        self.assertEqual(G.segment_intersection((0, 0), (2, 0), (1, 0), (3, 0)),
                         (C.OVERLAP, ((1, 0), (2, 0))))
        self.assertEqual(G.segment_intersection((0, 0), (1, 0), (1, 0), (2, 0)), (C.POINT, (1, 0)))
        self.assertEqual(G.segment_intersection((0, 0), (1, 0), (2, 0), (3, 0))[0], C.NONE)
        self.assertEqual(G.segment_intersection((0, 0), (0, 2), (0, 1), (0, 5)),
                         (C.OVERLAP, ((0, 1), (0, 2))))
        self.assertEqual(G.segment_intersection((0, 0), (3, 1), (0, 1), (3, 0)),
                         (C.POINT, (F(3, 2), F(1, 2))))
        self.assertEqual(G.segment_intersection((1, 1), (1, 1), (0, 0), (2, 2)), (C.POINT, (1, 1)))
        self.assertEqual(G.segment_intersection((1, 2), (1, 2), (0, 0), (2, 2))[0], C.NONE)

    def test_hull_and_polygon(self):
        pts = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 1), (1, 0), (2, 1)]
        self.assertEqual(G.convex_hull(pts), [(0, 0), (2, 0), (2, 2), (0, 2)])
        self.assertEqual(len(G.convex_hull(pts, keep_collinear=True)), 6)
        self.assertEqual(G.convex_hull([(0, 0), (1, 1), (2, 2)]), [(0, 0), (2, 2)])
        self.assertEqual(G.convex_hull([(0, 0), (1, 1), (2, 2)], keep_collinear=True),
                         [(0, 0), (1, 1), (2, 2)])
        square = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertEqual(G.polygon_area(square), 16)
        self.assertEqual(G.polygon_area(list(reversed(square))), -16)
        L = G.Location
        self.assertIs(G.point_in_polygon((2, 2), square), L.INSIDE)
        self.assertIs(G.point_in_polygon((4, 2), square), L.BOUNDARY)
        self.assertIs(G.point_in_polygon((4, 4), square), L.BOUNDARY)
        self.assertIs(G.point_in_polygon((5, 2), square), L.OUTSIDE)
        self.assertIs(G.point_in_polygon((F(4) - F(1, 10 ** 20), 2), square), L.INSIDE)
        self.assertEqual(G.lattice_points(square), (9, 16))
        tri = [(0, 0), (5, 0), (0, 3)]
        inside = sum(1 for x in range(6) for y in range(4)
                     if G.point_in_polygon((x, y), tri) is L.INSIDE)
        edge = sum(1 for x in range(6) for y in range(4)
                   if G.point_in_polygon((x, y), tri) is L.BOUNDARY)
        self.assertEqual(G.lattice_points(tri), (inside, edge))

    def test_random_hull_contains_points(self):
        rng = random.Random(1)
        for _ in range(30):
            pts = [(rng.randint(-6, 6), rng.randint(-6, 6)) for _ in range(12)]
            hull = G.convex_hull(pts)
            if len(hull) < 3:
                continue
            self.assertGreater(G.polygon_area(hull), 0)
            for p in pts:
                self.assertIsNot(G.point_in_polygon(p, hull), G.Location.OUTSIDE)
            for i in range(len(hull)):
                self.assertEqual(G.orient2d(hull[i - 1], hull[i], hull[(i + 1) % len(hull)]), 1)

    def test_metrics(self):
        self.assertEqual(G.squared_distance((0, 0), (3, 4)), 25)
        self.assertEqual(G.l1_distance((0, 0), (3, -4)), 7)
        self.assertEqual(G.linf_distance((0, 0), (3, -4)), 4)


class ComplexTest(unittest.TestCase):
    def test_sphere_torus_projective_plane(self):
        sphere = SimplicialComplex([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
        self.assertTrue(sphere.check())
        self.assertEqual(sphere.betti(), [1, 0, 1])
        self.assertEqual(sphere.euler_characteristic(), 2)
        torus_faces = [(0, 1, 3), (1, 3, 4), (1, 2, 4), (2, 4, 5), (0, 2, 5), (0, 3, 5),
                       (3, 4, 6), (4, 6, 7), (4, 5, 7), (5, 7, 8), (3, 5, 8), (3, 6, 8),
                       (0, 6, 7), (0, 1, 7), (1, 7, 8), (1, 2, 8), (2, 6, 8), (0, 2, 6)]
        torus = SimplicialComplex(torus_faces)
        self.assertTrue(torus.check())
        self.assertEqual(torus.betti(), [1, 2, 1])
        self.assertEqual(torus.euler_characteristic(), 0)
        rp2 = SimplicialComplex([(0, 1, 4), (0, 1, 5), (0, 2, 3), (0, 2, 5), (0, 3, 4),
                                 (1, 2, 3), (1, 2, 4), (1, 3, 5), (2, 4, 5), (3, 4, 5)])
        self.assertEqual(rp2.homology(), [(1, []), (0, [2]), (0, [])])   # torsion Z/2
        self.assertEqual(rp2.euler_characteristic(), 1)

    def test_graph_complex(self):
        two_loops = SimplicialComplex([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4), (5, 6)])
        self.assertEqual(two_loops.betti(), [2, 2])
        self.assertEqual(two_loops.components(), 2)
        with self.assertRaises(DomainError):
            SimplicialComplex([])


class SystemTest(unittest.TestCase):
    def test_orbits(self):
        step = lambda x: (x * x + 1) % 255   # noqa: E731
        o = system.orbit(step, 3)
        mu, lam = system.cycle_brent(step, 3)
        self.assertEqual((len(o.transient), o.period), (mu, lam))
        x = 3
        for t in range(200):
            self.assertEqual(o.at(t), x)
            x = step(x)
        self.assertIsInstance(system.orbit(lambda x: x + 1, 0, Budget(steps=50)), ResourceLimit)
        self.assertIsInstance(system.cycle_brent(lambda x: x + 1, 0, Budget(steps=50)), ResourceLimit)

    def test_finite_system(self):
        s = system.FiniteSystem(range(12), lambda x: (x * x) % 12)
        self.assertEqual(s.fixed_points(), [0, 1, 4, 9])
        self.assertEqual(sorted(s.cycles()), [(0,), (1,), (4,), (9,)])
        basins = s.basins()
        self.assertEqual(sum(len(v) for v in basins.values()), 12)
        self.assertEqual(sorted(basins[(4,)]), [2, 4, 8, 10])
        self.assertFalse(s.is_bijection())
        self.assertEqual(s.garden_of_eden(), [2, 3, 5, 6, 7, 8, 10, 11])
        rot = system.FiniteSystem(range(6), lambda x: (x + 2) % 6)
        self.assertEqual(rot.cycles(), [(0, 2, 4), (1, 3, 5)])
        self.assertTrue(rot.is_bijection())
        self.assertTrue(rot.conserves(lambda x: x % 2))
        self.assertFalse(rot.conserves(lambda x: x % 3))
        dec = system.FiniteSystem(range(5), lambda x: max(x - 1, 0))
        self.assertTrue(dec.is_monotone(lambda x: x))
        self.assertEqual(dec.reachable(3), {0, 1, 2, 3})
        with self.assertRaises(DomainError):
            system.FiniteSystem(range(3), lambda x: x + 1)

    def test_cellular_automaton(self):
        width = 6
        step = system.elementary_automaton(184, width)   # traffic rule: conserves cars
        states = [tuple((n >> i) & 1 for i in range(width)) for n in range(1 << width)]
        ca = system.FiniteSystem(states, step)
        self.assertTrue(ca.conserves(sum))
        self.assertFalse(system.FiniteSystem(states, system.elementary_automaton(110, width)).conserves(sum))
        self.assertEqual(system.elementary_automaton(204, width)(states[37]), states[37])  # identity rule


class DecisionTest(unittest.TestCase):
    def test_backward_induction(self):
        # states: wealth 0..4; bet 1 (win prob 2/5) or stop; reward on reaching 4
        p = decision.DecisionProcess(range(5), ["bet", "stop"])
        for w in range(1, 4):
            p.add(w, "bet", [(w + 1, 2, 0), (w - 1, 3, 0)])
            p.add(w, "stop", [(w, 1, 0)])
        terminal = {4: 1}
        values, policy, ties = p.solve(6, terminal)
        self.assertEqual(values[-1][4], 1)
        self.assertEqual(policy[0][0], None)
        self.assertEqual(values[0][3], F(2, 5) + F(3, 5) * values[1][2])
        self.assertEqual(p.evaluate(policy, 6, terminal), values[0])
        for t in range(6):
            for s in range(1, 4):
                self.assertGreaterEqual(values[t][s], values[t + 1][s])
        # ties are reported, not broken silently
        q = decision.DecisionProcess(["s"], ["a", "b"])
        q.add("s", "a", [("s", 1, 1)])
        q.add("s", "b", [("s", 1, 1)])
        v, pol, tie = q.solve(3)
        self.assertEqual((v[0]["s"], pol[0]["s"], tie[0]["s"]), (3, "a", ["a", "b"]))
        self.assertEqual(q.solve(3, discount=F(1, 2))[0][0]["s"], F(7, 4))
        with self.assertRaises(DomainError):
            q.add("s", "c", [("s", 1, 1)])


if __name__ == "__main__":
    unittest.main()
