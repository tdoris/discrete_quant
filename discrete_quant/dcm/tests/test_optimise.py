import itertools
import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm import certify
from discrete_quant.dcm.certify import Invalid, LinearProgram, LinearSystem, SymmetricMatrix, Valid, verify
from discrete_quant.dcm.core import Budget, DomainError, ResourceLimit
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.optimise import lp, qp, search


def brute_lp(c, a, b):
    """Best vertex by enumerating bases (bounded feasible problems only)."""
    n, m = len(c), len(a)
    rows = [list(r) for r in a] + [[-F(int(i == j)) for j in range(n)] for i in range(n)]
    rhs = list(b) + [F(0)] * n
    best = None
    for idx in itertools.combinations(range(m + n), n):
        res = L.solve([rows[i] for i in idx], [rhs[i] for i in idx])
        if not isinstance(res, L.Unique):
            continue
        x = res.solution
        if all(L.dot(r, x) <= h for r, h in zip(rows, rhs)):
            v = L.dot(c, x)
            best = v if best is None or v > best else best
    return best


class CertifyLinearTest(unittest.TestCase):
    def test_every_solve_outcome_verifies_and_tampering_is_caught(self):
        rng = random.Random(1)
        kinds = set()
        for _ in range(150):
            rows, cols = rng.randint(1, 4), rng.randint(1, 4)
            a = [[F(rng.randint(-3, 3), rng.randint(1, 3)) for _ in range(cols)] for _ in range(rows)]
            if rng.random() < 0.5 and rows > 1:
                a[-1] = list(a[0])
            h = [F(rng.randint(-3, 3)) for _ in range(rows)]
            if rng.random() < 0.6:
                h = L.matvec(a, [F(rng.randint(-2, 2)) for _ in range(cols)])
            prob = LinearSystem(tuple(map(tuple, a)), tuple(h))
            res = L.solve(a, h)
            kinds.add(type(res).__name__)
            self.assertIsInstance(verify(prob, res), Valid, res)
            wrong = LinearSystem(prob.a, tuple(x + 1 for x in h))
            if isinstance(res, (L.Unique, L.AffineFamily)):
                self.assertIsInstance(verify(wrong, res), Invalid)
        self.assertEqual(len(kinds), 3)

    def test_false_claims_are_rejected(self):
        a, h = ((1, 2), (2, 4)), (3, 6)
        prob = LinearSystem(a, h)
        good = L.solve(a, h)
        self.assertIsInstance(good, L.AffineFamily)
        # a particular solution presented as the unique one
        self.assertFalse(verify(prob, L.Unique(good.particular, good.prime)))
        # an incomplete basis for a larger null space
        z = LinearSystem(((0, 0, 0),), (0,))
        self.assertFalse(verify(z, L.AffineFamily((0, 0, 0), ((1, 0, 0),), 0, good.prime)))
        self.assertFalse(verify(z, L.AffineFamily((0, 0, 0), ((1, 0, 0), (2, 0, 0), (0, 1, 0)), 0, good.prime)))
        self.assertTrue(verify(z, L.AffineFamily((0, 0, 0), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0, good.prime)))
        # composite "prime", wrong witness, wrong problem type, junk
        self.assertFalse(verify(LinearSystem(((1, 0), (0, 1)), (1, 1)), L.Unique((1, 1), 15)))
        self.assertFalse(verify(prob, L.Inconsistent((1, 1))))
        self.assertFalse(verify(SymmetricMatrix(((1,),)), good))
        self.assertFalse(verify(prob, "nonsense"))
        self.assertFalse(verify(prob, L.Unique(("x",), 7)))

    def test_psd_certificates(self):
        m = [[2, -1, 0], [-1, 2, -1], [0, -1, 1]]
        res = L.psd_check(m)
        prob = SymmetricMatrix(tuple(map(tuple, m)))
        self.assertTrue(verify(prob, res))
        self.assertGreater(certify.certificate_bits(res), 0)
        bad = [[1, 2], [2, 1]]
        neg = L.psd_check(bad)
        self.assertTrue(verify(SymmetricMatrix(tuple(map(tuple, bad))), neg))
        self.assertFalse(verify(SymmetricMatrix(tuple(map(tuple, bad))), res))
        self.assertFalse(verify(prob, neg))
        forged = L.PsdResult(True, True, 2, ((1, 0), (0, 1)), (1, 1), ())
        self.assertFalse(verify(SymmetricMatrix(tuple(map(tuple, bad))), forged))


class LpTest(unittest.TestCase):
    def test_textbook(self):
        res = lp.solve_lp([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
        self.assertEqual((res.x, res.value), ((2, 6), 36))
        self.assertEqual(res.dual, (0, F(3, 2), 1))

    def test_random_against_vertex_enumeration(self):
        rng = random.Random(2)
        seen = set()
        for _ in range(250):
            n, m = rng.randint(1, 3), rng.randint(1, 4)
            c = [F(rng.randint(-4, 4)) for _ in range(n)]
            a = [[F(rng.randint(-3, 4)) for _ in range(n)] for _ in range(m)]
            b = [F(rng.randint(-4, 9)) for _ in range(m)]
            prob = LinearProgram(tuple(c), tuple(map(tuple, a)), tuple(b))
            res = lp.solve_lp(c, a, b)
            seen.add(type(res).__name__)
            self.assertTrue(verify(prob, res), (c, a, b, res))
            if isinstance(res, lp.LpOptimal):
                self.assertEqual(res.value, brute_lp(c, a, b))
            elif isinstance(res, lp.LpInfeasible):
                self.assertIsNone(brute_lp(c, a, b))
        self.assertEqual(seen, {"LpOptimal", "LpInfeasible", "LpUnbounded"})

    def test_degenerate_and_cycling_example(self):
        # Beale's cycling example, in maximisation form
        c = [F(3, 4), -150, F(1, 50), -6]
        a = [[F(1, 4), -60, F(-1, 25), 9], [F(1, 2), -90, F(-1, 50), 3], [0, 0, 1, 0]]
        b = [0, 0, 1]
        res = lp.solve_lp(c, a, b)
        self.assertEqual(res.value, F(1, 20))
        self.assertTrue(verify(LinearProgram(tuple(c), tuple(map(tuple, a)), tuple(b)), res))

    def test_forged_lp_claims_fail(self):
        prob = LinearProgram((3, 5), ((1, 0), (0, 2), (3, 2)), (4, 12, 18))
        self.assertFalse(verify(prob, lp.LpOptimal((4, 3), 27, (0, 0, 0))))
        self.assertFalse(verify(prob, lp.LpOptimal((2, 6), 37, (0, F(3, 2), 1))))
        self.assertFalse(verify(prob, lp.LpInfeasible((1, 1, 1))))
        self.assertFalse(verify(prob, lp.LpUnbounded((0, 0), (1, 1))))

    def test_general_form(self):
        # minimise x + y subject to x + 2y >= 4, x - y == 1, y free
        res = lp.solve_general([1, 1], [([1, 2], ">=", 4), ([1, -1], "==", 1)], free=[1], sense="min")
        self.assertEqual((res.status, res.x, res.value), ("optimal", (2, 1), 3))
        c, a, b = res.standard
        self.assertTrue(verify(LinearProgram(c, a, b), res.result))
        self.assertEqual(lp.solve_general([1], [([1], "<=", -1)]).status, "infeasible")
        self.assertEqual(lp.solve_general([1], [([1], ">=", 0)], free=[0]).status, "unbounded")
        neg = lp.solve_general([1], [([1], "<=", -3)], free=[0])
        self.assertEqual(neg.x, (-3,))
        self.assertIsInstance(lp.solve_lp([1, 1], [[1, 1]], [5], Budget(steps=0)), ResourceLimit)


class SearchTest(unittest.TestCase):
    def test_integer_program(self):
        res = search.integer_program([5, 4], [[6, 4], [1, 2]], [24, 6])
        self.assertEqual((res.x, res.value), ((4, 0), 20))
        rng = random.Random(3)
        for _ in range(40):
            n = rng.randint(1, 3)
            c = [rng.randint(-3, 6) for _ in range(n)]
            a = [[rng.randint(0, 5) for _ in range(n)] for _ in range(2)] + \
                [[int(i == j) for j in range(n)] for i in range(n)]
            b = [rng.randint(0, 12), rng.randint(0, 12)] + [4] * n
            best = max(sum(ci * xi for ci, xi in zip(c, x))
                       for x in itertools.product(range(5), repeat=n)
                       if all(sum(r * xi for r, xi in zip(row, x)) <= h for row, h in zip(a, b)))
            res = search.integer_program(c, a, b)
            self.assertIsInstance(res, search.Proven)
            self.assertEqual(res.value, best)
            self.assertTrue(all(isinstance(v, int) for v in res.x))
        self.assertIsInstance(search.integer_program([1], [[2]], [-1]), search.Infeasible)
        self.assertIsInstance(search.integer_program([1], [[2], [-2]], [1, -1]), search.Infeasible)
        self.assertIsInstance(search.integer_program([1], [[-1]], [0]), search.RelaxationUnbounded)

    def test_budgeted_search_reports_bounds(self):
        c = [5, 4, 3, 7, 6]
        a = [[6, 4, 3, 8, 7], [1, 2, 1, 3, 2]] + [[int(i == j) for j in range(5)] for i in range(5)]
        b = [23, 7] + [1] * 5
        full = search.integer_program(c, a, b)
        self.assertIsInstance(search.integer_program(c, a, b, Budget(steps=0)), ResourceLimit)
        for steps in range(1, 12):
            part = search.integer_program(c, a, b, Budget(steps=steps))
            if isinstance(part, search.Bounded):
                self.assertGreaterEqual(part.upper, full.value)
                if part.lower is not None:
                    self.assertLessEqual(part.lower, full.value)
            else:
                self.assertEqual(part.value, full.value)

    def test_knapsack(self):
        rng = random.Random(4)
        for _ in range(60):
            n = rng.randint(0, 7)
            v = [rng.randint(0, 9) for _ in range(n)]
            w = [rng.randint(0, 6) for _ in range(n)]
            cap = rng.randint(0, 12)
            best = max(sum(v[i] for i in s) for k in range(n + 1)
                       for s in itertools.combinations(range(n), k) if sum(w[i] for i in s) <= cap)
            res = search.knapsack(v, w, cap)
            self.assertEqual(res.value, best)
            self.assertEqual(sum(v[i] for i in res.x), best)
            self.assertLessEqual(sum(w[i] for i in res.x), cap)

    def test_generic_branch_and_bound(self):
        v, w, cap = [10, 7, 4, 3], [5, 4, 3, 2], 9

        def branch(node):
            return [] if len(node) == len(v) else [node + (0,), node + (1,)]

        def weight(node):
            return sum(wi for wi, t in zip(w, node) if t)

        def bound(node):
            if weight(node) > cap:
                return -1
            return sum(vi for vi, t in zip(v, node) if t) + sum(v[len(node):])

        def value(node):
            return sum(vi for vi, t in zip(v, node) if t) if len(node) == len(v) and weight(node) <= cap else None

        res = search.branch_and_bound((), branch, bound, value)
        self.assertEqual(res.value, 17)
        part = search.branch_and_bound((), branch, bound, value, Budget(steps=3))
        self.assertIsInstance(part, search.Bounded)
        self.assertGreaterEqual(part.upper, 17)

    def test_constraint_problem(self):
        p = search.ConstraintProblem()
        n = 6
        for i in range(n):
            p.variable(i, range(n))
        for i in range(n):
            for j in range(i + 1, n):
                p.constrain(i, j, lambda a, b, d=j - i: a != b and abs(a - b) != d)
        self.assertEqual(p.count(), 4)   # six queens
        sol = p.solve()
        self.assertEqual(len(set(sol.values())), n)
        self.assertIsInstance(p.solve(Budget(steps=1)), ResourceLimit)
        q = search.ConstraintProblem()
        for name in "abc":
            q.variable(name, [0, 1])
        q.all_different("abc")
        self.assertIsNone(q.solve())
        with self.assertRaises(DomainError):
            q.constrain("a", "a", lambda x, y: True)


class QpTest(unittest.TestCase):
    def test_equality_constrained(self):
        res = qp.solve_qp([[2, 0], [0, 2]], [0, 0], [[1, 1]], [1])
        self.assertEqual((res.x, res.unique, res.value), ((F(1, 2), F(1, 2)), True, F(1, 2)))
        rng = random.Random(5)
        for _ in range(30):
            n = rng.randint(1, 4)
            b = [[F(rng.randint(-3, 3)) for _ in range(n)] for _ in range(n + 1)]
            q = L.matmul(L.transpose(b), b)
            for i in range(n):
                q[i][i] += 1
            c = [F(rng.randint(-3, 3)) for _ in range(n)]
            res = qp.solve_qp(q, c)
            self.assertTrue(all(x == 0 for x in qp.kkt_residual(q, c, res.x)))
            for _ in range(5):
                y = [x + F(rng.randint(-2, 2), 3) for x in res.x]
                self.assertGreaterEqual(qp.objective(q, c, y), res.value)

    def test_degenerate_cases(self):
        self.assertIsInstance(qp.solve_qp([[1]], [0], [[1], [1]], [1, 2]), qp.QpInfeasible)
        res = qp.solve_qp([[1, 0], [0, -1]], [0, 0])
        self.assertIsInstance(res, qp.QpUnbounded)
        self.assertLess(L.quadratic_form([[1, 0], [0, -1]], res.direction), 0)
        flat = qp.solve_qp([[1, 0], [0, 0]], [0, 1])
        self.assertIsInstance(flat, qp.QpUnbounded)
        self.assertGreater(L.dot(flat.direction, [F(0), F(1)]), 0)
        nonunique = qp.solve_qp([[1, 0], [0, 0]], [1, 0])
        self.assertEqual((nonunique.unique, nonunique.value), (False, F(-1, 2)))
        with self.assertRaises(DomainError):
            qp.solve_qp([[1, 2], [0, 1]], [0, 0])


if __name__ == "__main__":
    unittest.main()
