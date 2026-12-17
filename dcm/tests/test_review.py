"""Regression tests for defects found in independent review. One test per
finding; each fails on the code as it stood before the fix."""

import os
import subprocess
import sys
import unittest
from fractions import Fraction as F

from dcm.certify import Invalid, LinearProgram, LinearSystem, SymmetricMatrix, Valid, verify
from dcm.core import Budget, DomainError, Ordering, ResourceLimit, StrictTypeError
from dcm.information.coding import expected_length, huffman, is_prefix_free
from dcm.learn.lasso import lasso
from dcm.learn.linear import certify_ridge
from dcm.learn.quantised import coordinate_search
from dcm.operators.linalg import AffineFamily, PsdResult, Unique, matmul, solve
from dcm.operators.modsolve import solve_dixon, solve_multimodular
from dcm.operators.transform import convolve
from dcm.optimise.lp import LpOptimal, solve_lp
from dcm.optimise.qp import QpSolution, solve_qp
from dcm.optimise.search import Bounded, ConstraintProblem, Proven, branch_and_bound
from dcm.probability.inference import BayesNet, most_probable
from dcm.probability.markov import Kernel
from dcm.probability.space import Space
from dcm.scalar import compare, computable
from dcm.scalar import symbolic as S
from dcm.scalar.algebraic import Algebraic
from dcm.scalar.modular import next_prime
from dcm.scalar.semiring import RATIONAL
from dcm.stats.exact_tests import clopper_pearson_contains
from dcm.stats.sufficient import Gram
from dcm.structure.tensor import Tensor
from dcm.structure.weighted import Distribution


class Certificates(unittest.TestCase):
    def test_unbounded_lp_is_not_certified_optimal(self):
        self.assertIsInstance(verify(LinearProgram((1,), (), ()), LpOptimal((0,), 0, ())), Invalid)

    def test_contradictory_definiteness_flags(self):
        claim = PsdResult(False, True, 0, (), (), (1,))
        self.assertIsInstance(verify(SymmetricMatrix(((-1,),)), claim), Invalid)

    def test_affine_family_prime_witnesses_both_ranks(self):
        p = next_prime(1 << 31)
        a = [[p, 1, 1]]
        res = solve(a, [0])
        self.assertIsInstance(res, AffineFamily)
        self.assertIsInstance(verify(LinearSystem(((p, 1, 1),), (0,)), res), Valid)

    def test_ridge_flags_given_as_iterator(self):
        with self.assertRaises(DomainError):
            certify_ridge([[F(1, 2)]], [0], 1, [1], penalise=iter([False]))
        with self.assertRaises(StrictTypeError):
            certify_ridge([[F(1, 2)]], [0], 1, [1], penalise=[1])


class Solvers(unittest.TestCase):
    def test_qp_constant_along_null_direction(self):
        res = solve_qp([[0, 1], [1, 0]], [1, 0], [[0, 1]], [1])
        self.assertIsInstance(res, QpSolution)
        self.assertEqual((res.value, res.unique), (0, False))

    def test_search_bound_survives_budget_exhaustion_in_callback(self):
        def run(steps):
            budget = Budget(steps=steps)

            def value(n):
                if n == "b":
                    budget.spend()
                return {"root": None, "a": 0, "b": 10}[n]

            return branch_and_bound("root", lambda n: ["a", "b"] if n == "root" else [],
                                    lambda n: {"root": 100, "a": 100, "b": 10}[n], value, budget)

        self.assertEqual(run(100), Proven("b", 10))
        res = run(3)
        self.assertIsInstance(res, Bounded)
        self.assertGreaterEqual(res.upper, 10)

    def test_many_bad_primes_are_not_singularity(self):
        p, n = 1 << 31, 1
        for _ in range(70):
            p = next_prime(p)
            n *= p
        for f in (solve_multimodular, solve_dixon, solve):
            res = f([[n]], [n])
            self.assertIsInstance(res, Unique)
            self.assertEqual(res.solution, (1,))
        for f in (solve_multimodular, solve_dixon):
            with self.assertRaises(DomainError):
                f([[1, 2], [2, 4]], [1, 1])

    def test_close_roots_do_not_exhaust_the_stack(self):
        e = F(1, 2 ** 1100)
        roots = Algebraic.roots([1 + e, -2 - e, 1])
        self.assertEqual(len(roots), 2)
        self.assertIs(roots[0].compare(1), Ordering.EQUAL)
        self.assertIs(roots[1].compare(1 + e), Ordering.EQUAL)

    def test_budgets_are_honoured(self):
        self.assertIs(compare(computable.pi, 3, Budget(steps=0)).ordering, Ordering.UNDETERMINED)
        self.assertIsInstance(solve_lp([1, 1], [[1, 0], [0, 1]], [1, 1], Budget(bits=1)), ResourceLimit)
        self.assertIsInstance(lasso([[1]], [2], 1, budget=Budget(steps=0)), ResourceLimit)

    def test_lasso_unpenalised_coefficients(self):
        res = lasso([[1]], [2], 1, free=(0,))
        self.assertEqual((res.beta, res.objective), ((2,), -2))
        res = lasso([[1, 1], [1, 1]], [1, 1], 1, free=(0, 1))     # collinear, unpenalised
        self.assertEqual((sum(res.beta), res.objective), (1, F(-1, 2)))

    def test_lattice_start_must_be_feasible(self):
        with self.assertRaises(DomainError):
            coordinate_search([[1]], [2], 4, 1, 1, start=[2])

    def test_zero_convolution(self):
        self.assertEqual(convolve([0], [1]), [0])
        self.assertEqual(convolve([0, 0], [1, 2, 3]), [0, 0, 0, 0])

    def test_empty_domain(self):
        p = ConstraintProblem()
        p.variable("x", [])
        self.assertIsNone(p.solve())
        self.assertEqual(p.count(), 0)


class Strictness(unittest.TestCase):
    def test_rational_semiring_division_is_exact(self):
        q = RATIONAL.div(1, 3)
        self.assertEqual((q, type(q)), (F(1, 3), F))

    def test_matrix_entries_must_belong_to_the_semiring(self):
        for bad in (0.1, True):
            with self.assertRaises(StrictTypeError):
                matmul([[bad]], [[3]])
        with self.assertRaises(StrictTypeError):
            Gram(1).add([1], weight=1.0)

    def test_symbolic_rewrites_keep_domain_restrictions(self):
        x = S.Sym("x")
        for e, bad in ((S.sqrt(x) - S.sqrt(x), -1), (0 * S.log(x), -1), (x / x - 1, 0)):
            self.assertEqual(S.evaluate(e, {x: 4}), 0)
            with self.assertRaises(DomainError):
                S.evaluate(e, {x: bad})
        self.assertEqual(S.sqrt(2) - S.sqrt(2), S.Const(0))     # defined, so it cancels
        self.assertEqual((x + 1) - (x + 1), S.Const(0))


class Probability(unittest.TestCase):
    def test_quantile_of_a_mapped_variable(self):
        self.assertEqual(Space.uniform(range(4)).quantile(F(1, 2), lambda x: x // 2), 0)

    def test_clopper_pearson_interval_is_closed(self):
        self.assertTrue(clopper_pearson_contains(0, 1, F(3, 4), F(1, 2)))
        self.assertFalse(clopper_pearson_contains(0, 1, F(4, 5), F(1, 2)))

    def test_start_outside_the_state_space(self):
        k = Kernel([[1, 0], [0, 1]], states=["a", "b"])
        with self.assertRaises(DomainError):
            k.evolve(Distribution({"a": 1, "outside": 1}), 0)

    def test_unknown_names_are_rejected(self):
        net = BayesNet().add("x", 2, table={(): [1, 1]})
        for call in (lambda: net.probability({"typo": 0}), lambda: net.do({"typo": 0}),
                     lambda: net.probability({"x": 2}), lambda: net.marginal(["typo"])):
            with self.assertRaises(DomainError):
                call()

    def test_decoding_with_any_variable_name(self):
        factors = [Tensor(("x",), (2,), [2, 1]), Tensor(("_const",), (2,), [1, 3])]
        self.assertEqual(most_probable(factors, {"x": 2, "_const": 2}), ({"x": 0, "_const": 1}, 6))

    def test_huffman_with_zero_weights_and_mixed_labels(self):
        d = Distribution({"zero": 0, "a": 1, "b": 1, 0: 2})
        code = huffman(d)
        self.assertTrue(is_prefix_free(code))
        self.assertEqual(expected_length(code, d), F(3, 2))

    def test_partition_order_is_independent_of_hash_seed(self):
        prog = ("from dcm.structure.partition import Partition as P;"
                "print(P([['a'],['b']]).meet(P([['a','b']])).push_forward({'a':1,'b':2}),"
                "P([['a'],['b'],['c']]).join(P([['a','b'],['c']])).push_forward({'a':1,'b':2,'c':4}))")
        outs = set()
        for seed in ("1", "2", "3", "4"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            outs.add(subprocess.run([sys.executable, "-c", prog], env=env, capture_output=True,
                                    text=True, check=True).stdout)
        self.assertEqual(outs, {"[1, 2] [3, 4]\n"})


if __name__ == "__main__":
    unittest.main()
