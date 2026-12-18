"""Regression tests for defects found in independent review. One test per
finding; each fails on the code as it stood before the fix."""

import os
import random
import subprocess
import sys
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.certify import Invalid, LinearProgram, LinearSystem, SymmetricMatrix, Valid, verify
from discrete_quant.dcm.core import Budget, DimensionError, DomainError, Ordering, ResourceLimit, StrictTypeError
from discrete_quant.dcm.information.coding import expected_length, huffman, is_prefix_free
from discrete_quant.dcm.learn.lasso import lasso
from discrete_quant.dcm.learn.linear import certify_ridge, ols as linear_ols, ridge
from discrete_quant.dcm.learn.quantised import coordinate_search
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.operators.linalg import AffineFamily, PsdResult, Unique, matmul, solve
from discrete_quant.dcm.operators.modsolve import solve_dixon, solve_multimodular
from discrete_quant.dcm.operators.transform import convolve
from discrete_quant.dcm.optimise.lp import LpOptimal, solve_lp
from discrete_quant.dcm.optimise.qp import QpSolution, solve_qp
from discrete_quant.dcm.optimise.search import Bounded, ConstraintProblem, Proven, branch_and_bound
from discrete_quant.dcm.probability.inference import BayesNet, most_probable
from discrete_quant.dcm.probability.markov import Kernel
from discrete_quant.dcm.probability.space import Space
from discrete_quant.dcm.scalar import compare, computable
from discrete_quant.dcm.scalar import symbolic as S
from discrete_quant.dcm.scalar.algebraic import Algebraic
from discrete_quant.dcm.scalar.modular import next_prime
from discrete_quant.dcm.scalar.semiring import RATIONAL
from discrete_quant.dcm.stats.exact_tests import clopper_pearson_contains
from discrete_quant.dcm.stats.sufficient import Gram
from discrete_quant.dcm.structure.tensor import Tensor
from discrete_quant.dcm.structure.weighted import Distribution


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
            value = S.evaluate(e, {x: 4})     # exact zero, or a lazy real that encloses zero
            self.assertTrue(value == 0 if isinstance(value, F) else value.enclose(40).contains(0))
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
        prog = ("from discrete_quant.dcm.structure.partition import Partition as P;"
                "print(P([['a'],['b']]).meet(P([['a','b']])).push_forward({'a':1,'b':2}),"
                "P([['a'],['b'],['c']]).join(P([['a','b'],['c']])).push_forward({'a':1,'b':2,'c':4}))")
        outs = set()
        for seed in ("1", "2", "3", "4"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            outs.add(subprocess.run([sys.executable, "-c", prog], env=env, capture_output=True,
                                    text=True, check=True).stdout)
        self.assertEqual(outs, {"[1, 2] [3, 4]\n"})



# ---- second review ---------------------------------------------------------

import operator

from discrete_quant.dcm.core import DimensionError
from discrete_quant.dcm.dynamics.system import cycle_brent
from discrete_quant.dcm.information.entropy import entropy
from discrete_quant.dcm.learn.cluster import nearest
from discrete_quant.dcm.learn.logistic import NaiveBayes, compare_log_loss, gradient_enclosure, log_loss
from discrete_quant.dcm.learn.quantised import exhaustive, select_resolution
from discrete_quant.dcm.learn.tree import fit_tree
from discrete_quant.dcm.operators import aggregate as AG
from discrete_quant.dcm.operators import calculus, combinatorics
from discrete_quant.dcm.operators.linalg import matvec, rank_mod, rank_witness
from discrete_quant.dcm.operators.spectral import eigenvectors
from discrete_quant.dcm.optimise.search import integer_program
from discrete_quant.dcm.probability.bayes import Belief, Urn
from discrete_quant.dcm.scalar.interval import Interval
from discrete_quant.dcm.scalar.modular import Mod, checked, inv_mod
from discrete_quant.dcm.scalar.semiring import Semiring
from discrete_quant.dcm.stats.rank import kendall
from discrete_quant.dcm.structure.partition import Hierarchy
from discrete_quant.dcm.structure.polynomial import Polynomial, Series
from discrete_quant.dcm.structure.weighted import Evidence


class SecondReview(unittest.TestCase):
    def test_zero_times_an_undefined_real(self):
        x = S.Sym("x")
        with self.assertRaises(DomainError):
            S.evaluate(0 * S.log(-S.exp(x)), {x: 0})
        with self.assertRaises(DomainError):
            S.evaluate(0 * S.sqrt(-S.exp(x)), {x: -10})
        self.assertTrue(S.evaluate(0 * S.log(S.exp(x)), {x: 0}).enclose(40).contains(0))

    def test_inputs_given_as_iterators(self):
        self.assertIs(compare_log_loss([0], [0], iter([[1]]), iter([1]), Budget(precision=32)).ordering,
                      Ordering.UNDETERMINED)
        (iv,) = gradient_enclosure([0], [iter([1])], [1], bits=8)
        self.assertTrue(iv.contains(F(-1, 2)))
        p = rank_witness(iter([([[6]], 1)]), start=1)
        self.assertEqual(rank_mod([[6]], p), 1)
        g = [[9, 8, 2, -4], [8, 8, 0, -2], [2, 0, 12, 2], [-4, -2, 2, 9]]
        h = [-1, -2, -8, -9]
        self.assertEqual(lasso(iter(g), iter(h), 1, free=(3,)), lasso(g, h, 1, free=(3,)))
        self.assertEqual(most_probable(iter([Tensor(("x",), (2,), [1, 2])]), {"x": 2}), ({"x": 1}, 2))

    def test_custom_field_division(self):
        s = Semiring("Q", F(0), F(1), operator.add, operator.mul, lambda x: isinstance(x, F),
                     has_division=True)
        self.assertEqual(s.div(F(1), F(2)), F(1, 2))
        from discrete_quant.dcm.core import is_rational
        q = Semiring("Q", 0, 1, operator.add, operator.mul, is_rational, has_division=True).div(1, 3)
        self.assertEqual((q, type(q)), (F(1, 3), F))

    def test_bit_and_step_budgets(self):
        for call in (lambda: solve_lp([3], [[F(1, 3)]], [0], Budget(bits=2)),
                     lambda: solve_lp([-3], [[-1]], [-3], Budget(bits=2)),
                     lambda: lasso([[1]], [8], 0, budget=Budget(bits=1)),
                     lambda: solve([[1]], [8], Budget(bits=1)),
                     lambda: integer_program([3], [[1]], [3], Budget(bits=1)),
                     lambda: cycle_brent(lambda x: x, 0, Budget(steps=0))):
            self.assertIsInstance(call(), ResourceLimit)
        for f in (solve_dixon, solve_multimodular):
            b = Budget(steps=1)
            b.spend()
            self.assertIsInstance(f([[1]], [1], budget=b), ResourceLimit)
        with self.assertRaises(DomainError):
            Budget(steps=5).spend(-1)

    def test_equality_agrees_with_hashing(self):
        self.assertNotEqual(Mod(1, 3), 1)
        self.assertNotEqual(Mod(1, 3), 4)
        self.assertEqual(Mod(1, 3) + 3, Mod(1, 3))        # coercion in arithmetic remains
        self.assertIn(1, {Polynomial([1])})
        self.assertIn(0, {Polynomial([])})

    def test_dimension_checks(self):
        for call in (lambda: matvec([[1, 2], [3]], [1, 1]),
                     lambda: Tensor.from_nested(("x", "y"), [[1, 2], [3], [4, 5, 6]]),
                     lambda: calculus.newton_interpolate([0, 1], [2]),
                     lambda: nearest([[0, 100], [1, 0]], [0], 1),
                     lambda: log_loss([0], [[1], [1]], [1]),
                     lambda: gradient_enclosure([1], [[1, 1]], [1], bits=4),
                     lambda: NaiveBayes([2]).fit([[0], [1]], ["a", "b"]).posterior([])):
            with self.assertRaises(DimensionError):
                call()

    def test_domain_checks(self):
        h = Hierarchy.dyadic(2)
        nb = NaiveBayes([2]).fit([[0], [1]], ["a", "b"])
        for call in (lambda: h.refine_proportional([1], 0, [-1, 2]),
                     lambda: nb.posterior([-1]), lambda: nb.posterior([2]),
                     lambda: gradient_enclosure([0], [[1]], [2], bits=4),
                     lambda: Interval(1).sqrt(-1), lambda: checked(0, bits=0), lambda: inv_mod(1, 0),
                     lambda: exhaustive([[1]], [1], 1, 1, -1),
                     lambda: select_resolution([[1]], [1], 1, 1, []),
                     lambda: calculus.delta(lambda k: k, -1),
                     lambda: entropy(Distribution(1, 1), base=1)):
            with self.assertRaises(DomainError):
                call()
        with self.assertRaises(StrictTypeError):
            h.refine_even([F(1, 2)], 0)
        self.assertEqual(Evidence({"a": 1}) - Evidence({"b": 0}), Evidence({"a": 1}))
        self.assertEqual(combinatorics.series_inverse([1], 0), [])
        from discrete_quant.dcm.scalar.algebraic import sqrt as asqrt
        self.assertTrue(entropy(Distribution(1, 1), base=asqrt(2)).enclose(12).contains(2))
        self.assertEqual(Tensor.from_nested(("x",), range(3)).to_nested(), [0, 1, 2])

    def test_inexact_inputs_are_refused(self):
        for call in (lambda: Tensor(("x",), (1,), [0.1]).total(),
                     lambda: Tensor(("x",), (1,), [True]).total(),
                     lambda: eigenvectors([[1]], 1.0),
                     lambda: calculus.difference([0.1, 0.2]),
                     lambda: combinatorics.stirling2(3.0, 2.0),
                     lambda: kendall([float("nan"), 1], [0, 1]),
                     lambda: AG.minimum([0.1, 1]),
                     lambda: Belief({"a": 1}).update({"a": 1}, count=0.5),
                     lambda: Series([1]) * True):
            with self.assertRaises(StrictTypeError):
                call()
        with self.assertRaises(DomainError):
            Urn(1, 1).observe(1.0)

    def test_tree_ties_go_to_the_lowest_feature(self):
        self.assertEqual(fit_tree([[0, 0], [1, 1]], ["a", "b"], features=[1, 0]).feature, 0)

    def test_certificate_with_prime_two(self):
        r = solve_dixon([[1]], [1], p=2)
        self.assertIsInstance(verify(LinearSystem(((1,),), (1,)), r), Valid)


class RidgeCertificatePreconditions(unittest.TestCase):
    """Issue 1: the residual bound needs G + lam P - mu I symmetric PSD."""

    def test_indefinite_matrix_gets_no_bound(self):
        # (1/2) beta = 0 has solution 0; the candidate 1 is at squared distance 1
        with self.assertRaises(DomainError):
            certify_ridge([[F(-1, 2)]], [0], 1, [1])
        with self.assertRaises(DomainError):
            certify_ridge([[1, 2], [2, 1]], [0, 0], 1, [1, 1])

    def test_nonsymmetric_matrix_gets_no_bound(self):
        with self.assertRaises(DomainError):
            certify_ridge([[2, 1], [0, 2]], [0, 0], 1, [1, 1])
        with self.assertRaises(DomainError):
            certify_ridge([[2, 1], [0, 2]], [0, 0], 1, [1, 1], mu=F(1, 2))

    def test_supplied_bound_is_checked_not_trusted(self):
        g = [[2, 0], [0, 3]]
        for mu in (0, -1, 4, F(31, 10)):
            with self.assertRaises(DomainError):
                certify_ridge(g, [1, 1], 1, [1, 1], mu=mu)          # eigenvalues are 3 and 4
        self.assertEqual(certify_ridge(g, [1, 1], 1, [1, 1], mu=3).eigenvalue_bound, 3)
        with self.assertRaises(DomainError):
            certify_ridge([[-1, 0], [0, 2]], [0, 0], 1, [1, 1], mu=F(1, 2))

    def test_partial_penalty_cannot_use_lam(self):
        g = [[F(1, 100), 0], [0, 5]]                # lam = 1 is not a bound: A = diag(1/100, 6)
        pen = [False, True]
        with self.assertRaises(DomainError):
            certify_ridge(g, [0, 0], 1, [1, 0], pen)
        with self.assertRaises(DomainError):
            certify_ridge(g, [0, 0], 1, [1, 0], pen, mu=1)
        cert = certify_ridge(g, [0, 0], 1, [1, 0], pen, mu=F(1, 100))
        self.assertLessEqual(1, cert.error_bound_squared)            # true squared error is 1
        with self.assertRaises(DomainError):                         # singular in the free direction
            certify_ridge([[0, 0], [0, 5]], [0, 0], 1, [1, 0], pen, mu=F(1, 100))

    def test_bound_holds_on_random_gram_matrices(self):
        rng = random.Random(11)
        for _ in range(30):
            n = rng.randint(1, 4)
            x = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(rng.randint(1, 6))]
            g = L.matmul(L.transpose(x), x)                           # PSD, often singular
            h = [rng.randint(-9, 9) for _ in range(n)]
            lam = F(rng.randint(1, 20), rng.randint(1, 7))
            exact = ridge(g, h, lam).solution
            cand = [v + F(rng.randint(-3, 3), 7) for v in exact]
            cert = certify_ridge(g, h, lam, cand)
            self.assertEqual(cert.eigenvalue_bound, lam)
            self.assertLessEqual(sum((a - b) ** 2 for a, b in zip(cand, exact)),
                                 cert.error_bound_squared)
            self.assertEqual(cert.exact, cand == list(exact))


class GramInvariants(unittest.TestCase):
    """Issue 2: a difference is returned only if it could describe data."""

    def test_impossible_difference_is_refused(self):
        with self.assertRaises(DomainError):
            Gram.of([[1], [1]]) - Gram.of([[0]])          # would have variance -2
        with self.assertRaises(DomainError):
            Gram.of([[0], [2]]) - Gram.of([[1]])          # one observation with a variance
        with self.assertRaises(DomainError):
            Gram.of([[1, 1]]) - Gram.of([[1, 2]])         # no observations, non-zero sums
        with self.assertRaises(DomainError):
            Gram.of([[1]]) - Gram.of([[1], [1]])          # negative count
        with self.assertRaises(DimensionError):
            Gram.of([[1]]) - Gram.of([[1, 2]])

    def test_valid_removals_and_rolling_windows(self):
        rng = random.Random(5)
        rows = [[rng.randint(-9, 9) for _ in range(3)] for _ in range(40)]
        whole = Gram.of(rows)
        for cut in (1, 7, 20, 39):
            self.assertEqual(whole - Gram.of(rows[:cut]), Gram.of(rows[cut:]))
        empty = whole - whole
        self.assertEqual((empty.n, empty.sums, empty.matrix()[1][1:]), (0, (0, 0, 0), [0, 0, 0]))
        window = Gram.of(rows[:5])
        for t in range(5, 40):
            window.add(rows[t]).add(rows[t - 5], weight=-1)
            self.assertEqual(window, Gram.of(rows[t - 4:t + 1]))
            window.check()

    def test_refused_row_removal_changes_nothing(self):
        for held, row in (([[1, 2]], [3, 4]), ([[1, 2]], [1, 3]), ([[0, 0], [1, 1]], [2, 0])):
            g, before = Gram.of(held), Gram.of(held)
            with self.assertRaises(DomainError):
                g.add(row, weight=-len(held))
            self.assertEqual(g, before)
        with self.assertRaises(DomainError):
            Gram(1).add([0], weight=-1)

    def test_check_states_necessary_conditions_only(self):
        self.assertIs(Gram(2).check().n, 0)
        g = Gram.of([[1, 2], [3, 4]])
        with self.assertRaises(DomainError):
            Gram.untrusted(g.n, g.sums, [[10, 15], [14, 20]]).check()     # not symmetric
        g = Gram.of([[1], [2]])
        with self.assertRaises(DomainError):
            Gram.untrusted(1, g.sums, g.cross).check()     # two distinct values, one observation
        with self.assertRaises(StrictTypeError):
            Gram.untrusted(F(2), g.sums, g.cross)
        # necessary, not sufficient: [1] was never in {[0], [2], [5]}
        ghost = Gram.of([[0], [2], [5]]) - Gram.of([[1]])
        self.assertEqual((ghost.n, ghost.sums, ghost.cross), (2, (6,), ((28,),)))
        self.assertNotIn(ghost, [Gram.of([a, b]) for a in ([0], [2], [5]) for b in ([0], [2], [5])])


class GramIndices(unittest.TestCase):
    """Issue 3: indices are measured columns; the intercept has no index."""

    def setUp(self):
        self.g = Gram.of([[1, 2, 5], [2, 4, 3], [4, 3, 8], [7, 1, 2]])

    def test_negative_and_out_of_range_indices_are_refused(self):
        g = self.g
        for call in (lambda: g.regression(-1, [0]), lambda: g.regression(2, [-1]),
                     lambda: g.regression(2, [0, -3]), lambda: g.regression(3, [0]),
                     lambda: g.regression(2, [0, 3]), lambda: g.regression(-1, [0], intercept=False),
                     lambda: g.mean(-1), lambda: g.mean(3), lambda: g.variance(-1),
                     lambda: g.covariance(0, 3), lambda: g.scatter(-1, 0), lambda: g.correlation(0, -2)):
            with self.assertRaises(DimensionError):
                call()
        for call in (lambda: g.regression(True, [0]), lambda: g.regression(2, [F(1)]),
                     lambda: g.regression(2, [0.0]), lambda: g.mean(None)):
            with self.assertRaises(StrictTypeError):
                call()
        with self.assertRaises(DomainError):
            g.regression(1, [0, 1])

    def test_valid_indices_are_unchanged(self):
        rows = [[1, 2, 5], [2, 4, 3], [4, 3, 8], [7, 1, 2]]
        xs, ys = [r[:2] for r in rows], [r[2] for r in rows]
        for intercept in (True, False):
            fit = self.g.regression(2, [0, 1], intercept=intercept)
            self.assertEqual(fit.coefficients, linear_ols(xs, ys, intercept).solution)
        fit = self.g.regression(0, iter([2]))                         # an iterator, last column as regressor
        self.assertEqual(fit.coefficients,
                         linear_ols([[r[2]] for r in rows], [r[0] for r in rows]).solution)


if __name__ == "__main__":
    unittest.main()
