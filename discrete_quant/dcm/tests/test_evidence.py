"""Evidence of positive semidefiniteness on typed objects, and the
integer-form solution certificate (issue 10)."""

import pickle
import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.certify import Invalid, LinearSystem, PsdEvidence, Valid, verify
from discrete_quant.dcm.core import Budget, DimensionError, DomainError, ResourceLimit, StrictTypeError
from discrete_quant.dcm.learn.quadratic import QuadraticProblem
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.stats.schema import Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import Gram

NONE, CONSTRUCTED, VERIFIED = PsdEvidence.NONE, PsdEvidence.CONSTRUCTED, PsdEvidence.VERIFIED


def rows(seed, n=12, k=3):
    rng = random.Random(seed)
    return [[rng.randint(-9, 9) for _ in range(k)] for _ in range(n)]


class EvidenceOrder(unittest.TestCase):
    def test_meet_is_the_weaker(self):
        self.assertEqual(VERIFIED.meet(CONSTRUCTED), CONSTRUCTED)
        self.assertEqual(CONSTRUCTED.meet(NONE), NONE)
        self.assertEqual(VERIFIED.meet(VERIFIED), VERIFIED)
        self.assertEqual([e.established for e in (NONE, CONSTRUCTED, VERIFIED)], [False, True, True])


class GramEvidence(unittest.TestCase):
    def test_trusted_constructors(self):
        self.assertIs(Gram(3).evidence, CONSTRUCTED)
        self.assertIs(Gram.of(rows(1)).evidence, CONSTRUCTED)
        self.assertIs(Gram.of([[F(1, 2), 1, 1]]).evidence, CONSTRUCTED)
        g = Gram(3)
        for r in rows(1):
            g.add(r)
        g.add(rows(1)[0], weight=3)
        self.assertIs(g.evidence, CONSTRUCTED)

    def test_propagation_through_sums_and_congruences(self):
        a, b = Gram.of(rows(2)), Gram.of(rows(3))
        self.assertIs((a + b).evidence, CONSTRUCTED)
        maps = [{0: 1, 1: -1}, {2: F(1, 2)}]
        for derived in (a.transform(maps, [1, 0]), a.select([2, 0]), a.centre(),
                        a.declare(Schema(("x", "y", "z"))),
                        a.declare(Schema(("x", "y", "z"))).rescale({"x": 3}),
                        a.declare(Schema(("x", "y", "z"), "integer")).as_rational()):
            self.assertIs(derived.evidence, CONSTRUCTED)
            derived.check()                                     # and the claim is true
        v = (a + b) - b
        self.assertIs(v.evidence, VERIFIED)
        self.assertIs(v.transform(maps).evidence, VERIFIED)
        self.assertIs((v + a).evidence, CONSTRUCTED)            # the weaker of the two
        untrusted = Gram.untrusted(a.n, a.sums, a.cross)
        self.assertIs((a + untrusted).evidence, NONE)
        self.assertIs(untrusted.transform(maps).evidence, NONE)
        self.assertIs(untrusted.select([0]).evidence, NONE)

    def test_removal_invalidates_and_checks_re_establish(self):
        data = rows(4)
        g = Gram.of(data)
        g.add(data[0], weight=-1)
        self.assertIs(g.evidence, NONE)
        self.assertIs(g.establish_psd(), VERIFIED)
        self.assertIs(g.evidence, VERIFIED)
        g.add(data[1])                                           # adding keeps what there was
        self.assertIs(g.evidence, VERIFIED)
        diff = Gram.of(data) - Gram.of(data[:4])
        self.assertIs(diff.evidence, VERIFIED)
        with self.assertRaises(DomainError):
            Gram.of([[1], [1]]) - Gram.of([[0]])
        refused = Gram.of(data)
        with self.assertRaises(DomainError):
            refused.add([99, 99, 99], weight=-1)
        self.assertIs(refused.evidence, CONSTRUCTED)             # a refused removal changes nothing

    def test_untrusted_inputs(self):
        g = Gram.of(rows(5))
        copy = Gram.untrusted(g.n, g.sums, g.cross)
        self.assertEqual(copy, g)                                # equality ignores evidence
        self.assertIs(copy.evidence, NONE)
        self.assertIs(pickle.loads(pickle.dumps(g)).evidence, NONE)
        self.assertIs(copy.check().evidence, VERIFIED)
        bad = Gram.untrusted(1, [2], [[2]])                      # [[1, 2], [2, 2]] is indefinite
        with self.assertRaises(DomainError):
            bad.establish_psd()
        self.assertIs(bad.evidence, NONE)
        with self.assertRaises(DomainError):
            bad.check()
        for call in (lambda: Gram.untrusted(1, [1, 2], [[1]]), lambda: Gram.untrusted(1, [1], [[1, 2]])):
            with self.assertRaises(DimensionError):
                call()
        for call in (lambda: Gram.untrusted(1.0, [1], [[1]]), lambda: Gram.untrusted(1, [0.5], [[1]])):
            with self.assertRaises(StrictTypeError):
                call()
        with self.assertRaises(SchemaError):
            Gram.untrusted(1, [F(1, 2)], [[F(1, 4)]], Schema(("a",), "integer"))

    def test_check_is_never_skipped_and_detects_tampering(self):
        g = Gram.of(rows(6))
        g.cross[0][0] = -1                                       # written from outside: not tracked
        self.assertIs(g.evidence, CONSTRUCTED)
        self.assertIs(g.establish_psd(), CONSTRUCTED)            # provenance is believed
        with self.assertRaises(DomainError):
            g.check()                                            # the numbers are not
        self.assertIs(g.evidence, NONE)

    def test_resource_limit_establishes_nothing(self):
        g = Gram.untrusted(*(lambda s: (s.n, s.sums, s.cross))(Gram.of(rows(7, n=30, k=6))))
        out = g.establish_psd(Budget(steps=2))
        self.assertIsInstance(out, ResourceLimit)
        self.assertIs(g.evidence, NONE)
        self.assertIsInstance(g.establish_psd(Budget(bits=3)), ResourceLimit)
        self.assertIs(g.establish_psd(Budget(steps=10 ** 6)), VERIFIED)
        self.assertIsInstance(L.psd_decide([[2, 1], [1, 2]], Budget(steps=0)), ResourceLimit)
        self.assertTrue(L.psd_decide([[2, 1], [1, 2]], Budget(steps=1)).is_pd)
        self.assertFalse(L.psd_decide([[1, 2], [2, 1]], Budget(steps=1)).is_psd)


class ProblemEvidence(unittest.TestCase):
    def setUp(self):
        self.data = rows(8, n=20, k=4)
        self.gram = Gram.of(self.data)

    def test_evidence_follows_the_source(self):
        self.assertIs(QuadraticProblem.from_gram(self.gram, 3, [0, 1, 2]).evidence, CONSTRUCTED)
        xs, ys = [r[:3] for r in self.data], [r[3] for r in self.data]
        prob = QuadraticProblem.from_observations(xs, ys)
        self.assertIs(prob.evidence, CONSTRUCTED)
        self.assertIs(prob.select([0, 1]).evidence, CONSTRUCTED)
        outside = Gram.untrusted(self.gram.n, self.gram.sums, self.gram.cross)
        self.assertIs(QuadraticProblem.from_gram(outside, 3, [0, 1, 2]).evidence, NONE)
        bare = QuadraticProblem(prob.g, prob.h, prob.q, prob.n, prob.terms)
        self.assertIs(bare.evidence, NONE)
        self.assertEqual(bare.establish_psd().evidence, VERIFIED)
        self.assertIs(prob.establish_psd(), prob)
        self.assertIsInstance(bare.establish_psd(Budget(steps=1)), ResourceLimit)
        with self.assertRaises(DomainError):
            QuadraticProblem(prob.g, prob.h, prob.q, prob.n, prob.terms, evidence="yes")

    def test_statistics_of_no_dataset_are_refused(self):
        # h outside the range of G: no data has these statistics, and the normal equations fail
        fake = QuadraticProblem([[1, 0], [0, 0]], [0, 1], 5, 3, ("a", "b"))
        with self.assertRaises(DomainError):
            fake.establish_psd()
        with self.assertRaises(DomainError):
            fake.ols().beta
        with self.assertRaises(DomainError):
            QuadraticProblem([[-1]], [0], 1, 3, ("a",)).establish_psd()
        with self.assertRaises(DomainError):                     # q too small for G and h
            QuadraticProblem([[1]], [2], 3, 3, ("a",)).establish_psd()

    def test_ridge_bound_uses_evidence_and_never_trusts_a_bare_matrix(self):
        xs, ys = [r[:3] for r in self.data], [r[3] for r in self.data]
        prob = QuadraticProblem.from_observations(xs, ys)
        exact = prob.ridge(2).beta
        cand = [b + F(1, 50) for b in exact]
        trusted = prob.certify_ridge(2, cand)
        self.assertEqual(trusted.parameters["psd"], "constructed")
        bare = QuadraticProblem(prob.g, prob.h, prob.q, prob.n, prob.terms, intercept=True)
        decided = bare.certify_ridge(2, cand)
        self.assertEqual(decided.parameters["psd"], "decided")
        self.assertEqual(trusted.result, decided.result)
        self.assertTrue(trusted.verify() and decided.verify())
        self.assertLessEqual(sum((a - b) ** 2 for a, b in zip(cand, exact)), trusted.result.error_bound_squared)
        self.assertEqual(bare.establish_psd().certify_ridge(2, cand).parameters["psd"], "verified")
        # the indefinite matrix of issue 1 gets no bound by any route
        indefinite = QuadraticProblem([[F(-1, 2)]], [0], 0, 1, ("a",))
        with self.assertRaises(DomainError):
            indefinite.certify_ridge(1, [1])
        with self.assertRaises(DomainError):
            indefinite.establish_psd()
        # evidence does not replace the decision when lam is not the bound in question
        self.assertEqual(prob.certify_ridge(2, cand, mu=1).parameters["psd"], "decided")
        with self.assertRaises(DomainError):
            prob.certify_ridge(2, cand, penalise_intercept=False)
        with self.assertRaises(DomainError):
            prob.certify_ridge(0, cand)
        with self.assertRaises(DimensionError):
            prob.certify_ridge(2, cand[:2])

    def test_verify_does_not_rely_on_evidence(self):
        lying = QuadraticProblem([[F(-1, 2)]], [0], 0, 1, ("a",), evidence=CONSTRUCTED)
        model = lying.certify_ridge(1, [1])                      # provenance was claimed falsely
        self.assertEqual(model.result.error_bound_squared, F(1, 4))
        self.assertFalse(model.verify())                         # the independent check refuses it


class IntegerSolutionCertificate(unittest.TestCase):
    def test_identity_and_uniqueness_are_checked_against_the_problem(self):
        rng = random.Random(9)
        for _ in range(25):
            n = rng.randint(1, 5)
            a = [[F(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(n)] for _ in range(n)]
            h = [F(rng.randint(-9, 9), rng.randint(1, 3)) for _ in range(n)]
            if L.det(a) == 0:
                continue
            cert = L.solve_integer_certified(a, h)
            problem = LinearSystem(tuple(map(tuple, a)), tuple(h))
            self.assertIsInstance(verify(problem, cert), Valid)
            self.assertEqual(tuple(F(b, cert.d) for b in cert.b), L.solve(a, h).solution)
            self.assertEqual(L.matvec(a, list(cert.b)), [cert.d * v for v in h])
            wrong = L.IntegerSolution(tuple(b + 1 for b in cert.b), cert.d, cert.prime)
            self.assertIsInstance(verify(problem, wrong), Invalid)
            other = LinearSystem(problem.a, tuple(v + 1 for v in h))
            self.assertIsInstance(verify(other, cert), Invalid)   # a certificate for another problem

    def test_malformed_and_non_unique_claims(self):
        problem = LinearSystem(((2, 1), (1, 3)), (1, 2))
        good = L.solve_integer_certified([[2, 1], [1, 3]], [1, 2])
        self.assertEqual((good.b, good.d), ((1, 3), 5))
        for bad in (L.IntegerSolution((1, 3), 0, good.prime), L.IntegerSolution((1, 3), -5, good.prime),
                    L.IntegerSolution((F(1, 5), F(3, 5)), 1, good.prime), L.IntegerSolution((1,), 5, good.prime),
                    L.IntegerSolution((1, 3), 5, 4), L.IntegerSolution((2, 6), 10, 1),
                    L.IntegerSolution((1.0, 3.0), 5, good.prime)):
            self.assertIsInstance(verify(problem, bad), Invalid)
        self.assertIsInstance(verify(problem, L.IntegerSolution((2, 6), 10, good.prime)), Valid)
        # a singular system: the identity can hold, uniqueness cannot be certified
        singular = LinearSystem(((1, 2), (2, 4)), (1, 2))
        self.assertIsInstance(verify(singular, L.IntegerSolution((1, 0), 1, good.prime)), Invalid)
        with self.assertRaises(DomainError):
            L.solve_integer_certified([[1, 2], [2, 4]], [1, 2])
        with self.assertRaises(DomainError):
            L.solve_integer_certified([[1, 2], [2, 4]], [1, 3])
        self.assertIsInstance(L.solve_integer_certified([[2, 1], [1, 3]], [1, 2], Budget(steps=0)), ResourceLimit)


if __name__ == "__main__":
    unittest.main()
