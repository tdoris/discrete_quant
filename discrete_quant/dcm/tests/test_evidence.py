"""Evidence of positive semidefiniteness on typed objects, and the
integer-form solution certificate (issue 10)."""

import copy
import dataclasses
import pickle
import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.certify import Invalid, LinearSystem, PsdEvidence, Valid, verify
from discrete_quant.dcm.core import Budget, DimensionError, DomainError, ResourceLimit, StrictTypeError
from discrete_quant.dcm.learn.linear import CertifiedCandidate
from discrete_quant.dcm.learn.quadratic import Model, QuadraticProblem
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

    def test_the_state_cannot_be_written_from_outside(self):
        g = Gram.of(rows(6))
        self.assertIsInstance(g.sums, tuple)
        self.assertIsInstance(g.cross, tuple)
        self.assertIsInstance(g.cross[0], tuple)
        with self.assertRaises(TypeError):
            g.cross[0][0] = -1
        with self.assertRaises(TypeError):
            g.sums[0] = 10 ** 9
        for name, value in (("n", 1), ("sums", [0] * 3), ("cross", [[-1] * 3] * 3),
                            ("evidence", VERIFIED), ("schema", None), ("k", 2)):
            with self.assertRaises(AttributeError):
                setattr(g, name, value)
        with self.assertRaises(AttributeError):
            g.anything_else = 1
        self.assertEqual(g, Gram.of(rows(6)))
        self.assertIs(g.evidence, CONSTRUCTED)

    def test_the_views_follow_every_tracked_change(self):
        data = rows(6)
        g = Gram.of(data[:3])
        before = (g.sums, g.cross)
        g.add(data[3])
        self.assertNotEqual((g.sums, g.cross), before)
        self.assertEqual((g.sums, g.cross), (Gram.of(data[:4]).sums, Gram.of(data[:4]).cross))
        g.add(data[3], weight=-1)
        self.assertEqual((g.sums, g.cross), before)
        self.assertIs(g.evidence, NONE)                          # a removal: tracked

    def test_tampered_numbers_enter_as_untrusted_and_are_caught(self):
        g = Gram.of(rows(6))
        cross = [list(r) for r in g.cross]
        cross[0][0] = -1
        forged = Gram.untrusted(g.n, g.sums, cross)
        self.assertIs(forged.evidence, NONE)
        with self.assertRaises(DomainError):
            forged.establish_psd()
        with self.assertRaises(DomainError):
            forged.check()
        self.assertIs(forged.evidence, NONE)
        with self.assertRaises(DomainError):                     # and no model is fitted from it
            QuadraticProblem.from_gram(forged, 2, [0, 1]).ols()

    def test_old_pickles_load_without_evidence(self):
        g = Gram.of(rows(6))
        back = pickle.loads(pickle.dumps(g))
        self.assertEqual(back, g)
        self.assertIs(back.evidence, NONE)
        old = Gram.__new__(Gram)                                 # the slot names of earlier versions
        old.__setstate__((None, {"k": 1, "n": 2, "sums": [3], "cross": [[5]], "schema": None,
                                 "evidence": VERIFIED}))
        self.assertEqual(old, Gram.of([[1], [2]]))
        self.assertIs(old.evidence, NONE)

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

    def test_evidence_cannot_be_supplied(self):
        xs, ys = [r[:3] for r in self.data], [r[3] for r in self.data]
        prob = QuadraticProblem.from_observations(xs, ys)
        args = (prob.g, prob.h, prob.q, prob.n, prob.terms, None, prob.y_sum, None, True)
        self.assertEqual(QuadraticProblem(*args), prob)
        with self.assertRaises(TypeError):
            QuadraticProblem(*args, CONSTRUCTED)                 # not a positional argument
        with self.assertRaises(TypeError):
            QuadraticProblem(*args[:5], evidence=VERIFIED)       # nor a keyword
        with self.assertRaises(ValueError):
            dataclasses.replace(prob, evidence=VERIFIED)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            prob.evidence = VERIFIED
        with self.assertRaises(dataclasses.FrozenInstanceError):
            prob.g = ((-1,),)
        # replacing a value gives a problem with no evidence, which is decided before any fit
        changed = dataclasses.replace(prob, g=tuple(tuple(-v for v in r) for r in prob.g))
        self.assertIs(changed.evidence, NONE)
        with self.assertRaises(DomainError):
            changed.certify_ridge(1, [0] * len(prob))
        same = dataclasses.replace(prob, response="y")
        self.assertIs(same.evidence, NONE)
        self.assertIs(same.ols().problem.evidence, VERIFIED)
        for copied in (pickle.loads(pickle.dumps(prob)), copy.copy(prob), copy.deepcopy(prob)):
            self.assertEqual(copied, prob)
            self.assertIs(copied.evidence, NONE)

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
        decided = bare.certify_ridge(2, cand)                    # decided before the bound is given
        self.assertEqual(decided.parameters["psd"], "verified")
        self.assertIs(decided.problem.evidence, VERIFIED)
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

    def test_no_route_gives_the_indefinite_matrix_a_bound(self):
        # issue 18: G = [[-1/2]], lam = 1. A "bound" of 1/4 was obtainable by claiming evidence;
        # the true squared error of the candidate 1 is 1.
        indefinite = QuadraticProblem([[F(-1, 2)]], [0], 0, 1, ("a",))
        self.assertIs(indefinite.evidence, NONE)
        attempts = [
            lambda: indefinite.certify_ridge(1, [1]),
            lambda: dataclasses.replace(indefinite).certify_ridge(1, [1]),
            lambda: indefinite.select(["a"]).certify_ridge(1, [1]),
            lambda: pickle.loads(pickle.dumps(indefinite)).certify_ridge(1, [1]),
            lambda: QuadraticProblem.from_gram(Gram.untrusted(1, [0, 0], [[F(-1, 2), 0], [0, 0]]),
                                               1, [0], intercept=False).certify_ridge(1, [1]),
        ]
        for attempt in attempts:
            with self.assertRaises(DomainError):
                attempt()

    def test_verify_does_not_rely_on_evidence(self):
        # a model assembled by hand around an invalid problem: the check decides the numbers
        indefinite = QuadraticProblem([[F(-1, 2)]], [0], 0, 1, ("a",))
        forged = CertifiedCandidate((F(1),), (F(1, 2),), F(1, 4), False, F(1))
        model = Model(indefinite, "ridge-candidate", {"lam": F(1), "penalise": (True,)}, forged)
        self.assertFalse(model.verify())
        self.assertIn("not positive semidefinite", model.check().failures[0])
        # even with the private seal forced, which is outside the contract
        object.__setattr__(indefinite, "evidence", VERIFIED)
        self.assertFalse(Model(indefinite, "ridge-candidate", model.parameters, forged).verify())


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
