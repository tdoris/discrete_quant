"""Canonical serialisation (issue 9): exact round trips, one byte string
per mathematical object, validation on load, and refusal of anything else."""

import json
import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm import codec
from discrete_quant.dcm.certify import LinearSystem, PsdEvidence, SymmetricMatrix, Valid, verify
from discrete_quant.dcm.codec import Claim, CodecError, digest, dumps, loads
from discrete_quant.dcm.learn.quadratic import QuadraticProblem
from discrete_quant.dcm.operators import linalg as L
from discrete_quant.dcm.stats.schema import Field, Schema, SchemaError
from discrete_quant.dcm.stats.sufficient import INTERCEPT, Gram

SCHEMA = Schema((Field("spy", "return", 10 ** 4), Field("qqq", "return", F(10 ** 6, 3))),
                encoding="e", population="daily")
BIG = 3 ** 400 + 1


def rows(seed, n=12, k=3):
    rng = random.Random(seed)
    return [[rng.randint(-99, 99) for _ in range(k)] for _ in range(n)]


def edit(data, change):
    """Decode, change the envelope, and re-encode canonically."""
    env = json.loads(data)
    change(env)
    return json.dumps(env, sort_keys=True, separators=(",", ":")).encode("ascii")


class RoundTrips(unittest.TestCase):
    def test_large_integers_and_reduced_rationals(self):
        g = Gram.of([[BIG, -BIG, F(1, BIG)], [F(-7, 3), 5, 0]])
        back = loads(dumps(g))
        self.assertEqual(back, g)
        self.assertEqual(back.cross[0][0], BIG * BIG + F(49, 9))
        self.assertEqual(back.sums[2], F(1, BIG))
        self.assertIsInstance(back.n, int)
        text = dumps(g).decode("ascii")
        self.assertIn(f'"{-BIG + 5}"', text)                  # an integer is its digits, in a string
        self.assertNotIn("e+", text)
        self.assertTrue(all(isinstance(v, str) for v in json.loads(text)["body"]["sums"]))

    def test_every_kind(self):
        data = rows(1)
        gram = Gram.of(data, Schema(("a", "b", "c"), "integer"))
        problem = QuadraticProblem.from_gram(gram, "c", ["a", "b"])
        a = ((2, 1), (1, 3))
        psd = L.psd_check([[2, 1], [1, 2]])
        bad = L.psd_check([[1, 2], [2, 1]])
        objects = [
            SCHEMA, gram, Gram.of(data), problem,
            QuadraticProblem.from_observations([r[:2] for r in data], [r[2] for r in data], intercept=False),
            LinearSystem(a, (1, 2)), SymmetricMatrix(((2, 1), (1, 2))),
            L.solve(a, (1, 2)), L.solve([[1, 2], [2, 4]], [1, 2]), L.solve([[1, 2], [2, 4]], [1, 3]),
            L.solve_integer_certified(a, (1, 2)), psd, bad,
            Claim(LinearSystem(a, (1, 2)), L.solve(a, (1, 2))),
            Claim(LinearSystem(((1, 2), (2, 4)), (1, 3)), L.solve([[1, 2], [2, 4]], [1, 3])),
            Claim(SymmetricMatrix(((1, 2), (2, 1))), bad),
        ]
        for obj in objects:
            data_bytes = dumps(obj)
            back = loads(data_bytes)
            self.assertEqual(back, obj, type(obj).__name__)
            self.assertEqual(dumps(back), data_bytes)
            self.assertEqual(type(back), type(obj))
        self.assertEqual(loads(dumps(problem)).terms, (INTERCEPT, "a", "b"))
        self.assertEqual(loads(dumps(objects[4])).terms, (0, 1))
        self.assertEqual(loads(dumps(problem)).ols().result, problem.ols().result)

    def test_certificates_verify_after_loading(self):
        a, h = ((F(1, 2), 1), (1, 3)), (F(1, 3), 2)
        system = LinearSystem(a, h)
        for result in (L.solve(a, h), L.solve_integer_certified(a, h)):
            self.assertIsInstance(verify(loads(dumps(system)), loads(dumps(result))), Valid)
        m = SymmetricMatrix(((4, 2), (2, 1)))
        self.assertIsInstance(verify(loads(dumps(m)), loads(dumps(L.psd_check(m.m)))), Valid)


class DeterministicBytes(unittest.TestCase):
    def test_equal_mathematics_gives_equal_bytes(self):
        data = rows(2)
        ints = Gram.of(data)
        fractions = Gram(3)
        for r in reversed(data):
            fractions.add([F(v) for v in r])
        merged = Gram.of(data[:5]) + Gram.of(data[5:])
        removed = Gram.of(data + [[1, 2, 3]]) - Gram.of([[1, 2, 3]])
        self.assertEqual(len({dumps(x) for x in (ints, fractions, merged, removed)}), 1)
        self.assertEqual(digest(ints), digest(removed))
        self.assertNotEqual(digest(ints), digest(Gram.of(data, Schema(("a", "b", "c")))))
        self.assertNotEqual(digest(ints), digest(Gram.of(data[1:])))
        self.assertEqual(dumps(LinearSystem(((2, 1),), (1,))), dumps(LinearSystem(((F(4, 2), F(1)),), (F(3, 3),))))
        self.assertRegex(digest(ints), r"\A[0-9a-f]{64}\Z")

    def test_the_form_of_the_bytes(self):
        text = dumps(Gram.of([[1, -2], [F(1, 2), 0]], SCHEMA.as_rational())).decode("ascii")
        self.assertNotIn(" ", text.replace("daily", ""))
        env = json.loads(text)
        self.assertEqual(list(env), sorted(env))
        self.assertEqual((env["format"], env["version"], env["kind"]), ("dcm", 2, "gram"))
        self.assertEqual(env["body"]["cross"], [["5/4", "-2"], ["4"]])     # the upper triangle
        self.assertEqual(env["body"]["sums"], ["3/2", "-2"])
        self.assertEqual(dumps(Schema(("caf\u00e9",))).count(b"\\u00e9"), 1)


class Validation(unittest.TestCase):
    def setUp(self):
        self.gram = Gram.of(rows(3), Schema(("a", "b", "c"), "integer"))
        self.data = dumps(self.gram)

    def test_non_canonical_bytes_are_refused(self):
        env = json.loads(self.data)
        pretty = json.dumps(env, sort_keys=True).encode("ascii")
        unsorted = json.dumps(dict(reversed(list(env.items()))), separators=(",", ":")).encode("ascii")
        for data in (pretty, unsorted, self.data + b"\n", b" " + self.data, b"\xef\xbb\xbf" + self.data):
            with self.assertRaises(CodecError):
                loads(data)
        for spelling in ("+5", "05", "-0", "6/2", "3/1", "1/-2", "1.5", "1e3", " 5", "", "5/0", "0x10", "٣"):
            with self.assertRaises(CodecError, msg=spelling):
                loads(edit(self.data, lambda e: e["body"].__setitem__("n", spelling)))
        with self.assertRaises(CodecError):
            loads(self.data.replace(b'"k":3', b'"k":3,"k":3'))                 # duplicate key
        with self.assertRaises(CodecError):
            loads(edit(self.data, lambda e: e["body"]["schema"]["fields"][0].__setitem__("scale", "2/2")))

    def test_json_numbers_are_not_values(self):
        for value in (12, 12.0, 1e400, True, None, [12]):
            with self.assertRaises(CodecError, msg=repr(value)):
                loads(edit(self.data, lambda e: e["body"].__setitem__("n", value)))
        with self.assertRaises(CodecError):
            loads(self.data.replace(b'"k":3', b'"k":3.0'))
        with self.assertRaises(CodecError):
            loads(self.data.replace(b'"k":3', b'"k":NaN'))
        with self.assertRaises(CodecError):
            loads(self.data.replace(b'"k":3', b'"k":"3"'))

    def test_structure_is_validated(self):
        changes = {
            "wrong k": lambda e: e["body"].__setitem__("k", 2),
            "zero k": lambda e: e["body"].__setitem__("k", 0),
            "short sums": lambda e: e["body"]["sums"].pop(),
            "full matrix": lambda e: e["body"]["cross"].__setitem__(1, e["body"]["cross"][0]),
            "extra key": lambda e: e["body"].__setitem__("evidence", "VERIFIED"),
            "missing key": lambda e: e["body"].pop("schema"),
            "unknown kind": lambda e: e.__setitem__("kind", "grammar"),
            "wrong format": lambda e: e.__setitem__("format", "json"),
            "newer version": lambda e: e.__setitem__("version", 3),
            "version zero": lambda e: e.__setitem__("version", 0),
            "extra envelope key": lambda e: e.__setitem__("digest", "00"),
            "schema version": lambda e: e["body"]["schema"].__setitem__("version", 3),
            "old schema in new bytes": lambda e: (e["body"]["schema"].__setitem__("version", 1),
                                                  e["body"]["schema"].pop("lineage")),
            "schema width": lambda e: e["body"]["schema"]["fields"].pop(),
            "integer domain": lambda e: e["body"]["sums"].__setitem__(0, "1/2"),
            "body not an object": lambda e: e.__setitem__("body", []),
        }
        for what, change in changes.items():
            with self.assertRaises(CodecError, msg=what):
                loads(edit(self.data, change))
        for junk in (b"", b"{", b"[]", b"null", b'"gram"', b"\xff\xfe", b"[" * 100000):
            with self.assertRaises(CodecError):
                loads(junk)
        for not_bytes in (self.data.decode("ascii"), json.loads(self.data), None):
            with self.assertRaises(CodecError):
                loads(not_bytes)
        with self.assertRaises(CodecError):
            dumps(object())
        with self.assertRaises(CodecError):
            dumps(SymmetricMatrix(((1, 2), (3, 4))))
        with self.assertRaises(CodecError):
            dumps(LinearSystem(((0.5,),), (1,)))

    def test_invariants_are_checked_and_evidence_is_not_believed(self):
        back = loads(self.data)
        self.assertIs(back.evidence, PsdEvidence.VERIFIED)
        self.assertIs(loads(self.data, verify=False).evidence, PsdEvidence.NONE)
        impossible = Gram.untrusted(1, [2], [[2]])                           # [[1, 2], [2, 2]] is indefinite
        with self.assertRaises(CodecError):
            loads(dumps(impossible))
        self.assertEqual(loads(dumps(impossible), verify=False), impossible)
        with self.assertRaises(CodecError):
            loads(edit(self.data, lambda e: e["body"].__setitem__("n", "-1")))
        with self.assertRaises(CodecError):
            loads(edit(self.data, lambda e: e["body"].__setitem__("n", "1")))  # rank exceeds the count
        prob = QuadraticProblem.from_gram(self.gram, "c", ["a", "b"])
        self.assertIs(loads(dumps(prob)).evidence, PsdEvidence.VERIFIED)
        self.assertIs(loads(dumps(prob), verify=False).evidence, PsdEvidence.NONE)
        fake = QuadraticProblem([[1, 0], [0, 0]], [0, 1], 5, 3, ("a", "b"))
        with self.assertRaises(CodecError):
            loads(dumps(fake))

    def test_claims_are_verified_not_trusted(self):
        a = ((2, 1), (1, 3))
        system, result = LinearSystem(a, (1, 2)), L.solve(a, (1, 2))
        wrong = L.Unique(tuple(v + 1 for v in result.solution), result.prime)
        with self.assertRaises(CodecError):
            loads(dumps(Claim(system, wrong)))
        self.assertEqual(loads(dumps(Claim(system, wrong)), verify=False).result, wrong)
        lying = L.PsdResult(True, True, 1, ((1,),), (1,), ())                 # flags say PSD; the matrix is -1
        with self.assertRaises(CodecError):
            loads(dumps(Claim(SymmetricMatrix(((-1,),)), lying)))
        self.assertEqual(loads(dumps(lying)), lying)                          # alone it is only data
        contradictory = L.PsdResult(False, True, 0, (), (), (1,))
        with self.assertRaises(CodecError):
            loads(dumps(Claim(SymmetricMatrix(((-1,),)), contradictory)))
        with self.assertRaises(CodecError):
            loads(dumps(Claim(SymmetricMatrix(((1,),)), result)))             # an answer to another question
        with self.assertRaises(CodecError):
            dumps(Claim(system, "solved"))
        with self.assertRaises(CodecError):
            loads(edit(dumps(Claim(system, result)), lambda e: e["body"].__setitem__("problem", e["body"]["result"])))


class MergingLoadedObjects(unittest.TestCase):
    def test_compatible_merge_and_incompatible_are_refused(self):
        data = rows(4, n=20)
        schema = Schema(("a", "b", "c"), "integer", population="p")
        a, b = loads(dumps(Gram.of(data[:8], schema))), loads(dumps(Gram.of(data[8:], schema)))
        self.assertEqual(a + b, Gram.of(data, schema))
        self.assertEqual(dumps(a + b), dumps(Gram.of(data, schema)))
        self.assertIs((a + b).evidence, PsdEvidence.VERIFIED)
        for other in (Schema(("a", "c", "b"), "integer", population="p"), Schema(("a", "b", "c"), "integer"), None):
            c = loads(dumps(Gram.of(data[8:], other) if other else Gram.of(data[8:])))
            with self.assertRaises(SchemaError):
                a + c
        unverified = loads(dumps(Gram.of(data[8:], schema)), verify=False)
        self.assertIs((a + unverified).evidence, PsdEvidence.NONE)


class Versions(unittest.TestCase):
    def test_older_versions_are_migrated(self):
        gram = Gram.of(rows(5))
        current = json.loads(dumps(gram))
        now = codec.VERSION
        old = dict(current, version=0)                                        # as the current reader sees it
        old["body"] = {("count" if k == "n" else k): v for k, v in current["body"].items()}
        old_bytes = json.dumps(old).encode("ascii")                           # not canonical, and need not be
        saved = dict(codec.MIGRATIONS)
        try:
            codec.VERSION = now + 1                                           # a reader one version on
            codec.MIGRATIONS[("gram", now)] = lambda body: {("n" if k == "count" else k): v for k, v in body.items()}
            before = dict(old, version=now)
            self.assertEqual(loads(json.dumps(before).encode("ascii")), gram)
            self.assertEqual(json.loads(dumps(gram))["version"], now + 1)
            with self.assertRaises(CodecError):                               # no path from this kind
                loads(json.dumps(dict(json.loads(dumps(SCHEMA)), version=now)).encode("ascii"))
            with self.assertRaises(CodecError):
                loads(json.dumps(dict(old, version=now + 2)).encode("ascii"))
        finally:
            codec.VERSION = now
            codec.MIGRATIONS.clear()
            codec.MIGRATIONS.update(saved)
        with self.assertRaises(CodecError):
            loads(old_bytes)
        self.assertEqual(loads(dumps(gram)), gram)

    def test_version_1_bytes_still_load(self):
        """Bytes written before schemas had a lineage (format version 1),
        kept here literally."""
        gram_v1 = (b'{"body":{"cross":[["5","11"],["25"]],"k":2,"n":"2","schema":{"domain":"integer",'
                   b'"encoding":"e1","fields":[{"name":"a","scale":"1/1","unit":"u"},{"name":"b",'
                   b'"scale":"100/1","unit":"u"}],"missing":"complete","population":"p","version":1},'
                   b'"sums":["3","7"]},"format":"dcm","kind":"gram","version":1}')
        schema = Schema((Field("a", "u"), Field("b", "u", 100)), "integer", "e1", population="p")
        gram = Gram.of([[1, 3], [2, 4]], schema)
        back = loads(gram_v1)
        self.assertEqual(back, gram)
        self.assertEqual(back.schema.lineage, "")
        self.assertIs(back.evidence, PsdEvidence.VERIFIED)
        self.assertEqual((back + gram).n, 4)                                  # and combines with new objects
        self.assertNotEqual(dumps(back), gram_v1)                             # rewritten in version 2
        self.assertEqual(loads(dumps(back)), back)
        schema_v1 = (b'{"body":{"domain":"rational","encoding":"","fields":[{"name":"x","scale":"1/1",'
                     b'"unit":""}],"missing":"complete","population":"","version":1},"format":"dcm",'
                     b'"kind":"schema","version":1}')
        self.assertEqual(loads(schema_v1), Schema(("x",)))
        problem_v1 = (b'{"body":{"g":[["2"]],"h":["3"],"intercept":false,"n":"2","q":"5","response":null,'
                      b'"schema":null,"terms":[["s","x"]],"y_sum":null},"format":"dcm",'
                      b'"kind":"quadratic-problem","version":1}')
        self.assertEqual(loads(problem_v1), QuadraticProblem([[2]], [3], 5, 2, ("x",)))
        claim_v1 = (b'{"body":{"problem":{"body":{"a":[["2"]],"h":["4"]},"format":"dcm","kind":"linear-system",'
                    b'"version":1},"result":{"body":{"prime":"1000003","solution":["2"]},"format":"dcm",'
                    b'"kind":"unique","version":1}},"format":"dcm","kind":"claim","version":1}')
        self.assertEqual(loads(claim_v1).result.solution, (2,))
        # a version 1 envelope is not a licence for a malformed body
        with self.assertRaises(CodecError):
            loads(gram_v1.replace(b'"n":"2"', b'"n":"1"'))                    # rank 2 from one observation
        with self.assertRaises(CodecError):
            loads(gram_v1.replace(b'"version":1},"sums"', b'"version":1,"lineage":"x"},"sums"'))


if __name__ == "__main__":
    unittest.main()
