"""The audit script must fail when it should. These tests need no Lean:
they feed it output and sources of the kinds it has to reject.

    python -m unittest formal/test_audit.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit  # noqa: E402

OK = "[propext, Classical.choice, Quot.sound]"
AUDIT = "import DiscreteQuant\nopen DiscreteQuant\n#print axioms alpha\n#print axioms Beta.gamma\n"
GOOD = (f"'DiscreteQuant.alpha' depends on axioms: {OK}\n"
        f"'DiscreteQuant.Beta.gamma' depends on axioms: {OK}\n")
CLEAN = {"DiscreteQuant/A.lean": "theorem alpha : True := trivial\n"}


class Audit(unittest.TestCase):
    def test_a_clean_run_passes_and_reports_the_standard_axioms(self):
        problems, table = audit.audit(GOOD, AUDIT, CLEAN)
        self.assertEqual(problems, [])
        self.assertEqual([name for name, _ in table], ["alpha", "Beta.gamma"])
        text = audit.report(problems, table)
        self.assertIn("PASSED", text)
        self.assertIn("propext, Classical.choice, Quot.sound", text)
        self.assertIn("tested, not verified", text)

    def test_no_axioms_at_all_is_fine(self):
        out = "'DiscreteQuant.alpha' does not depend on any axioms\n" \
              f"'DiscreteQuant.Beta.gamma' depends on axioms: [propext]\n"
        problems, table = audit.audit(out, AUDIT, CLEAN)
        self.assertEqual(problems, [])
        self.assertEqual(dict(table), {"alpha": (), "Beta.gamma": ("propext",)})

    def test_an_unfinished_proof_fails(self):
        out = GOOD.replace(OK, "[propext, sorryAx, Quot.sound]", 1)
        problems, _ = audit.audit(out, AUDIT, CLEAN)
        self.assertEqual(len(problems), 1)
        self.assertIn("alpha: depends on sorryAx", problems[0])
        self.assertIn("FAILED", audit.report(problems, []))

    def test_any_other_axiom_fails(self):
        for extra in ("Lean.ofReduceBool", "Lean.trustCompiler", "DiscreteQuant.my_axiom"):
            out = GOOD.replace(OK, f"[propext, {extra}]", 1)
            problems, _ = audit.audit(out, AUDIT, CLEAN)
            self.assertEqual(len(problems), 1, extra)
            self.assertIn(extra, problems[0])

    def test_a_theorem_without_a_result_fails(self):
        problems, table = audit.audit(GOOD.splitlines()[0], AUDIT, CLEAN)
        self.assertEqual(len(table), 1)
        self.assertIn("Beta.gamma: no result", problems[0])
        self.assertTrue(audit.audit("", AUDIT, CLEAN)[0])
        self.assertIn("asks about no theorem", audit.audit(GOOD, "import DiscreteQuant\n", CLEAN)[0][0])
        # a request that is commented out is not a request
        commented = AUDIT.replace("#print axioms alpha", "-- #print axioms alpha")
        self.assertEqual(audit.requested(commented), ["Beta.gamma"])

    def test_wrapped_axiom_lists_are_read(self):
        out = ("'DiscreteQuant.alpha' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n"
               f"'DiscreteQuant.Beta.gamma' depends on axioms: {OK}\n")
        problems, table = audit.audit(out, AUDIT, CLEAN)
        self.assertEqual(problems, [])
        self.assertEqual(table[0][1], audit.STANDARD)

    def test_forbidden_constructs_in_the_sources_fail(self):
        cases = {
            "sorry": "theorem t : 1 = 1 := by sorry\n",
            "admit": "theorem t : 1 = 1 := by\n  admit\n",
            "native_decide": "theorem t : 2 ^ 10 = 1024 := by native_decide\n",
            "axiom declaration": "axiom cheat : False\n",
        }
        for what, source in cases.items():
            problems, _ = audit.audit(GOOD, AUDIT, {"DiscreteQuant/A.lean": source})
            self.assertEqual(len(problems), 1, what)
            self.assertIn(what, problems[0])
        # mentioned in a comment or as part of a longer word: not a use
        harmless = ("/- no sorry here, and no axiom either -/\n-- admit nothing\n"
                    "theorem sorry_free : True := trivial\n#print axioms sorry_free\n"
                    "theorem t (h : axiomatic) : True := trivial\n")
        self.assertEqual(audit.scan_sources({"A.lean": harmless.replace("axiomatic", "True")}), [])

    def test_the_repository_sources_are_clean_and_the_audit_lists_them(self):
        sources = audit.lean_sources()
        self.assertGreaterEqual(len(sources), 5)
        self.assertEqual(audit.scan_sources(sources), [])
        names = audit.requested(audit.read(os.path.join(audit.HERE, "Audit.lean")))
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(names), 23)
        # every audited theorem is stated in the sources
        code = "\n".join(audit.strip_comments(t) for t in sources.values())
        for name in names:
            self.assertRegex(code, r"\b(theorem|lemma)\s+" + name.replace(".", r"\.") + r"\b", name)


if __name__ == "__main__":
    unittest.main()
