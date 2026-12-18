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
CLEAN = {"DiscreteQuant/A.lean": "theorem alpha : True := trivial\n"
                                 "theorem Beta.gamma : True := trivial\n"}


def source(body):
    """A source file stating the two audited theorems, plus ``body``."""
    return {"DiscreteQuant/A.lean": CLEAN["DiscreteQuant/A.lean"] + body}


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
            "sorry": ["def t : 1 = 1 := by sorry\n",
                      "def t : False := sorryAx _ false\n"],
            "admit": ["def t : 1 = 1 := by\n  admit\n"],
            "native_decide": ["def t : 2 ^ 10 = 1024 := by native_decide\n"],
            "axiom": ["axiom cheat : False\n", "@[simp] axiom cheat : False\n",
                      "noncomputable axiom cheat : False\n", "unsafe axiom cheat : False\n",
                      "private axiom cheat : False\n", "namespace N\n  axiom cheat : False\nend N\n"],
        }
        for what, bodies in cases.items():
            for body in bodies:
                problems, _ = audit.audit(GOOD, AUDIT, source(body))
                self.assertEqual(len(problems), 1, body)
                self.assertIn(f"contains {what}", problems[0])

    def test_comments_and_strings_cannot_hide_code(self):
        hidden = [
            'def s := "/-"\ndef t : False := by sorry\n/- a comment -/\n',     # /- in a string
            "-- see /- below\ndef t : False := by sorry\n/- a comment -/\n",   # /- after --
            'def t : "--" = "--" ∧ False := ⟨rfl, by sorry⟩\n',                 # -- in a string
            "/- outer /- inner -/ still a comment -/ def t : False := by sorry\n",   # nesting
            "def c := '\"'\ndef t : False := by sorry\n",                       # a quote as a character
            'def s := "a\\"b"\ndef t : False := by sorry\n',                    # an escaped quote
        ]
        for body in hidden:
            problems, _ = audit.audit(GOOD, AUDIT, source(body))
            self.assertEqual(len(problems), 1, body)
            self.assertIn("contains sorry", problems[0])
        # a comment or a string that merely mentions the words is not a use, nor is a longer word
        harmless = ("/- no sorry here, /- nor nested sorry -/ and no axiom either -/\n"
                    "-- admit nothing\n"
                    'def s := "sorry, axiom, native_decide"\n'
                    "def sorry_free : True := trivial\n"
                    "def x' : Nat := 1\ndef y := x' + x'\n")
        self.assertEqual(audit.audit(GOOD, AUDIT, source(harmless))[0], [])
        self.assertEqual(audit.strip_comments("a -- b\nc /- d\ne -/ f").split(), ["a", "c", "f"])

    def test_every_stated_theorem_must_be_audited(self):
        extra = source("@[simp] theorem delta : True := trivial\n"
                       "private lemma eps (x : Nat) : x = x := rfl\n"
                       "theorem prime' : True := trivial\n")
        problems, _ = audit.audit(GOOD, AUDIT, extra)
        self.assertEqual(len(problems), 3)
        for name, problem in zip(("delta", "eps", "prime'"), problems):
            self.assertIn(f"{name}: stated in the sources and not listed", problem)
        self.assertEqual(audit.declared(extra), ["alpha", "Beta.gamma", "delta", "eps", "prime'"])
        # a statement inside a comment is not a statement
        self.assertEqual(audit.audit(GOOD, AUDIT, source("/- theorem zeta : True := trivial -/\n"))[0], [])

    def test_names_ending_in_a_prime_are_read(self):
        listing = AUDIT + "#print axioms prime'\n"
        out = GOOD + f"'DiscreteQuant.prime'' depends on axioms: {OK}\n"
        problems, table = audit.audit(out, listing, source("theorem prime' : True := trivial\n"))
        self.assertEqual(problems, [])
        self.assertEqual(table[-1], ("prime'", audit.STANDARD))

    def test_the_repository_sources_are_clean_and_the_audit_lists_them(self):
        sources = audit.lean_sources()
        self.assertGreaterEqual(len(sources), 5)
        self.assertEqual(audit.scan_sources(sources), [])
        names = audit.requested(audit.read(os.path.join(audit.HERE, "Audit.lean")))
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(names), 35)
        # the audit lists exactly the theorems and lemmas the sources state
        self.assertEqual(sorted(names), sorted(audit.declared(sources)))


if __name__ == "__main__":
    unittest.main()
