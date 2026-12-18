"""Execution backends (issue 12): every exact backend gives the reference
answer, a bounded backend never returns a wrapped one, certified results
cover their true error, and approximate results are measured, not trusted."""

import io
import json
import os
import tempfile
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.core import DimensionError, StrictTypeError
from discrete_quant.dcm.operators import linalg
from discrete_quant.dcm.stats.sufficient import Gram
from discrete_quant.discrete import backends as B
from discrete_quant.discrete import bench_backends as bench
from discrete_quant.discrete.backends import Exactness

NATIVE = B._native_available()
NUMPY = B.np is not None


def by_name(task):
    return {b.name: b for b in B.backends(task)}


class Registry(unittest.TestCase):
    def test_every_backend_states_its_kind(self):
        all_backends = B.backends()
        self.assertEqual({b.task for b in all_backends}, {"accumulate", "solve"})
        self.assertTrue(all(isinstance(b.exactness, Exactness) for b in all_backends))
        self.assertEqual(by_name("accumulate")["float64"].exactness, Exactness.APPROXIMATE)
        self.assertEqual(by_name("solve")["float64-certified"].exactness, Exactness.CERTIFIED)
        self.assertEqual(B.backends("accumulate")[0].name, "reference")
        self.assertTrue(all(b.available for b in all_backends if b.name in ("reference", "block", "dixon")))


class AccumulationEquivalence(unittest.TestCase):
    def exact(self, rows):
        results = [b.run(rows) for b in B.backends("accumulate")
                   if b.available and b.exactness is Exactness.EXACT]
        for r in results[1:]:
            self.assertEqual(r, results[0])
        return results[0]

    def test_exact_backends_agree_across_bit_widths(self):
        for n, k, bits in ((50, 3, 8), (200, 4, 31), (40, 2, 62), (4, 2, 63), (30, 3, 64), (20, 2, 300)):
            rows = bench.integer_rows(n, k, bits)
            g = self.exact(rows)
            self.assertEqual(g.n, n)
            self.assertEqual(g.cross[0][k - 1], sum(r[0] * r[k - 1] for r in rows))
            self.assertTrue(all(type(v) is int for v in g.sums))

    def test_boundary_values(self):
        top = (1 << 63) - 1
        for rows in ([(top, top)] * 5, [(-top - 1, top)] * 5, [(top, -top - 1), (-top - 1, top)],
                     [(0, 0)], [(1 << 63, 1)], [(-(1 << 200), 3), (7, 1 << 200)]):
            g = self.exact([tuple(r) for r in rows])
            self.assertEqual(g.cross[0][1], sum(r[0] * r[1] for r in rows))

    @unittest.skipUnless(NATIVE, "native kernels not built")
    def test_the_bounded_kernel_detects_overflow_and_the_backend_falls_back(self):
        top = (1 << 63) - 1
        rows = [(top, top)] * 5                          # 5 * (2^63 - 1)^2 exceeds 127 bits
        with self.assertRaises(OverflowError):
            B.accumulate_native_strict(rows)             # never a wrapped value
        self.assertEqual(B.accumulate_native(rows), B.accumulate_reference(rows))
        self.assertEqual(B.accumulate_native(rows).cross[0][0], 5 * top * top)
        with self.assertRaises(OverflowError):           # beyond int64 on the way in
            B.accumulate_native_strict([(1 << 63, 1)])
        self.assertEqual(B.accumulate_native([(1 << 63, 1)]), B.accumulate_reference([(1 << 63, 1)]))
        fits = [(top, 1), (-top, 1)]
        self.assertEqual(B.accumulate_native_strict(fits), B.accumulate_reference(fits))

    @unittest.skipUnless(NATIVE, "native kernels not built")
    def test_the_bounded_kernel_refuses_non_integers(self):
        from discrete_quant.discrete.native import auto
        cols = [[1, 2], [F(1, 2), 3]]
        try:                                             # either refused or computed exactly elsewhere
            out = auto.gram(cols)
        except Exception as exc:
            self.assertNotIsInstance(exc, AssertionError)
        else:
            self.assertEqual(out.to_gram(), Gram.of([(1, F(1, 2)), (2, 3)]))

    @unittest.skipUnless(NUMPY, "numpy not installed")
    def test_float_accumulation_is_measured_against_the_exact_result(self):
        with self.assertRaises(DimensionError):
            B.accumulate_float64([[1, 2], [3, 4, 5]])
        with self.assertRaises(DimensionError):
            B.accumulate_float64([])
        small = bench.integer_rows(100, 3, 16)
        self.assertEqual(B.accumulation_error(B.accumulate_float64(small), Gram.of(small)), 0.0)
        wide = bench.integer_rows(100, 3, 60)            # products need 120 bits; a float has 53
        err = B.accumulation_error(B.accumulate_float64(wide), Gram.of(wide))
        self.assertGreater(err, 0.0)
        self.assertLess(err, 1e-12)
        with self.assertRaises(OverflowError):
            B.accumulate_float64([(1 << 2000, 1)])
        # an exact difference a float cannot see
        rows = [(2 ** 53 + 1, 1), (-(2 ** 53), 1)]
        self.assertEqual(Gram.of(rows).sums[0], 1)
        self.assertNotEqual(B.accumulate_float64(rows)[1][0], 1.0)


class SolveEquivalence(unittest.TestCase):
    def test_exact_solvers_agree_and_their_certificates_check(self):
        for n, p, coll, den, lam in ((40, 3, 0, 0, "1/10"), (40, 5, 0, 0, "0"), (40, 4, 10 ** 6, 0, "1/10"),
                                     (40, 4, 10 ** 6, 0, "0"), (12, 3, 0, 8, "1/3"), (12, 3, 0, 8, "0")):
            problem = B.problem_from_rows(bench.design_rows(n, p, coll, den))
            lam = F(lam)
            results = [b.run(problem, lam) for b in B.backends("solve") if b.exactness is Exactness.EXACT]
            for r in results:
                self.assertIsInstance(r, linalg.Unique)
                self.assertEqual(tuple(r.solution), tuple(results[0].solution))
                self.assertTrue(B.check_solution(problem, lam, r))
            self.assertEqual(tuple(results[0].solution), tuple(problem.ridge(lam).beta))
            wrong = linalg.Unique(tuple(v + 1 for v in results[0].solution), results[0].prime)
            self.assertFalse(B.check_solution(problem, lam, wrong))

    @unittest.skipUnless(NUMPY, "numpy not installed")
    def test_certified_bound_covers_the_true_error(self):
        answered = 0
        for coll in (0, 10 ** 3, 10 ** 6, 10 ** 9):
            problem = B.problem_from_rows(bench.design_rows(60, 4, coll, 0))
            lam = F(1, 10)
            exact = B.solve_reference(problem, lam).solution
            try:
                model = B.solve_float64_certified(problem, lam)
            except B.FloatFailure:              # no candidate, so no certificate; never a false one
                self.assertGreaterEqual(coll, 10 ** 9)
                continue
            answered += 1
            true = B.solution_error_squared(model.beta, exact)
            self.assertLessEqual(true, model.result.error_bound_squared)
            self.assertTrue(model.verify())
            self.assertEqual(true, B.solution_error_squared(B.solve_float64(problem, lam), exact))
        self.assertGreaterEqual(answered, 3)

    @unittest.skipUnless(NUMPY, "numpy not installed")
    def test_float_error_grows_with_conditioning_and_exact_error_does_not(self):
        errors = []
        for coll in (0, 10 ** 6):
            problem = B.problem_from_rows(bench.design_rows(60, 4, coll, 0))
            exact = B.solve_reference(problem, F(0)).solution
            self.assertEqual(problem.gradient(list(exact)), [0] * 4)          # exactly stationary
            errors.append(B.solution_error_squared(B.solve_float64(problem, F(0)), exact))
        self.assertGreater(errors[1], errors[0] * 10 ** 6)

    @unittest.skipUnless(NUMPY, "numpy not installed")
    def test_a_float_failure_is_reported_where_the_exact_answer_exists(self):
        problem = B.problem_from_rows(bench.design_rows(30, 3, 10 ** 12, 0))
        exact = B.solve_reference(problem, F(0))
        self.assertIsInstance(exact, linalg.Unique)                           # the system is non-singular
        self.assertTrue(B.check_solution(problem, F(0), exact))
        try:
            approx = B.solve_float64(problem, F(0))
        except B.FloatFailure:
            approx = None                                                     # numpy saw a singular matrix
        if approx is not None:                                                # or it answered, badly
            self.assertGreater(B.solution_error_squared(approx, exact.solution), F(1, 10 ** 6))
        records = bench.run_solve([(30, 3, 10 ** 12, 0, "0")], 1)
        self.assertEqual([r["backend"] for r in records if r["exactness"] == "exact"],
                         ["reference", "dixon", "multimodular"])
        self.assertEqual(len([r for r in records if r["exactness"] == "approximate"]), 1)

    def test_no_certificate_without_a_penalty(self):
        problem = B.problem_from_rows(bench.design_rows(30, 3, 0, 0))
        with self.assertRaises(Exception):
            problem.certify_ridge(0, [0, 0, 0])


class InputDomains(unittest.TestCase):
    """Issue 23: rows are validated before a backend transposes or casts
    them. The refusals do not need the native kernels: they happen first."""

    EXACT = (B.accumulate_reference, B.accumulate_block, B.accumulate_native,
             B.accumulate_native_strict)
    NATIVE_PATHS = (B.accumulate_native, B.accumulate_native_strict)

    def test_ragged_rows_are_refused_by_every_backend(self):
        # the example of the issue: zip(*rows) used to drop the 5 silently
        for rows in ([[1, 2], [3, 4, 5]], [[1, 2, 3], [4, 5]], [[1], []], [[1, 2], [3, 4], [5]]):
            for run in self.EXACT:
                with self.assertRaises(DimensionError, msg=run.__name__):
                    run(rows)
                with self.assertRaises(DimensionError, msg=run.__name__):
                    run(iter(rows))

    def test_empty_blocks_are_refused_by_every_backend(self):
        for rows in ([], [[]], [[], []], iter([])):
            for run in self.EXACT:
                with self.assertRaises(DimensionError, msg=run.__name__):
                    run(rows)

    def test_the_native_backends_take_integers_only(self):
        blocks = {
            "fractional float": [[1.5, 2], [3, 4]],              # a cast would make it 1
            "integral float": [[1.0, 2], [3, 4]],
            "bool": [[True, 2], [3, 4]],                         # a cast would make it 1
            "fraction": [[F(1, 2), 2], [3, 4]],
            "integral fraction": [[F(4, 2), 2], [3, 4]],
            "decimal string": [["1.5", 2], [3, 4]],
            "none": [[None, 2], [3, 4]],
            "late in the block": [[1, 2], [3, 4], [5, 6.5]],
        }
        for name, rows in blocks.items():
            for run in self.NATIVE_PATHS:
                with self.assertRaises(StrictTypeError, msg=f"{name}: {run.__name__}"):
                    run(rows)

    def test_the_strict_kernel_checks_the_int64_range_before_casting(self):
        for value in (1 << 63, -(1 << 63) - 1, 1 << 64, 10 ** 30):
            with self.assertRaises(OverflowError):
                B.accumulate_native_strict([[1, 2], [value, 4]])
        self.assertEqual((B.INT64_MIN, B.INT64_MAX), (-(1 << 63), (1 << 63) - 1))

    def test_the_exact_python_backends_take_rationals_and_refuse_floats(self):
        rows = [[F(1, 2), 2], ["0.25", 4], [3, F(-7, 3)]]
        g = B.accumulate_reference(rows)
        self.assertEqual(g, B.accumulate_block(rows))
        self.assertEqual(g.sums, (F(15, 4), F(11, 3)))
        for bad in ([[1.5, 2], [3, 4]], [[True, 2], [3, 4]]):
            for run in (B.accumulate_reference, B.accumulate_block):
                with self.assertRaises(StrictTypeError):
                    run(bad)

    def test_iterators_are_read_once(self):
        rows = [(1, 2), (3, 4), (5, 6)]
        self.assertEqual(B.accumulate_reference(iter(rows)), Gram.of(rows))
        self.assertEqual(B.accumulate_block(r for r in rows), Gram.of(rows))

    @unittest.skipUnless(NATIVE and NUMPY, "native kernels not built")
    def test_valid_integer_blocks_reach_the_kernels_unchanged(self):
        np = B.np
        rows = [(1, -2, 3), (4, 5, -6), (B.INT64_MAX, B.INT64_MIN, 0)]
        want = Gram.of(rows)
        self.assertEqual(B.accumulate_native(rows), want)
        self.assertEqual(B.accumulate_native(iter(rows)), want)
        small = [(1, -2, 3), (4, 5, -6)]
        self.assertEqual(B.accumulate_native_strict(small), Gram.of(small))
        numpy_rows = [tuple(np.int64(v) for v in r) for r in small]      # numpy integers are integers
        self.assertEqual(B.accumulate_native(numpy_rows), Gram.of(small))
        self.assertEqual(B.accumulate_native_strict(numpy_rows), Gram.of(small))
        self.assertEqual(B.accumulate_native(np.array(small, dtype=np.int64)), Gram.of(small))
        with self.assertRaises(StrictTypeError):                         # a float array is not
            B.accumulate_native_strict(np.array([[1.5, 2.0]]))
        wide = [(1 << 80, 1), (-(1 << 90), 2)]                           # beyond int64: the wider path
        self.assertEqual(B.accumulate_native(wide), Gram.of(wide))


class Harness(unittest.TestCase):
    PLAN = {"accumulate": [(60, 2, 16), (4, 2, 63), (20, 2, 200)], "merge": [(4, 2, 16)],
            "solve": [(30, 3, 0, 0, "1/10"), (30, 3, 1000, 0, "0"), (10, 2, 0, 6, "1/10")],
            "evidence": [(30, 3, "1/10")]}

    def test_data_is_reproducible(self):
        self.assertEqual(bench.integer_rows(20, 3, 40), bench.integer_rows(20, 3, 40))
        self.assertNotEqual(bench.integer_rows(20, 3, 40), bench.integer_rows(20, 3, 41))
        self.assertEqual(bench.design_rows(10, 3, 5, 8), bench.design_rows(10, 3, 5, 8))
        self.assertTrue(all(abs(v) < 1 << 39 for r in bench.integer_rows(50, 3, 40) for v in r))
        self.assertTrue(all(isinstance(v, F) for v in bench.design_rows(5, 2, 0, 8)[0]))

    def test_records_carry_distributions_checks_and_kinds(self):
        records = bench.run(self.PLAN, repeats=2)
        self.assertEqual({r["task"] for r in records},
                         {"accumulate", "merge", "solve"} | ({"evidence"} if NUMPY else set()))
        paths = [r for r in records if r["task"] == "evidence"]
        self.assertEqual([r["path"] for r in paths],
                         ["evidence held", "validity decided first",
                          "independent check of the result"] if NUMPY else [])
        for r in records:
            if "skipped" in r or r["task"] == "evidence":
                continue
            self.assertEqual(len(r["samples_ms"]), 2)
            self.assertLessEqual(r["fastest_ms"], r["median_ms"])
            self.assertLessEqual(r["median_ms"], r["slowest_ms"])
            self.assertGreaterEqual(r["peak_kib"], 0)
            if r["exactness"] == "exact":
                self.assertTrue(r["equals_reference"])
                self.assertGreater(r["result_bits"], 0)
            elif r["exactness"] == "certified":
                self.assertLessEqual(r["true_error"], r["error_bound"])
            else:
                self.assertTrue("relative_error" in r or "true_error" in r)
        solves = [r for r in records if r["task"] == "solve" and r["exactness"] == "exact"]
        self.assertTrue(all("check_median_ms" in r for r in solves))
        self.assertFalse([r for r in records if r["exactness"] == "certified" and r["lam"] == "0"])
        if NATIVE:
            notes = {r["input_bits"]: r["kernel_alone"] for r in records if r.get("backend") == "native"}
            self.assertEqual(notes[16], "fits")
            self.assertEqual(notes[200], "overflow detected; fell back")
        # the groups are reported separately
        titles = [t for t, _, _ in bench.tables(records)]
        self.assertEqual(titles, ["Exact results", "Certified results", "Approximate results",
                                  "Ridge error bound: what evidence saves"])
        groups = dict((t, rows) for t, _, rows in bench.tables(records))
        self.assertTrue(all(row[2] not in ("float64", "float64-certified") for row in groups["Exact results"]))
        out = io.StringIO()
        bench.report(records, bench.environment(), 2, out)
        self.assertIn("seed", out.getvalue())
        self.assertIn("| Task |", bench.markdown(records, bench.environment(), 2))

    def test_a_wrong_backend_stops_the_run(self):
        saved = B.accumulate_block
        broken = B.Backend("broken", "accumulate", Exactness.EXACT,
                           lambda rows: Gram.of(rows[:-1]))
        original = B.backends
        B.backends = lambda task=None: original(task)[:1] + [broken] if task == "accumulate" else original(task)
        try:
            with self.assertRaises(bench.CheckFailed):
                bench.run_accumulate([(10, 2, 8)], 1)
        finally:
            B.backends = original
        self.assertIs(B.accumulate_block, saved)

    def test_command_line_writes_json_with_the_environment(self):
        saved = bench.QUICK
        bench.QUICK = {"accumulate": [(10, 2, 8)], "merge": [(2, 2, 8)], "solve": [(10, 2, 0, 0, "1/10")],
                       "evidence": [(10, 2, "1/10")]}
        folder = tempfile.mkdtemp()
        try:
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                bench.main(["--quick", "--repeats", "1", "--json", os.path.join(folder, "r.json"),
                            "--markdown", os.path.join(folder, "r.md")])
            with open(os.path.join(folder, "r.json"), encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["environment"]["seed"], bench.SEED)
            self.assertIn("python", data["environment"])
            self.assertTrue(data["records"])
            self.assertTrue(os.path.getsize(os.path.join(folder, "r.md")) > 0)
        finally:
            bench.QUICK = saved
            for name in os.listdir(folder):
                os.remove(os.path.join(folder, name))
            os.rmdir(folder)


if __name__ == "__main__":
    unittest.main()
