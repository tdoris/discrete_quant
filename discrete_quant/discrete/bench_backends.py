"""Benchmarks of the execution backends, with correctness checks.

    python -m discrete_quant.discrete.bench_backends [--quick] [--repeats N]
                                                     [--json FILE] [--markdown FILE]

Tasks: accumulating a Gram, merging Grams, solving ridge and least-squares
systems, and checking the solution certificates. Varied: sample count,
dimension, integer bit width, conditioning of the design, and the size of
rational denominators. The backends are those of ``discrete.backends``.

For every case the data comes from a fixed seed, every exact backend must
return the same object as the reference before anything is reported, a
certified result must have a bound that covers its true error, and an
approximate result has its error measured against the exact one. A failed
check stops the run.

Each timing is repeated ``--repeats`` times and reported as fastest, median
and slowest; all samples go to the JSON file. Peak memory is taken from one
further run under ``tracemalloc``, which is not timed. Results are reported
in three groups, exact, certified and approximate, and are not ranked
against each other across groups: they are answers of different kinds.

The numbers describe one machine and one interpreter. The header records
both. The data, the equality checks and the bit widths reproduce exactly
from the seed; the times do not.
"""

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from fractions import Fraction

from ..dcm.learn.quadratic import QuadraticProblem
from ..dcm.operators import linalg
from ..dcm.stats.sufficient import Gram
from . import backends as B
from .backends import Exactness

SEED = 20261218


# ---- data -------------------------------------------------------------------


def integer_rows(n, k, bits, tag=""):
    rng = random.Random(f"{SEED}:{n}:{k}:{bits}:{tag}")
    hi = (1 << (bits - 1)) - 1
    return [tuple(rng.randint(-hi, hi) for _ in range(k)) for _ in range(n)]


def design_rows(n, p, collinearity, denominator_bits):
    """n rows of p regressors and a response. With ``collinearity`` M > 0
    every regressor after the first is M times the first plus a small
    independent term, so the condition number of X^t X grows like M^2.
    With ``denominator_bits`` d > 0 each value is divided by a random
    integer of d bits, which makes the statistics rational."""
    rng = random.Random(f"{SEED}:design:{n}:{p}:{collinearity}:{denominator_bits}")
    rows = []
    for _ in range(n):
        x0 = rng.randint(-1000, 1000)
        xs = [x0] + [(collinearity * x0 if collinearity else 0) + rng.randint(-1000, 1000)
                     for _ in range(p - 1)]
        y = sum(xs) + rng.randint(-1000, 1000)
        row = xs + [y]
        if denominator_bits:
            row = [Fraction(v, rng.randint(1 << (denominator_bits - 1), (1 << denominator_bits) - 1))
                   for v in row]
        rows.append(tuple(row))
    return rows


# ---- measurement ------------------------------------------------------------


def timed(fn, repeats):
    samples, result = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - t) * 1e3)
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1] / 1024
    tracemalloc.stop()
    return result, samples, peak


def record(task, case, backend, samples, peak, **extra):
    out = {"task": task, **case, "backend": backend.name, "exactness": backend.exactness.value,
           "samples_ms": samples, "fastest_ms": min(samples), "median_ms": statistics.median(samples),
           "slowest_ms": max(samples), "peak_kib": peak}
    out.update(extra)
    return out


def bits_of(values):
    return max((max(abs(v.numerator).bit_length(), v.denominator.bit_length()) for v in values),
               default=0)


class CheckFailed(AssertionError):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


# ---- tasks ------------------------------------------------------------------


def run_accumulate(cases, repeats):
    out = []
    for n, k, bits in cases:
        rows = integer_rows(n, k, bits)
        case = {"n": n, "k": k, "input_bits": bits}
        reference = None
        for backend in B.backends("accumulate"):
            if not backend.available:
                continue
            if backend.exactness is Exactness.APPROXIMATE:
                try:
                    result, samples, peak = timed(lambda: backend.run(rows), repeats)
                except OverflowError:
                    out.append(dict(task="accumulate", **case, backend=backend.name,
                                    exactness=backend.exactness.value,
                                    skipped="inputs are too large for a float64"))
                    continue
                out.append(record("accumulate", case, backend, samples, peak,
                                  relative_error=B.accumulation_error(result, reference)))
                continue
            result, samples, peak = timed(lambda: backend.run(rows), repeats)
            if reference is None:
                reference = result
            require(result == reference, f"{backend.name} differs from the reference at {case}")
            out.append(record("accumulate", case, backend, samples, peak, result_bits=result.bits(),
                              equals_reference=True))
        if B._native_available():                 # where the bounded kernel's range ends
            try:
                B.accumulate_native_strict(rows)
                fits = True
            except OverflowError:
                fits = False
            for r in out:
                if r["task"] == "accumulate" and r["backend"] == "native" and \
                        (r["n"], r["k"], r["input_bits"]) == (n, k, bits):
                    r["kernel_alone"] = "fits" if fits else "overflow detected; fell back"
    return out


def run_merge(cases, repeats):
    out = []
    for blocks, k, bits in cases:
        parts = [Gram.of(integer_rows(50, k, bits, f"merge{i}")) for i in range(blocks)]
        case = {"blocks": blocks, "k": k, "input_bits": bits}

        def forward():
            total = parts[0]
            for g in parts[1:]:
                total = total + g
            return total

        result, samples, peak = timed(forward, repeats)
        backward = parts[-1]
        for g in reversed(parts[:-1]):
            backward = g + backward
        require(result == backward, f"merge order changed the result at {case}")
        whole = Gram.of([r for i in range(blocks) for r in integer_rows(50, k, bits, f"merge{i}")])
        require(result == whole, f"merged blocks differ from the whole at {case}")
        out.append(record("merge", case, B.backends("accumulate")[1], samples, peak,
                          result_bits=result.bits(), equals_reference=True))
    return out


def run_solve(cases, repeats):
    out = []
    for n, p, collinearity, den_bits, lam in cases:
        problem = B.problem_from_rows(design_rows(n, p, collinearity, den_bits))
        lam_q = Fraction(lam)
        case = {"n": n, "p": p, "collinearity": collinearity, "denominator_bits": den_bits,
                "lam": str(lam_q)}
        reference = None
        for backend in B.backends("solve"):
            if not backend.available:
                continue
            if backend.exactness is Exactness.CERTIFIED and lam_q <= 0:
                continue
            try:
                result, samples, peak = timed(lambda: backend.run(problem, lam_q), repeats)
            except B.FloatFailure as exc:        # a result in its own right: reported, not hidden
                out.append(dict(task="solve", **case, backend=backend.name,
                                exactness=backend.exactness.value, skipped=f"no answer: {exc}"))
                continue
            if backend.exactness is Exactness.EXACT:
                require(isinstance(result, linalg.Unique), f"{backend.name}: no unique solution at {case}")
                if reference is None:
                    reference = result
                require(tuple(result.solution) == tuple(reference.solution),
                        f"{backend.name} differs from the reference at {case}")
                check, check_samples, _ = timed(lambda: B.check_solution(problem, lam_q, result), repeats)
                require(check, f"{backend.name}: certificate rejected at {case}")
                out.append(record("solve", case, backend, samples, peak,
                                  result_bits=bits_of(result.solution), equals_reference=True,
                                  check_median_ms=statistics.median(check_samples),
                                  check_samples_ms=check_samples))
            elif backend.exactness is Exactness.CERTIFIED:
                true = B.solution_error_squared(result.beta, reference.solution)
                bound = result.result.error_bound_squared
                require(true <= bound, f"certified bound below the true error at {case}")
                require(result.verify(), f"certified result failed verification at {case}")
                out.append(record("solve", case, backend, samples, peak,
                                  error_bound=float(bound) ** 0.5, true_error=float(true) ** 0.5,
                                  bound_holds=True))
            else:
                true = B.solution_error_squared(result, reference.solution)
                scale = sum((v * v for v in reference.solution), Fraction(0))
                out.append(record("solve", case, backend, samples, peak,
                                  true_error=float(true) ** 0.5,
                                  relative_error=float(true / scale) ** 0.5 if scale else None))
    return out


def run_evidence(cases, repeats):
    """What the evidence on a problem saves. One float candidate is given a
    ridge error bound three ways: on a problem whose validity is already
    established (nothing is decided), on the same numbers as bare matrices
    (validity is decided first), and then ``Model.check`` verifies the
    result, relying on no evidence. The bounds must be equal and the check
    must pass. Needs numpy for the candidate."""
    out = []
    for n, p, lam in cases if B.np is not None else []:
        held = B.problem_from_rows(design_rows(n, p, 0, 0))
        bare = QuadraticProblem(held.g, held.h, held.q, held.n, held.terms)
        lam_q = Fraction(lam)
        candidate = B.solve_float64(held, lam_q)
        case = {"n": n, "p": p, "collinearity": 0, "denominator_bits": 0, "lam": str(lam_q)}
        fast, fast_ms, _ = timed(lambda: held.certify_ridge(lam_q, candidate), repeats)
        slow, slow_ms, _ = timed(lambda: bare.certify_ridge(lam_q, candidate), repeats)
        verdict, check_ms, _ = timed(fast.check, repeats)
        require(held.evidence.established and not bare.evidence.established, f"evidence at {case}")
        require(fast.result == slow.result, f"the two routes give different bounds at {case}")
        require(fast.parameters["psd"] == "constructed" and slow.parameters["psd"] == "verified",
                f"the routes were not the ones measured at {case}")
        require(verdict.has("error-bound"), f"the bound failed its check at {case}")
        for path, samples in (("evidence held", fast_ms), ("validity decided first", slow_ms),
                              ("independent check of the result", check_ms)):
            out.append({"task": "evidence", **case, "path": path, "exactness": "certified-path",
                        "samples_ms": samples, "fastest_ms": min(samples),
                        "median_ms": statistics.median(samples), "slowest_ms": max(samples)})
    return out


FULL = {
    "accumulate": [(n, k, 16) for n in (1_000, 10_000, 100_000) for k in (2, 5, 10)]
    + [(10_000, 5, bits) for bits in (32, 62, 256)] + [(4, 2, 63)],
    "merge": [(100, 5, 16), (100, 20, 16), (1_000, 5, 16), (100, 5, 256)],
    "solve": [(200, p, 0, 0, lam) for p in (5, 10, 20, 40) for lam in ("1/10", "0")]
    + [(200, 10, m, 0, "1/10") for m in (10 ** 3, 10 ** 6, 10 ** 9)]
    + [(200, 10, m, 0, "0") for m in (10 ** 3, 10 ** 6)]
    + [(20, 4, 0, d, "1/10") for d in (8, 32, 64)],
    "evidence": [(200, p, "1/10") for p in (5, 10, 20, 40)],
}
QUICK = {
    "accumulate": [(1_000, 3, 16), (500, 2, 256), (4, 2, 63)],
    "merge": [(20, 3, 16)],
    "solve": [(60, 4, 0, 0, "1/10"), (60, 4, 10 ** 6, 0, "1/10"), (60, 4, 0, 16, "0")],
    "evidence": [(60, 4, "1/10")],
}


def run(plan, repeats):
    return (run_accumulate(plan["accumulate"], repeats) + run_merge(plan["merge"], repeats)
            + run_solve(plan["solve"], repeats) + run_evidence(plan["evidence"], repeats))


# ---- reporting --------------------------------------------------------------


def environment():
    env = {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
           "system": platform.system(), "machine": platform.machine(), "cpus": os.cpu_count(),
           "seed": SEED, "numpy": getattr(B.np, "__version__", None),
           "native_kernels": B._native_available()}
    try:
        from .native import auto
        env["native_backend"] = auto.BACKEND
    except ImportError:
        env["native_backend"] = "native kernels not built"
    return env


def _time(r):
    return f"{r['median_ms']:.2f} ({r['fastest_ms']:.2f} to {r['slowest_ms']:.2f})"


def _case(r):
    if r["task"] == "accumulate":
        return f"n={r['n']}, k={r['k']}, {r['input_bits']}-bit"
    if r["task"] == "merge":
        return f"{r['blocks']} blocks, k={r['k']}, {r['input_bits']}-bit"
    cond = f"collinear x{r['collinearity']:.0e}" if r["collinearity"] else "independent"
    den = f", {r['denominator_bits']}-bit denominators" if r["denominator_bits"] else ""
    return f"p={r['p']}, {cond}{den}, lam={r['lam']}"


def tables(records):
    """(title, header, rows) for the three groups and the evidence paths."""
    exact = [r for r in records if r["exactness"] == "exact" and "skipped" not in r]
    certified = [r for r in records if r["exactness"] == "certified" and "skipped" not in r]
    approximate = [r for r in records if r["exactness"] == "approximate"]
    out = [("Exact results", ["Task", "Case", "Backend", "Median ms (range)", "Check ms", "Peak KiB",
                              "Result bits", "Note"],
            [[r["task"], _case(r), r["backend"], _time(r),
              f"{r['check_median_ms']:.2f}" if "check_median_ms" in r else "",
              f"{r['peak_kib']:.0f}", str(r["result_bits"]), r.get("kernel_alone", "")]
             for r in exact]),
           ("Certified results", ["Task", "Case", "Backend", "Median ms (range)", "Proven error bound",
                                  "True error"],
            [[r["task"], _case(r), r["backend"], _time(r), f"{r['error_bound']:.1e}",
              f"{r['true_error']:.1e}"] for r in certified]),
           ("Approximate results", ["Task", "Case", "Backend", "Median ms (range)", "Measured error",
                                    "Relative error"],
            [[r["task"], _case(r), r["backend"], _time(r) if "skipped" not in r else r["skipped"],
              f"{r['true_error']:.1e}" if "true_error" in r else "",
              f"{r['relative_error']:.1e}" if r.get("relative_error") is not None else ""]
             for r in approximate]),
           ("Ridge error bound: what evidence saves", ["Case", "Path", "Median ms (range)"],
            [[_case(r), r["path"], _time(r)] for r in records if r["task"] == "evidence"])]
    return out


def header(env, repeats):
    return (f"Python {env['python']} ({env['implementation']}), numpy {env['numpy']}, "
            f"{env['system']} {env['machine']}, {env['cpus']} CPUs; {env['native_backend']}; "
            f"seed {env['seed']}; {repeats} timed runs per entry")


def report(records, env, repeats, out=None):
    out = sys.stdout if out is None else out
    print(header(env, repeats), file=out)
    for title, head, rows in tables(records):
        print(f"\n{title}", file=out)
        widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)] if rows else []
        for line in [head] + rows:
            print("  ".join(str(x).ljust(w) for x, w in zip(line, widths)), file=out)


def markdown(records, env, repeats):
    lines = [header(env, repeats) + ".", ""]
    for title, head, rows in tables(records):
        lines += [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a few small cases")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", metavar="FILE", help="write every record and sample")
    parser.add_argument("--markdown", metavar="FILE", help="write the tables as Markdown")
    args = parser.parse_args(argv)
    env = environment()
    records = run(QUICK if args.quick else FULL, args.repeats)
    report(records, env, args.repeats)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"environment": env, "repeats": args.repeats, "records": records}, f, indent=1)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(markdown(records, env, args.repeats))
    return records


if __name__ == "__main__":
    main()
