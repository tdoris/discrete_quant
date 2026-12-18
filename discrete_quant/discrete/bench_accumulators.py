"""Cost of accumulating second-moment statistics, by implementation.

    python -m discrete_quant.discrete.bench_accumulators [--quick] [--json FILE]

For each sample count n, dimension k and integer bit width, the same seeded
integer data is accumulated by every implementation:

    Gram.of              foundation, integer block (column sums and products)
    Gram.add             foundation, integer rows one at a time
    Gram.add (Fraction)  foundation, the same integers passed as Fractions,
                         which are recognised as integral and held as ints:
                         the cost of the conversion at the boundary
    GramAccumulator      finance, integer rows one at a time
    Moments              finance, k = 2 only
    native kernel        finance C++ kernel, when built and the data fits

Every result is converted to a foundation ``Gram`` and required to equal
the others before any time is reported. Reported per case: the median and
the fastest of ``--repeats`` timed runs, the peak memory of one further run
under ``tracemalloc`` (which slows that run and is not timed), and the bit
length of the widest integer in the result.

Timings are of this machine and interpreter; the header records both. The
data depends only on the seed, so the bit widths and the equality checks
reproduce exactly and the times reproduce up to machine noise.
"""

import argparse
import json
import platform
import random
import statistics
import sys
import time
import tracemalloc
from fractions import Fraction

from ..dcm.stats.sufficient import Gram
from .moments import Moments
from .risk import GramAccumulator

SEED = 20261218
FULL = [(n, k, bits) for n in (1_000, 10_000, 30_000, 100_000) for k in (2, 5, 10) for bits in (16,)] \
    + [(30_000, 2, bits) for bits in (32, 64, 256)] + [(10_000, 20, 16)]
QUICK = [(1_000, 2, 16), (3_000, 5, 16), (3_000, 2, 256)]


def make_rows(n, k, bits, seed=SEED):
    rng = random.Random(f"{seed}:{n}:{k}:{bits}")
    hi = (1 << (bits - 1)) - 1
    return [tuple(rng.randint(-hi, hi) for _ in range(k)) for _ in range(n)]


def gram_add(rows):
    g = Gram(len(rows[0]))
    for r in rows:
        g.add(r)
    return g


def gram_rational(rows):
    g = Gram(len(rows[0]))
    for r in rows:
        g.add([Fraction(v) for v in r])
    return g


def accumulator(rows):
    return GramAccumulator.from_rows(rows).to_gram()


def moments(rows):
    return Moments.from_pairs([r[0] for r in rows], [r[1] for r in rows]).to_gram()


def native(rows):
    import numpy as np

    from . import native as kernels
    return kernels.gram(np.array(rows, dtype=np.int64).T.copy()).to_gram()


def implementations(k, bits, include_rational):
    out = [("Gram.of", Gram.of), ("Gram.add", gram_add)]
    if include_rational:
        out.append(("Gram.add (Fraction)", gram_rational))
    out.append(("GramAccumulator", accumulator))
    if k == 2:
        out.append(("Moments", moments))
    if bits <= 62:
        try:
            from . import native as kernels
            if kernels.AVAILABLE:
                out.append(("native kernel", native))
        except ImportError:
            pass
    return out


def measure(fn, rows, repeats):
    times, result = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        result = fn(rows)
        times.append(time.perf_counter() - t)
    tracemalloc.start()
    fn(rows)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return result, statistics.median(times), min(times), peak


def run(cases, repeats, rational_limit=30_000):
    records = []
    for n, k, bits in cases:
        rows = make_rows(n, k, bits)
        reference = None
        for name, fn in implementations(k, bits, n * k <= rational_limit * 10):
            try:
                result, median, fastest, peak = measure(fn, rows, repeats)
            except OverflowError:
                continue                      # a bounded kernel refused the data; it is not reported
            if reference is None:
                reference = result
            elif result != reference:
                raise AssertionError(f"{name} disagrees with Gram.of at n={n}, k={k}, bits={bits}")
            records.append({"n": n, "k": k, "input_bits": bits, "implementation": name,
                            "median_ms": median * 1e3, "fastest_ms": fastest * 1e3,
                            "peak_kib": peak / 1024, "result_bits": result.bits()})
    return records


def environment():
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
            "machine": platform.machine(), "system": platform.system(), "seed": SEED}


def report(records, env, repeats):
    print(f"Python {env['python']} ({env['implementation']}), {env['system']} {env['machine']}; "
          f"seed {env['seed']}; median and fastest of {repeats} runs")
    print(f"{'n':>7} {'k':>3} {'bits':>4}  {'implementation':<19} {'median ms':>10} "
          f"{'fastest ms':>10} {'vs Gram.of':>10} {'peak KiB':>9} {'result bits':>11}")
    base = None
    for r in records:
        if r["implementation"] == "Gram.of":
            base = r["median_ms"]
        ratio = r["median_ms"] / base if base else float("nan")
        print(f"{r['n']:>7} {r['k']:>3} {r['input_bits']:>4}  {r['implementation']:<19} "
              f"{r['median_ms']:>10.2f} {r['fastest_ms']:>10.2f} {ratio:>9.1f}x "
              f"{r['peak_kib']:>9.0f} {r['result_bits']:>11}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="three small cases")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", metavar="FILE", help="also write the records and environment")
    args = parser.parse_args(argv)
    env = environment()
    records = run(QUICK if args.quick else FULL, args.repeats)
    report(records, env, args.repeats)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"environment": env, "repeats": args.repeats, "records": records}, f, indent=1)
    return records


if __name__ == "__main__":
    main()
