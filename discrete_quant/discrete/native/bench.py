"""Compare the exact PSD test and big-integer pair moments across
implementations on the real panel: Python core, C++ with GMP, and C++
multi-modular.

    discrete_quant/discrete/.venv/bin/python -m discrete_quant.discrete.native.bench [data_dir] [--python-large]

Every implementation must return the identical result; the script asserts it.
``--python-large`` also times the Python core on the whole-panel matrix
(about 45 minutes); without it that row quotes no Python time.
"""

import random
import sys
import time

from ..moments import Moments
from ..realdata import aligned_universe
from ..real_risk import CORE
from ..returns import common_denominator, quantise_return
from ..risk import GramAccumulator, psd_check
from . import gram
from . import psd as P

S8 = 10**8


def timed(f):
    t0 = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t0


def compare(label, k, threads, run_python=True):
    info = {}
    (g1, t_g1) = timed(lambda: P.psd_check_gmp(k, threads=1))
    (gn, t_gn) = timed(lambda: P.psd_check_gmp(k, threads=threads))
    (m1, t_m1) = timed(lambda: P.psd_check_modular(k, threads=1)) if len(k) <= 200 else (None, None)
    (mn, t_mn) = timed(lambda: P.psd_check_modular(k, threads=threads, details=info))
    if run_python:
        (py, t_py) = timed(lambda: psd_check(k))
        assert py == g1, (py, g1)
    else:
        t_py = None
    assert g1 == gn == mn and (m1 is None or m1 == mn), (g1, gn, m1, mn)
    bits = max(abs(x).bit_length() for row in k for x in row)
    fmt = lambda t: f"{t:>9.2f}s" if t is not None else f"{'-':>10}"
    print(f"   {label:<34}{len(k):>5}{bits:>8,}{info['primes']:>8,}  rank {mn.rank:<4}"
          f"{fmt(t_py)}{fmt(t_g1)}{fmt(t_gn)}{fmt(t_m1)}{fmt(t_mn)}", flush=True)
    return t_py, t_g1, t_gn, t_m1, t_mn


def main(argv):
    python_large = "--python-large" in argv
    args = [a for a in argv if not a.startswith("--")]
    data_dir = args[0] if args else "discrete_quant/discrete/data_sp500"
    series, dates, *_ = aligned_universe(data_dir)
    tickers = sorted(series)
    threads = P.default_threads()
    quant = [[quantise_return(g - 1, S8).value for g in series[t].gross] for t in tickers]
    print("EXACT PSD TEST: PYTHON CORE, C++ GMP, C++ MULTI-MODULAR")
    print(f"   panel of {len(tickers)} instruments, {len(dates) - 1} days; {threads} threads available; "
          f"all implementations return identical results (asserted)")
    print(f"   {'matrix':<34}{'size':>5}{'bits':>8}{'primes':>8}  {'':<9}"
          f"{'python':>10}{'gmp x1':>10}{f'gmp x{threads}':>10}{'modular x1':>10}{f'mod x{threads}':>10}")
    for m in (60, 150):
        compare(f"first {m} names, S=1e8", gram(quant[:m]).K(), threads)
    compare("first 150 names, 100-day window", gram([q[:100] for q in quant[:150]]).K(), threads)
    core = [f"{s} US Equity" for s in CORE if f"{s} US Equity" in series]
    ints = [common_denominator([g - 1 for g in series[t].gross])[0] for t in core]
    compare(f"{len(core)} large caps, exact rationals", GramAccumulator.from_columns(ints).K(), threads)
    k_all = gram(quant, threads).K()
    compare(f"all {len(tickers)} names, S=1e8", k_all, threads, run_python=python_large)
    compare(f"all {len(tickers)} names, 250-day window", gram([q[:250] for q in quant], threads).K(),
            threads, run_python=python_large)
    if not python_large:
        print(f"   (the Python core took 2,597s on the all-names S=1e8 matrix in the risk study)")

    print("\nEXACT RATIONAL PAIR MOMENTS (returns on a common denominator per instrument)")
    rng = random.Random(1)
    idx = list(range(len(tickers)))
    pairs = [tuple(rng.sample(idx, 2)) for _ in range(5000)]
    used = sorted({i for p in pairs for i in p})
    cols, bits = {}, 0
    for i in used:
        cols[i] = common_denominator([g - 1 for g in series[tickers[i]].gross])[0]
        bits = max(bits, max(abs(v).bit_length() for v in cols[i]))
    order = {i: n for n, i in enumerate(used)}
    packed = [cols[i] for i in used]
    local = [(order[a], order[b]) for a, b in pairs]
    sample = 200
    py, t_py = timed(lambda: [Moments.from_pairs(cols[a], cols[b]) for a, b in pairs[:sample]])
    g1, t_g1 = timed(lambda: P.pair_moments_big(packed, local[:sample], threads=1))
    gn, t_gn = timed(lambda: P.pair_moments_big(packed, local, threads=threads))
    assert py == g1 == gn[:sample]
    scale = len(pairs) / sample
    print(f"   {len(pairs)} pairs x {len(dates) - 1} days, integers up to {bits:,} bits")
    print(f"   python {t_py * scale:.1f}s (extrapolated from {sample} pairs), gmp x1 {t_g1 * scale:.1f}s "
          f"(extrapolated), gmp x{threads} {t_gn:.2f}s (all pairs, including packing)")


if __name__ == "__main__":
    main(sys.argv[1:])
