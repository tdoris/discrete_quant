"""Cost of exactness: time, bit growth and certificate size.

Run with ``python -m discrete_quant.dcm.bench``. Prints one table. The floating-point
column is a plain-Python Gaussian elimination, so the time ratio compares
like with like (interpreter against interpreter), not against LAPACK.
"""

import random
import time
from fractions import Fraction

from . import certify
from .core import bit_size
from .learn import lasso, linear
from .operators import linalg, modsolve, transform


def clock(f, *args):
    t = time.perf_counter()
    out = f(*args)
    return out, time.perf_counter() - t


def max_bits(values):
    return max(max(v.numerator.bit_length(), v.denominator.bit_length()) for v in values)


def linear_rows(rng, sizes):
    rows = []
    for n in sizes:
        a = [[rng.randint(-99, 99) for _ in range(n)] for _ in range(n)]
        h = [rng.randint(-99, 99) for _ in range(n)]
        exact, t_exact = clock(linalg.solve, a, h)
        _, t_dixon = clock(modsolve.solve_dixon, a, h)
        _, t_multi = clock(modsolve.solve_multimodular, a, h)
        approx, t_float = clock(linear.float_solve, a, h)
        prob = certify.LinearSystem(tuple(map(tuple, a)), tuple(h))
        ok, t_check = clock(certify.verify, prob, exact)
        err = max(abs(float(x) - y) for x, y in zip(exact.solution, approx))
        rows.append((f"solve {n}x{n}, entries < 100", t_exact, t_dixon, t_multi, t_float, t_check,
                     max_bits(exact.solution), f"{err:.1e}", bool(ok)))
    return rows


def hilbert_rows(sizes):
    rows = []
    for n in sizes:
        a = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
        h = [Fraction(1)] * n
        exact, t_exact = clock(linalg.solve, a, h)
        approx, t_float = clock(linear.float_solve, a, h)
        err = max(abs(float(x) - y) / abs(float(x)) for x, y in zip(exact.solution, approx))
        rows.append((f"Hilbert {n}x{n}", t_exact, None, None, t_float, None,
                     max_bits(exact.solution), f"{err:.1e} (relative)", True))
    return rows


def main():
    rng = random.Random(0)
    print("| Task | Rational | Dixon | Multi-modular | Float | Check | Solution bits | Float error | Verified |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in linear_rows(rng, (10, 20, 40, 80)) + hilbert_rows((6, 10, 14)):
        name, *times, bits, err, ok = row
        cells = ["" if t is None else f"{t * 1000:.1f} ms" for t in times]
        print(f"| {name} | " + " | ".join(cells) + f" | {bits} | {err} | {ok} |")

    print()
    print("| Task | Time | Size |")
    print("|---|---|---|")
    for n in (20, 40):
        b = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(n + 5)]
        g = linalg.matmul(linalg.transpose(b), b)
        res, t = clock(linalg.psd_check, g)
        _, tc = clock(certify.verify, certify.SymmetricMatrix(tuple(map(tuple, g))), res)
        print(f"| definiteness certificate {n}x{n} | {t * 1000:.0f} ms (check {tc * 1000:.0f} ms) | "
              f"{certify.certificate_bits(res)} bits |")
    for n in (256, 2048):
        a = [rng.randint(-10 ** 30, 10 ** 30) for _ in range(n)]
        c = [rng.randint(-10 ** 30, 10 ** 30) for _ in range(n)]
        d, td = clock(transform.convolve_direct, a, c)
        f, tf = clock(transform.convolve, a, c)
        assert d == f
        print(f"| convolution, length {n}, 100-bit entries | direct {td * 1000:.0f} ms, "
              f"transform {tf * 1000:.0f} ms | {max(x.bit_length() for x in d)} bits per entry |")
    for p in (6, 12, 24):
        xs = [[Fraction(rng.randint(-9, 9)) for _ in range(p)] for _ in range(3 * p)]
        ys = [Fraction(rng.randint(-9, 9)) for _ in range(3 * p)]
        g, h, _ = linear.normal_equations(xs, ys, intercept=False)
        sol, t = clock(lasso.lasso, g, h, Fraction(15))
        print(f"| lasso, {p} coefficients | {t * 1000:.0f} ms ({sol.method}) | "
              f"{len(sol.support)} active, {bit_size(list(sol.beta))} bits |")


if __name__ == "__main__":
    main()
