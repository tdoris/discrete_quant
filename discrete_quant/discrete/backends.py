"""Execution backends for compiled statistics and linear solves.

The foundation (``dcm``) defines what the answer is. This module lists the
ways of computing it that the repository has, and says for each one what
kind of answer comes back:

    EXACT        the answer itself, as integers and rationals
    CERTIFIED    a floating-point answer with a proven bound on its error
    APPROXIMATE  a floating-point answer with no guarantee; its error is
                 measured here against the exact answer, never assumed

Two tasks are covered.

Accumulation: the count, column sums and cross-products of integer rows.

    reference        dcm ``Gram.add``, one row at a time, Python ints
    block            dcm ``Gram.of``, column sums and products, Python ints
    native           C++ kernel: int64 inputs, 128-bit sums, every addition
                     overflow checked; on overflow, or for inputs beyond
                     int64, it falls back to GMP when built and to the
                     Python core otherwise, so the result is always exact
    float64          numpy ``X.T @ X`` in float64 (APPROXIMATE)

Solving a ridge or least-squares system (G + lam I) b = h:

    reference        dcm ``linalg.solve``, fraction-free elimination
    dixon            dcm ``modsolve.solve_dixon``, p-adic lifting
    multimodular     dcm ``modsolve.solve_multimodular``, CRT over primes
    float64-certified numpy solves, then ``QuadraticProblem.certify_ridge``
                     bounds the error exactly (CERTIFIED; needs lam > 0)
    float64          numpy ``linalg.solve`` (APPROXIMATE)

The native kernels and numpy are optional; ``available`` says whether a
backend can run here. Every exact backend returns the same object as the
reference, which the tests and the benchmark both check.

Input domains. Every accumulation backend takes a non-empty block of rows
of one length, and refuses an empty or ragged block with
``DimensionError`` before doing anything else. The exact backends truncate
and coerce nothing on the way in:

    reference, block   ints and exact rationals (``Fraction``, decimal
                       strings), as ``Gram`` accepts them; floats and
                       bools are refused
    native             ints only (Python or numpy integers) of any size;
                       floats, bools and ``Fraction`` values, integral or
                       not, are refused with ``StrictTypeError``
    native strict      ints only, each within int64; a wider one raises
                       ``OverflowError``, as does a sum that overflows
    float64            whatever numpy converts to float64: ints and floats,
                       and also bools, numeric strings and ``Fraction``
                       values, each rounded to a float. It is approximate
                       by declaration and makes no claim about its inputs.

The native backends are integer-only on purpose. A block with rational
values goes to ``reference`` or ``block``; there is no silent fallback
from one input domain to another.
"""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from ..dcm.certify import LinearSystem, verify
from ..dcm.core import DimensionError, StrictTypeError
from ..dcm.learn import linear
from ..dcm.learn.quadratic import QuadraticProblem
from ..dcm.operators import linalg, modsolve
from ..dcm.stats.sufficient import Gram

try:
    import numpy as np
except ImportError:
    np = None


class Exactness(Enum):
    EXACT = "exact"
    CERTIFIED = "certified"
    APPROXIMATE = "approximate"


@dataclass(frozen=True)
class Backend:
    name: str
    task: str                 # "accumulate" or "solve"
    exactness: Exactness
    run: object               # the callable
    available: bool = True
    note: str = ""


# ---- accumulation -----------------------------------------------------------


INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1


def _block(rows):
    """The rows as a non-empty list of tuples of one positive length.
    Read once, so an iterator is accepted; an empty or ragged block is a
    ``DimensionError`` here, before any backend can transpose or cast it."""
    rows = [tuple(r) for r in rows]
    if not rows:
        raise DimensionError("no rows")
    k = len(rows[0])
    if k == 0:
        raise DimensionError("rows have no columns")
    for i, r in enumerate(rows):
        if len(r) != k:
            raise DimensionError(f"row {i} has {len(r)} columns, the first has {k}")
    return rows


def _integer_block(rows, int64=False):
    """``_block`` restricted to integers: Python ints and numpy integers,
    returned as Python ints. A float, a bool or a ``Fraction`` (even an
    integral one) is a ``StrictTypeError``: the native kernels would
    otherwise receive a truncated or coerced value. With ``int64`` a value
    outside the int64 range is an ``OverflowError``."""
    out = []
    for i, r in enumerate(_block(rows)):
        row = []
        for v in r:
            if type(v) is not int:
                if np is not None and isinstance(v, np.integer):
                    v = int(v)
                else:
                    raise StrictTypeError(f"row {i}: the native backends take integers, got "
                                          f"{type(v).__name__} {v!r}")
            if int64 and not INT64_MIN <= v <= INT64_MAX:
                raise OverflowError(f"row {i}: {v} does not fit in int64")
            row.append(v)
        out.append(tuple(row))
    return out


def accumulate_reference(rows):
    rows = _block(rows)
    g = Gram(len(rows[0]))
    for r in rows:
        g.add(r)
    return g


def accumulate_block(rows):
    return Gram.of(_block(rows))


def _native_available():
    try:
        from . import native
        return bool(native.AVAILABLE)
    except ImportError:
        return False


def accumulate_native(rows):
    """The native kernel with its fallbacks (``native.auto.gram``). Exact
    for every block of integers: what does not fit the kernel goes to a
    wider path. Integers only; see "Input domains" above."""
    rows = _integer_block(rows)                  # before anything is transposed
    from .native import auto
    return auto.gram([list(c) for c in zip(*rows)]).to_gram()     # rectangular: zip drops nothing


def accumulate_native_strict(rows):
    """The 128-bit kernel alone. Raises ``OverflowError`` instead of
    falling back, which is what shows where its range ends: for an input
    outside int64, checked here before the cast, and for a sum that
    overflows, checked by the kernel. Integers only."""
    rows = _integer_block(rows, int64=True)      # before anything is cast
    from . import native
    return native.gram(np.array(rows, dtype=np.int64).T.copy()).to_gram()


def accumulate_float64(rows):
    """(n, sums, cross) as floats. Raises ``OverflowError`` for integers too
    large for a float64."""
    rows = _block(rows)
    x = np.array(rows, dtype=np.float64)
    return len(rows), x.sum(axis=0), x.T @ x


def accumulation_error(result, exact):
    """Largest relative error of a float accumulation against the exact
    ``Gram`` (absolute where the exact entry is zero)."""
    _, sums, cross = result
    worst = 0.0
    pairs = list(zip(sums.tolist(), exact.sums)) + [
        (cross[i][j].item(), exact.cross[i][j]) for i in range(exact.k) for j in range(exact.k)]
    for approx, true in pairs:
        diff = abs(Fraction(approx) - true)
        worst = max(worst, float(diff / abs(true)) if true else float(diff))
    return worst


# ---- solving ----------------------------------------------------------------


def _system(problem, lam):
    return linear.ridge_system(problem.g, problem.h, lam)


def solve_reference(problem, lam):
    a, rhs = _system(problem, lam)
    return linalg.solve(a, rhs)


def _integer_system(problem, lam):
    """The same system with each equation scaled to integers, which is the
    form the modular solvers take. The solution is unchanged."""
    a, rhs = _system(problem, lam)
    rows = linalg.integerise([row + [b] for row, b in zip(a, rhs)])[0]
    return [row[:-1] for row in rows], [row[-1] for row in rows]


def solve_dixon(problem, lam):
    return modsolve.solve_dixon(*_integer_system(problem, lam))


def solve_multimodular(problem, lam):
    return modsolve.solve_multimodular(*_integer_system(problem, lam))


class FloatFailure(ArithmeticError):
    """The float64 solver gave no answer: it found the rounded matrix
    singular, or an entry does not fit a float64. The exact system may
    still have a unique solution."""


def _float_solve(problem, lam):
    a, rhs = _system(problem, lam)
    try:
        fa = np.array([[float(v) for v in row] for row in a])
        fb = np.array([float(v) for v in rhs])
        out = np.linalg.solve(fa, fb).tolist()
    except OverflowError as exc:
        raise FloatFailure("an entry is too large for a float64") from exc
    except np.linalg.LinAlgError as exc:
        raise FloatFailure("float64 elimination found the matrix singular") from exc
    if any(v != v or v in (float("inf"), float("-inf")) for v in out):
        raise FloatFailure("float64 elimination produced a non-finite value")
    return out


def solve_float64(problem, lam):
    return _float_solve(problem, lam)


def solve_float64_certified(problem, lam):
    """A float candidate with its exact error bound: a ``Model`` whose
    result is a ``CertifiedCandidate``. Needs lam > 0."""
    return problem.certify_ridge(lam, _float_solve(problem, lam))


def solution_error_squared(candidate, exact):
    """Exact squared distance of a float candidate from the exact solution."""
    return sum(((Fraction(c) - e) ** 2 for c, e in zip(candidate, exact)), Fraction(0))


def check_solution(problem, lam, result):
    """Independent check of an exact solve against the actual system."""
    a, rhs = _system(problem, lam)
    return bool(verify(LinearSystem(tuple(map(tuple, a)), tuple(rhs)), result))


# ---- registry ---------------------------------------------------------------


def backends(task=None):
    have_np, have_native = np is not None, _native_available()
    out = [
        Backend("reference", "accumulate", Exactness.EXACT, accumulate_reference),
        Backend("block", "accumulate", Exactness.EXACT, accumulate_block),
        Backend("native", "accumulate", Exactness.EXACT, accumulate_native, have_native,
                "int64 inputs, 128-bit checked sums; falls back when they do not fit"),
        Backend("float64", "accumulate", Exactness.APPROXIMATE, accumulate_float64, have_np),
        Backend("reference", "solve", Exactness.EXACT, solve_reference),
        Backend("dixon", "solve", Exactness.EXACT, solve_dixon),
        Backend("multimodular", "solve", Exactness.EXACT, solve_multimodular),
        Backend("float64-certified", "solve", Exactness.CERTIFIED, solve_float64_certified, have_np,
                "needs lam > 0"),
        Backend("float64", "solve", Exactness.APPROXIMATE, solve_float64, have_np),
    ]
    return [b for b in out if task is None or b.task == task]


def problem_from_rows(rows):
    """The regression of the last column on the others, without an
    intercept, compiled from integer or rational rows."""
    k = len(rows[0])
    return QuadraticProblem.from_gram(Gram.of(rows), k - 1, range(k - 1), intercept=False)


__all__ = ["Backend", "Exactness", "FloatFailure", "accumulate_block", "accumulate_float64",
           "accumulate_native", "accumulate_native_strict", "accumulate_reference",
           "accumulation_error", "backends", "check_solution", "problem_from_rows",
           "solution_error_squared", "solve_dixon", "solve_float64", "solve_float64_certified",
           "solve_multimodular", "solve_reference"]
