"""Independent certificate checking.

``verify(problem, candidate)`` decides whether a claimed result is correct
using only the claim and the evidence it carries. The checker shares no code
with the solvers: it uses exact products, comparisons and its own modular
rank routine, so a defect in a solver cannot hide behind the same defect in
its check. Checking is polynomial even where solving was expensive.

What each certificate proves:

==============  ==========================================================
Unique          A x = h, and A has full column rank (rank modulo a prime is
                a lower bound on the rational rank)
AffineFamily    A p = h, A v = 0 for each basis vector, the basis is
                independent, and rank(A) >= n - len(basis)
Inconsistent    y A = 0 and y h != 0
PsdResult       T M T^t is a non-negative diagonal with T unit lower
                triangular; or v^t M v < 0
IntegerSolution A b = d h after A and h are scaled to integers, d > 0, b
                integer, and A has full column rank: b / d is the only
                solution
LpOptimal       primal feasible, dual feasible, equal objectives
LpInfeasible    Farkas vector: y >= 0, y A >= 0, y b < 0
LpUnbounded     a feasible point and an improving ray
==============  ==========================================================

Evidence that a matrix is positive semidefinite
-----------------------------------------------

A symmetric matrix is just numbers; whether it is positive semidefinite is a
fact that has to come from somewhere. ``PsdEvidence`` names where:

    NONE         nothing is established: an arbitrary matrix, statistics
                 read from outside, or the result of removing observations
    CONSTRUCTED  the object was built in this process as a sum of outer
                 products z z^t and changed only by operations that keep
                 such sums positive semidefinite: adding observations,
                 adding two such objects, and congruences B^t M B
    VERIFIED     the definiteness of these very numbers was decided exactly
                 (``psd_decide``) after they took their present values

CONSTRUCTED is provenance, not proof: it holds if the code that built the
object is correct and nothing wrote to its fields from outside. VERIFIED is
a computation on the numbers themselves. An object's evidence is the
weakest of the evidence of what it was made from, so a sum of a verified
and a constructed object is CONSTRUCTED, and anything combined with NONE is
NONE. Evidence never survives a boundary the process does not control:
pickles and deserialised records start at NONE and are verified again.

A verification that stops at a ``Budget`` returns ``ResourceLimit``. That
is not evidence of anything, and the object keeps the evidence it had.
"""

from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction

from ..core import DcmError, Q, is_int
from ..scalar.modular import is_prime


class PsdEvidence(IntEnum):
    """Where the claim "this matrix is positive semidefinite" comes from;
    see the module documentation. Ordered from weakest to strongest."""

    NONE = 0
    CONSTRUCTED = 1
    VERIFIED = 2

    @property
    def established(self):
        return self is not PsdEvidence.NONE

    def meet(self, other):
        """The evidence of an object made from two: the weaker of theirs."""
        return min(self, other)


@dataclass(frozen=True)
class Valid:
    def __bool__(self):
        return True


@dataclass(frozen=True)
class Invalid:
    reason: str

    def __bool__(self):
        return False


@dataclass(frozen=True)
class LinearSystem:
    a: tuple
    h: tuple


@dataclass(frozen=True)
class SymmetricMatrix:
    m: tuple


@dataclass(frozen=True)
class LinearProgram:
    """maximise c.x subject to A x <= b, x >= 0."""

    c: tuple
    a: tuple
    b: tuple


class _Reject(Exception):
    pass


def _need(cond, reason):
    if not cond:
        raise _Reject(reason)


def _mat(rows):
    out = [[Q(x) for x in row] for row in rows]
    _need(all(len(r) == len(out[0]) for r in out) if out else True, "ragged matrix")
    return out


def _vec(xs):
    return [Q(x) for x in xs]


def _dot(u, v):
    _need(len(u) == len(v), "length mismatch")
    return sum((x * y for x, y in zip(u, v)), Fraction(0))


def _apply(a, v):
    return [_dot(row, v) for row in a]


def _left(y, a, cols=None):
    """y^t A. ``cols`` gives the width when A has no rows."""
    _need(len(y) == len(a), "length mismatch")
    if cols is None:
        cols = len(a[0]) if a else 0
    _need(all(len(row) == cols for row in a), "width mismatch")
    return [sum((y[i] * a[i][j] for i in range(len(a))), Fraction(0)) for j in range(cols)]


def _integer_rows(a):
    out = []
    for row in a:
        scale = 1
        for x in row:
            d = x.denominator
            g, t = scale, d
            while t:
                g, t = t, g % t
            scale = scale * d // g
        out.append([int(x * scale) for x in row])
    return out


def _rank_mod(rows, p):
    m = [[x % p for x in row] for row in rows]
    rank = 0
    cols = len(m[0]) if m else 0
    for c in range(cols):
        piv = None
        for i in range(rank, len(m)):
            if m[i][c]:
                piv = i
                break
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        inv = pow(m[rank][c], p - 2, p)
        for i in range(len(m)):
            if i != rank and m[i][c]:
                f = m[i][c] * inv % p
                m[i] = [(x - f * y) % p for x, y in zip(m[i], m[rank])]
        rank += 1
        if rank == len(m):
            break
    return rank


def _prime(p):
    _need(is_int(p) and p >= 2, "certificate modulus must be a prime")
    _need(is_prime(p), "certificate modulus is not prime")
    return p


def _check_unique(problem, cand):
    a, h, x = _mat(problem.a), _vec(problem.h), _vec(cand.solution)
    _need(len(a) == len(h) and len(a) > 0, "right-hand side does not match")
    _need(len(x) == len(a[0]), "solution has the wrong length")
    _need(_apply(a, x) == h, "A x != h")
    cols = len(a[0])
    _need(_rank_mod(_integer_rows(a), _prime(cand.prime)) == cols,
          "matrix does not have full column rank modulo the prime")


def _check_affine(problem, cand):
    a, h = _mat(problem.a), _vec(problem.h)
    p = _vec(cand.particular)
    _need(_apply(a, p) == h, "A p != h")
    basis = [_vec(v) for v in cand.basis]
    _need(basis, "an affine family needs at least one direction")
    for v in basis:
        _need(all(x == 0 for x in _apply(a, v)), "a basis vector is not in the null space")
    cols = len(a[0])
    prime = _prime(cand.prime)
    _need(_rank_mod(_integer_rows(basis), prime) == len(basis), "basis vectors are dependent")
    rank = _rank_mod(_integer_rows(a), prime)
    _need(rank == cand.rank, "claimed rank is not attained modulo the prime")
    _need(rank + len(basis) == cols, "the basis does not span the whole null space")


def _check_integer_solution(problem, cand):
    a, h = _mat(problem.a), _vec(problem.h)
    _need(len(a) == len(h) and len(a) > 0, "right-hand side does not match")
    b, d = list(cand.b), cand.d
    _need(all(is_int(v) for v in b), "the numerators are not integers")
    _need(is_int(d) and d > 0, "the denominator is not a positive integer")
    _need(len(b) == len(a[0]), "solution has the wrong length")
    # each row is scaled to integers, the identity A b = d h is checked there
    for row, rhs in zip(a, h):
        scale = 1
        for v in row + [rhs]:
            scale = scale * v.denominator // _gcd(scale, v.denominator)
        ints = [int(v * scale) for v in row]
        _need(sum(x * y for x, y in zip(ints, b)) == d * int(rhs * scale), "A b != d h")
    _need(_rank_mod(_integer_rows(a), _prime(cand.prime)) == len(a[0]),
          "matrix does not have full column rank modulo the prime")


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def _check_inconsistent(problem, cand):
    a, h, y = _mat(problem.a), _vec(problem.h), _vec(cand.witness)
    _need(all(x == 0 for x in _left(y, a)), "y A != 0")
    _need(_dot(y, h) != 0, "y h == 0")


def _check_psd(problem, cand):
    m = _mat(problem.m)
    n = len(m)
    _need(all(len(r) == n for r in m), "matrix is not square")
    _need(all(m[i][j] == m[j][i] for i in range(n) for j in range(i)), "matrix is not symmetric")
    _need(isinstance(cand.is_psd, bool) and isinstance(cand.is_pd, bool),
          "definiteness flags must be booleans")
    if not cand.is_psd:
        _need(not cand.is_pd, "a matrix that is not semidefinite cannot be definite")
        v = _vec(cand.witness)
        _need(len(v) == n, "witness has the wrong length")
        _need(_dot(v, _apply(m, v)) < 0, "witness does not give a negative value")
        return
    t = _mat(cand.congruence)
    d = _vec(cand.diagonal)
    _need(len(t) == n and len(d) == n, "certificate has the wrong size")
    for i in range(n):
        _need(t[i][i] == 1 and all(t[i][j] == 0 for j in range(i + 1, n)),
              "congruence is not unit lower triangular")
    tm = [_left(row, m) for row in t]                 # T M
    for i in range(n):
        for j in range(n):
            want = d[i] if i == j else 0
            _need(_dot(tm[i], t[j]) == want, "T M T^t is not the claimed diagonal")
    _need(all(x >= 0 for x in d), "diagonal has a negative entry")
    rank = sum(1 for x in d if x > 0)
    _need(cand.rank == rank, "claimed rank does not match the diagonal")
    _need(cand.is_pd == (rank == n), "claimed definiteness does not match the diagonal")


def _lp(problem):
    a, b, c = _mat(problem.a), _vec(problem.b), _vec(problem.c)
    _need(len(a) == len(b), "constraint count mismatch")
    _need(all(len(r) == len(c) for r in a), "variable count mismatch")
    return a, b, c


def _primal_feasible(a, b, x, n):
    _need(len(x) == n, "wrong number of variables")
    _need(all(v >= 0 for v in x), "x has a negative entry")
    _need(all(l <= r for l, r in zip(_apply(a, x), b)), "A x <= b is violated")


def _check_lp_optimal(problem, cand):
    a, b, c = _lp(problem)
    x, y = _vec(cand.x), _vec(cand.dual)
    _primal_feasible(a, b, x, len(c))
    _need(all(v >= 0 for v in y), "dual has a negative entry")
    ya = _left(y, a, len(c))
    _need(len(ya) == len(c), "dual product has the wrong length")
    _need(all(l >= r for l, r in zip(ya, c)), "y A >= c is violated")
    _need(_dot(c, x) == _dot(y, b), "primal and dual objectives differ")
    _need(_dot(c, x) == Q(cand.value), "claimed value is not c.x")


def _check_lp_infeasible(problem, cand):
    a, b, _ = _lp(problem)
    y = _vec(cand.farkas)
    _need(all(v >= 0 for v in y), "Farkas vector has a negative entry")
    _need(all(v >= 0 for v in _left(y, a, len(problem.c))), "y A >= 0 is violated")
    _need(_dot(y, b) < 0, "y b is not negative")


def _check_lp_unbounded(problem, cand):
    a, b, c = _lp(problem)
    x, d = _vec(cand.x), _vec(cand.ray)
    _primal_feasible(a, b, x, len(c))
    _need(len(d) == len(c), "ray has the wrong length")
    _need(all(v >= 0 for v in d), "ray has a negative entry")
    _need(all(v <= 0 for v in _apply(a, d)), "A d <= 0 is violated")
    _need(_dot(c, d) > 0, "ray does not improve the objective")


_CHECKS = {
    "Unique": (LinearSystem, _check_unique),
    "AffineFamily": (LinearSystem, _check_affine),
    "Inconsistent": (LinearSystem, _check_inconsistent),
    "IntegerSolution": (LinearSystem, _check_integer_solution),
    "PsdResult": (SymmetricMatrix, _check_psd),
    "LpOptimal": (LinearProgram, _check_lp_optimal),
    "LpInfeasible": (LinearProgram, _check_lp_infeasible),
    "LpUnbounded": (LinearProgram, _check_lp_unbounded),
}


def verify(problem, candidate):
    """Check a claimed result against its problem. Returns Valid or Invalid.

    A malformed certificate is Invalid, never an exception."""
    kind = type(candidate).__name__
    entry = _CHECKS.get(kind)
    if entry is None:
        return Invalid(f"no checker for a result of type {kind}")
    if not isinstance(problem, entry[0]):
        return Invalid(f"a {kind} result does not answer a {type(problem).__name__}")
    try:
        entry[1](problem, candidate)
    except _Reject as exc:
        return Invalid(str(exc))
    except (DcmError, AttributeError, TypeError, IndexError, ValueError, ZeroDivisionError) as exc:
        return Invalid(f"malformed certificate: {exc}")
    return Valid()


def certificate_bits(candidate):
    """Size of the evidence a result carries, in bits."""
    from ..core import bit_size

    total = 0
    for name in getattr(candidate, "__dataclass_fields__", {}):
        v = getattr(candidate, name)
        if isinstance(v, bool):
            total += 1
        elif isinstance(v, (int, Fraction, list, tuple)):
            total += bit_size(_flatten(v))
    return total


def _flatten(v):
    if isinstance(v, (list, tuple)):
        out = []
        for x in v:
            out.extend(_flatten(x))
        return out
    return [v]
