"""Exact linear algebra over the rationals, and matrix products over any
semiring.

Matrices are lists of rows. ``matrix`` coerces entries to Fractions and
rejects floats. ``solve`` never assumes a system is nonsingular: it returns
``Unique``, ``AffineFamily``, ``Inconsistent`` or ``ResourceLimit``, each
carrying what an independent checker needs (see ``dcm.certify``).
"""

from dataclasses import dataclass
from typing import NamedTuple
from fractions import Fraction
from math import gcd, lcm

from ..core import (BudgetExceeded, DimensionError, DomainError, Q, ResourceLimit, StrictTypeError,
                    budget_or_default, is_int, require_int)
from ..scalar import semiring as sr_mod
from ..scalar.modular import next_prime

RATIONAL = sr_mod.RATIONAL


# ---- construction and basic products ------------------------------------


def matrix(rows):
    out = [[Q(x) for x in row] for row in rows]
    if out and any(len(r) != len(out[0]) for r in out):
        raise DimensionError("ragged matrix")
    return out


def vector(xs):
    return [Q(x) for x in xs]


def shape(a):
    """(rows, columns). A ragged matrix is refused."""
    cols = len(a[0]) if a else 0
    if any(len(row) != cols for row in a):
        raise DimensionError("matrix rows differ in length")
    return len(a), cols


def identity(n, sr=RATIONAL):
    return [[sr.one if i == j else sr.zero for j in range(n)] for i in range(n)]


def transpose(a):
    return [list(col) for col in zip(*a)] if a else []


def _checked(a, sr):
    """Refuse entries that are not elements of the semiring (floats, bools
    used as numbers, values of another algebra)."""
    for row in a:
        for x in row:
            if not sr.contains(x):
                raise StrictTypeError(f"{x!r} is not an element of the {sr.name} semiring")
    return a


def matmul(a, b, sr=RATIONAL):
    """C[i][j] = sum over k of A[i][k] * B[k][j], in the given semiring."""
    _checked(a, sr)
    _checked(b, sr)
    (m, n), (n2, p) = shape(a), shape(b)
    if n != n2:
        raise DimensionError(f"cannot multiply {m}x{n} by {n2}x{p}")
    cols = transpose(b) if b else []
    return [[sr.sum(sr.mul(x, y) for x, y in zip(row, col)) for col in cols] for row in a]


def matvec(a, v, sr=RATIONAL):
    if a and shape(a)[1] != len(v):
        raise DimensionError("matrix and vector do not match")
    _checked(a, sr)
    _checked([v], sr)
    return [sr.sum(sr.mul(x, y) for x, y in zip(row, v)) for row in a]


def matadd(a, b, sr=RATIONAL):
    if shape(a) != shape(b):
        raise DimensionError("shapes differ")
    _checked(a, sr)
    _checked(b, sr)
    return [[sr.add(x, y) for x, y in zip(r, s)] for r, s in zip(a, b)]


def matpow(a, n, sr=RATIONAL):
    require_int(n, "exponent")
    if n < 0:
        raise DomainError("negative matrix power")
    if shape(a)[0] != shape(a)[1]:
        raise DimensionError("matrix power needs a square matrix")
    out, base = identity(len(a), sr), a
    while n:
        if n & 1:
            out = matmul(out, base, sr)
        base = matmul(base, base, sr)
        n >>= 1
    return out


def closure(a, sr):
    """A* = I + A + A^2 + ...  when the sum stabilises.

    Over the Boolean semiring this is reachability, over min-plus all-pairs
    shortest paths, over the counting semiring the number of walks in an
    acyclic graph. Raises DomainError when the sum does not stabilise (a
    negative cycle, or a cycle under counting).
    """
    n = len(a)
    if shape(a) != (n, n):
        raise DimensionError("closure needs a square matrix")
    eye = identity(n, sr)
    cur = eye
    for _ in range(n + 1):
        nxt = matadd(eye, matmul(a, cur, sr), sr)
        if nxt == cur:
            return cur
        cur = nxt
    raise DomainError(f"the closure does not exist in the {sr.name} semiring")


def dot(u, v):
    if len(u) != len(v):
        raise DimensionError("vectors differ in length")
    return sum((x * y for x, y in zip(u, v)), Fraction(0))


def integerise(a):
    """Scale each row to integers. Returns (integer matrix, row multipliers)."""
    out, mults = [], []
    for row in a:
        m = lcm(*[x.denominator for x in row]) if row else 1
        out.append([int(x * m) for x in row])
        mults.append(m)
    return out, mults


# ---- fraction-free elimination ------------------------------------------


def bareiss(a):
    """Fraction-free elimination of an integer matrix.

    Returns (determinant-or-None, rank). The determinant is given for square
    matrices. Every intermediate entry is a minor of the input, so entries
    stay integers of bounded size.
    """
    m = [list(row) for row in a]
    rows, cols = shape(m)
    for row in m:
        for x in row:
            require_int(x, "matrix entry")
    sign, prev, rank, r = 1, 1, 0, 0
    for c in range(cols):
        if r == rows:
            break
        pivot = next((i for i in range(r, rows) if m[i][c] != 0), None)
        if pivot is None:
            continue
        if pivot != r:
            m[r], m[pivot] = m[pivot], m[r]
            sign = -sign
        for i in range(r + 1, rows):
            for j in range(c + 1, cols):
                m[i][j] = (m[i][j] * m[r][c] - m[i][c] * m[r][j]) // prev
            m[i][c] = 0
        prev = m[r][c]
        r += 1
        rank += 1
    det = None
    if rows == cols:
        det = sign * prev if rank == rows else 0
        if rows == 0:
            det = 1
    return det, rank


def det(a):
    a = matrix(a)
    n, k = shape(a)
    if n != k:
        raise DimensionError("determinant needs a square matrix")
    ints, mults = integerise(a)
    d, _ = bareiss(ints)
    scale = 1
    for m in mults:
        scale *= m
    return Fraction(d, scale)


def rank(a):
    ints, _ = integerise(matrix(a))
    return bareiss(ints)[1]


# ---- modular rank (used for certificates) -------------------------------


def rank_mod(a, p):
    """Rank over the field of integers modulo a prime p. It never exceeds
    the rank over the rationals, so it is a certified lower bound."""
    m = [[x % p for x in row] for row in a]
    rows, cols = shape(m)
    r = 0
    for c in range(cols):
        pivot = next((i for i in range(r, rows) if m[i][c]), None)
        if pivot is None:
            continue
        m[r], m[pivot] = m[pivot], m[r]
        inv = pow(m[r][c], -1, p)
        m[r] = [x * inv % p for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c]:
                f = m[i][c]
                m[i] = [(x - f * y) % p for x, y in zip(m[i], m[r])]
        r += 1
        if r == rows:
            break
    return r


def rank_witness(claims, start=(1 << 31)):
    """A prime modulo which every (integer matrix, rank) claim holds.

    The claimed ranks must be the true rational ranks. Then only the
    finitely many primes dividing one particular non-zero minor of each
    matrix fail, so the search terminates; it is not cut off, because a
    cut-off would turn bad luck into a false statement about the matrix.
    """
    claims = list(claims)
    p = start
    while True:
        p = next_prime(p)
        if all(rank_mod(m, p) == r for m, r in claims):
            return p


# ---- solving ------------------------------------------------------------


@dataclass(frozen=True)
class Unique:
    """The system has exactly one solution. ``prime`` certifies that the
    row-scaled integer matrix has full column rank modulo that prime."""

    solution: tuple
    prime: int


@dataclass(frozen=True)
class AffineFamily:
    """Every solution is ``particular`` plus a combination of ``basis``.
    Modulo ``prime`` the row-scaled A has the stated rank and the row-scaled
    basis vectors are independent, so the basis is complete."""

    particular: tuple
    basis: tuple
    rank: int
    prime: int


@dataclass(frozen=True)
class Inconsistent:
    """No solution exists: ``witness`` y has y.A = 0 and y.h != 0."""

    witness: tuple


def _eliminate(aug, ncols, budget):
    """Gauss-Jordan on the first ncols columns of aug, in place.
    Returns the list of pivot columns."""
    rows = len(aug)
    pivots, r = [], 0
    for c in range(ncols):
        if r == rows:
            break
        pivot = next((i for i in range(r, rows) if aug[i][c] != 0), None)
        if pivot is None:
            continue
        aug[r], aug[pivot] = aug[pivot], aug[r]
        lead = aug[r][c]
        budget.spend()
        aug[r] = [budget.check(x / lead) for x in aug[r]]
        for i in range(rows):
            if i != r and aug[i][c] != 0:
                f = aug[i][c]
                aug[i] = [budget.check(x - f * y) for x, y in zip(aug[i], aug[r])]
                budget.spend()
        pivots.append(c)
        r += 1
    return pivots


def _solve_fraction_free(a, h, budget):
    """The solution of a square rational system, or None when the matrix is
    singular. Each row of [A | h] is scaled to integers (which leaves the
    solution unchanged), eliminated by the Bareiss recurrence with row
    exchanges, and back-substituted. Intermediate entries are minors of the
    scaled matrix, so they stay integers of bounded size."""
    n = len(a)
    aug = integerise([a[i] + [h[i]] for i in range(n)])[0]
    if budget.bits is not None:        # scaling a row to integers creates new numbers
        for row in aug:
            for x in row:
                budget.check(x)
    prev = 1
    for k in range(n):
        swap = next((r for r in range(k, n) if aug[r][k] != 0), None)
        if swap is None:
            return None
        if swap != k:
            aug[k], aug[swap] = aug[swap], aug[k]
        pivot, top = aug[k][k], aug[k]
        for i in range(k + 1, n):
            row, f = aug[i], aug[i][k]
            for j in range(k + 1, n + 1):
                row[j] = (pivot * row[j] - f * top[j]) // prev
            row[k] = 0
            budget.spend()
            if budget.bits is not None:
                for j in range(k + 1, n + 1):
                    budget.check(row[j])
        prev = pivot
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        acc = Fraction(aug[i][n])
        for j in range(i + 1, n):
            if aug[i][j]:
                acc = budget.check(acc - x[j] * aug[i][j])
        x[i] = budget.check(acc / aug[i][i])
        budget.spend()
    return x


def rref(a, budget=None):
    """Reduced row echelon form and pivot columns."""
    budget = budget_or_default(budget)
    m = [list(row) for row in matrix(a)]
    pivots = _eliminate(m, shape(m)[1], budget)
    return m, pivots


def solve(a, h, budget=None):
    """Solve A x = h exactly.

    Returns Unique, AffineFamily, Inconsistent, or ResourceLimit when the
    budget is exhausted. A singular or rectangular system is a normal input.
    """
    budget = budget_or_default(budget)
    a = matrix(a)
    h = vector(h)
    rows, cols = shape(a)
    if rows != len(h):
        raise DimensionError("right-hand side does not match the matrix")
    if rows == 0:
        raise DimensionError("empty system")
    if rows == cols:
        # A square system is usually nonsingular. Fraction-free elimination
        # on integers decides that and solves it at a fraction of the cost of
        # rational elimination; a singular matrix falls through to the
        # general method, which also produces the certificates.
        try:
            x = _solve_fraction_free(a, h, budget)
        except BudgetExceeded as exc:
            return ResourceLimit(str(exc))
        if x is not None:
            return Unique(tuple(x), rank_witness([(integerise(a)[0], rows)]))
    aug = [a[i] + [h[i]] + [Fraction(int(i == j)) for j in range(rows)] for i in range(rows)]
    try:
        pivots = _eliminate(aug, cols, budget)
    except BudgetExceeded as exc:
        return ResourceLimit(str(exc))
    r = len(pivots)
    for i in range(r, rows):
        if aug[i][cols] != 0:
            return Inconsistent(tuple(aug[i][cols + 1:]))
    particular = [Fraction(0)] * cols
    for i, c in enumerate(pivots):
        particular[c] = aug[i][cols]
    free = [c for c in range(cols) if c not in pivots]
    basis = []
    for f in free:
        v = [Fraction(0)] * cols
        v[f] = Fraction(1)
        for i, c in enumerate(pivots):
            v[c] = -aug[i][f]
        basis.append(tuple(v))
    ints = integerise(a)[0]
    if not free:
        return Unique(tuple(particular), rank_witness([(ints, r)]))
    # one prime must witness both the rank of A and the independence of the basis
    basis_ints = integerise([list(v) for v in basis])[0]
    prime = rank_witness([(ints, r), (basis_ints, len(basis))])
    return AffineFamily(tuple(particular), tuple(basis), r, prime)


def nullspace(a):
    a = matrix(a)
    rows, cols = shape(a)
    res = solve(a, [0] * rows)
    return [] if isinstance(res, Unique) else [list(v) for v in res.basis]


def inverse(a):
    a = matrix(a)
    n, k = shape(a)
    if n != k:
        raise DimensionError("inverse needs a square matrix")
    aug = [a[i] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    pivots = _eliminate(aug, n, budget_or_default(None))
    if len(pivots) != n:
        raise DomainError("matrix is singular")
    return [row[n:] for row in aug]


def solve_integer(a, h):
    """For a nonsingular integer matrix and integer right-hand side, the
    integer vector b and positive integer D with A b = D h (x = b / D)."""
    res = solve(a, h)
    if not isinstance(res, Unique):
        raise DomainError("solve_integer needs a nonsingular system")
    d = lcm(*[x.denominator for x in res.solution])
    return [int(x * d) for x in res.solution], d


@dataclass(frozen=True)
class IntegerSolution:
    """The unique solution of A x = h in integer form: x = ``b`` / ``d``
    with ``b`` an integer vector and ``d`` a positive integer, so that
    A b = d h holds in integers once A and h are scaled to integers.
    ``prime`` certifies full column rank, hence uniqueness."""

    b: tuple
    d: int
    prime: int


def solve_integer_certified(a, h, budget=None):
    """``solve_integer`` as a certificate that ``certify.verify`` checks:
    an ``IntegerSolution``, or ``ResourceLimit``. Raises ``DomainError``
    when the system does not have exactly one solution."""
    res = solve(a, h, budget)
    if isinstance(res, ResourceLimit):
        return res
    if not isinstance(res, Unique):
        raise DomainError("solve_integer needs a system with exactly one solution")
    d = lcm(*[x.denominator for x in res.solution])
    return IntegerSolution(tuple(int(x * d) for x in res.solution), d, res.prime)


# ---- characteristic polynomial ------------------------------------------


def trace(a):
    return sum((a[i][i] for i in range(len(a))), Fraction(0))


def charpoly(a):
    """Coefficients of det(x I - A), lowest degree first (Faddeev-LeVerrier)."""
    a = matrix(a)
    n, k = shape(a)
    if n != k:
        raise DimensionError("characteristic polynomial needs a square matrix")
    coeffs = [Fraction(0)] * n + [Fraction(1)]
    m = [[Fraction(0)] * n for _ in range(n)]
    for step in range(1, n + 1):
        m = matmul(a, m)
        for i in range(n):
            m[i][i] += coeffs[n - step + 1]
        coeffs[n - step] = -trace(matmul(a, m)) / step
    return coeffs


# ---- definiteness -------------------------------------------------------


@dataclass(frozen=True)
class PsdResult:
    """Outcome of an exact definiteness test of a symmetric matrix.

    When ``is_psd`` the unit lower-triangular ``congruence`` T satisfies
    T M T^t = diag(``diagonal``) with a non-negative diagonal, and ``rank``
    is the number of positive entries. Otherwise ``witness`` v has
    v^t M v < 0.
    """

    is_psd: bool
    is_pd: bool
    rank: int
    congruence: tuple
    diagonal: tuple
    witness: tuple


class PsdDecision(NamedTuple):
    """Outcome of ``psd_decide``: no certificate, only the decision."""

    is_psd: bool
    rank: int       # exact rank when is_psd, otherwise the number of pivots taken
    is_pd: bool


def psd_decide(mat, budget=None):
    """Decide positive semidefiniteness of a symmetric matrix, fraction-free.

    With a ``budget`` the elimination spends one step per row operation and
    checks the size of each pivot; when the budget runs out the result is a
    ``ResourceLimit``, which is not a decision either way.

    Symmetric Bareiss elimination on the integer-scaled matrix. A zero pivot
    is acceptable only when the rest of its row is zero; a negative pivot,
    or a zero pivot beside a non-zero entry, shows the matrix is not PSD. No
    tolerance is involved: a singular PSD matrix is reported PSD with its
    exact rank. Much cheaper than ``psd_check``, which also returns a
    congruence or a witness that can be verified independently.
    """
    s = matrix(mat)
    n, k = shape(s)
    if n != k:
        raise DimensionError("definiteness needs a square matrix")
    if any(s[i][j] != s[j][i] for i in range(n) for j in range(i)):
        raise DomainError("matrix is not symmetric")
    scale = lcm(*[x.denominator for row in s for x in row]) if n else 1
    a = [[x.numerator * (scale // x.denominator) for x in row] for row in s]
    prev, rank = 1, 0
    try:
        for c in range(n):
            pivot = a[c][c]
            if budget is not None:
                budget.check(pivot)
            if pivot < 0:
                return PsdDecision(False, rank, False)
            if pivot == 0:
                if any(a[c][j] for j in range(c + 1, n)):
                    return PsdDecision(False, rank, False)
                continue
            top = a[c]
            for i in range(c + 1, n):
                if budget is not None:
                    budget.spend()
                row, f = a[i], a[i][c]
                for j in range(i, n):
                    row[j] = a[j][i] = (pivot * row[j] - f * top[j]) // prev
            prev = pivot
            rank += 1
    except BudgetExceeded as exc:
        return ResourceLimit(str(exc))
    return PsdDecision(True, rank, rank == n)


def psd_check(mat):
    s = matrix(mat)
    n, k = shape(s)
    if n != k:
        raise DimensionError("definiteness needs a square matrix")
    if any(s[i][j] != s[j][i] for i in range(n) for j in range(i)):
        raise DomainError("matrix is not symmetric")
    t = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]

    def fail(v):
        return PsdResult(False, False, 0, (), (), tuple(v))

    for c in range(n):
        d = s[c][c]
        if d < 0:
            return fail(t[c])
        if d == 0:
            for i in range(c + 1, n):
                b = s[i][c]
                if b != 0:
                    # the form [[0, b], [b, a]] is indefinite
                    step = -(s[i][i] + 1) / (2 * b)
                    return fail([step * x + y for x, y in zip(t[c], t[i])])
            continue
        for i in range(c + 1, n):
            f = s[i][c] / d
            if f != 0:
                s[i] = [x - f * y for x, y in zip(s[i], s[c])]
                for r in range(n):
                    s[r][i] -= f * s[r][c]
                t[i] = [x - f * y for x, y in zip(t[i], t[c])]
    diag = tuple(s[i][i] for i in range(n))
    rk = sum(1 for d in diag if d > 0)
    return PsdResult(True, rk == n, rk, tuple(tuple(r) for r in t), diag, ())


def quadratic_form(mat, v):
    mat, v = matrix(mat), vector(v)
    return dot(v, matvec(mat, v))


# ---- Smith normal form --------------------------------------------------


def smith_invariants(a):
    """The non-zero invariant factors d1 | d2 | ... of an integer matrix."""
    m = [[require_int(x, "matrix entry") for x in row] for row in a]
    rows, cols = shape(m)
    out, t = [], 0
    while t < min(rows, cols):
        best = None
        for i in range(t, rows):
            for j in range(t, cols):
                if m[i][j] and (best is None or abs(m[i][j]) < abs(m[best[0]][best[1]])):
                    best = (i, j)
        if best is None:
            break
        m[t], m[best[0]] = m[best[0]], m[t]
        for row in m:
            row[t], row[best[1]] = row[best[1]], row[t]
        while True:
            again = False
            for i in range(t + 1, rows):
                q = m[i][t] // m[t][t]
                if q:
                    m[i] = [x - q * y for x, y in zip(m[i], m[t])]
                if m[i][t]:
                    m[t], m[i] = m[i], m[t]
                    again = True
            for j in range(t + 1, cols):
                q = m[t][j] // m[t][t]
                if q:
                    for row in m:
                        row[j] -= q * row[t]
                if m[t][j]:
                    for row in m:
                        row[t], row[j] = row[j], row[t]
                    again = True
            if again:
                continue
            # make the pivot divide the rest of the block
            bad = next(((i, j) for i in range(t + 1, rows) for j in range(t + 1, cols)
                        if m[i][j] % m[t][t]), None)
            if bad is None:
                break
            m[t] = [x + y for x, y in zip(m[t], m[bad[0]])]
        out.append(abs(m[t][t]))
        t += 1
    return out
