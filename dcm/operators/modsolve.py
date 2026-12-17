"""Modular methods for integer linear systems.

Two routes to the rational solution of a nonsingular integer system A x = h
that avoid rational arithmetic in the main loop:

* ``solve_multimodular``: solve modulo several primes, combine with the
  Chinese remainder theorem, reconstruct rationals;
* ``solve_dixon``: invert A modulo one prime and lift the solution p-adically.

Both finish by checking A x = h exactly. Reconstruction is a proposal; the
check is what makes the result a solution. Nonsingularity is certified by
the prime modulo which A was inverted.
"""

from fractions import Fraction

from ..core import BudgetExceeded, DimensionError, DomainError, ResourceLimit, budget_or_default, require_int
from ..scalar.modular import next_prime, rational_reconstruct
from .linalg import Unique, bareiss, shape

_EXACT_CHECK_AFTER = 4   # failed primes before singularity is decided exactly


def _int_system(a, h):
    a = [[require_int(x, "matrix entry") for x in row] for row in a]
    h = [require_int(x, "right-hand side") for x in h]
    n, k = shape(a)
    if n != k or n != len(h) or n == 0:
        raise DimensionError("modular solvers need a square system")
    return a, h, n


def inverse_mod(a, p):
    """Inverse of a square integer matrix modulo a prime, or None."""
    n = len(a)
    m = [[x % p for x in row] + [int(i == j) for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        pivot = next((i for i in range(c, n) if m[i][c]), None)
        if pivot is None:
            return None
        m[c], m[pivot] = m[pivot], m[c]
        inv = pow(m[c][c], -1, p)
        m[c] = [x * inv % p for x in m[c]]
        for i in range(n):
            if i != c and m[i][c]:
                f = m[i][c]
                m[i] = [(x - f * y) % p for x, y in zip(m[i], m[c])]
    return [row[n:] for row in m]


def det_mod(a, p):
    m = [[x % p for x in row] for row in a]
    n = len(m)
    d = 1
    for c in range(n):
        pivot = next((i for i in range(c, n) if m[i][c]), None)
        if pivot is None:
            return 0
        if pivot != c:
            m[c], m[pivot] = m[pivot], m[c]
            d = -d
        d = d * m[c][c] % p
        inv = pow(m[c][c], -1, p)
        for i in range(c + 1, n):
            f = m[i][c] * inv % p
            if f:
                m[i] = [(x - f * y) % p for x, y in zip(m[i], m[c])]
    return d % p


def _verified(a, h, xs):
    return all(sum(r * x for r, x in zip(row, xs)) == b for row, b in zip(a, h))


def _reconstruct(residues, modulus):
    out = []
    for r in residues:
        f = rational_reconstruct(r, modulus)
        if f is None:
            return None
        out.append(f)
    return out


def solve_multimodular(a, h, budget=None, start=(1 << 31)):
    """Unique solution of a nonsingular integer system, or a DomainError if
    the matrix is singular modulo every prime tried, or ResourceLimit."""
    budget = budget_or_default(budget)
    a, h, n = _int_system(a, h)
    p, modulus, residues, good, tried = start, 1, None, None, 0
    while True:
        p = next_prime(p)
        tried += 1
        try:
            budget.spend()
        except BudgetExceeded as exc:
            return ResourceLimit(str(exc))
        inv = inverse_mod(a, p)
        if inv is None:
            # Singular modulo p is not singular: p may divide the determinant.
            # After a few failures decide the question exactly.
            if tried == _EXACT_CHECK_AFTER and residues is None and bareiss(a)[0] == 0:
                raise DomainError("matrix is singular")
            continue
        good = good or p
        xp = [sum(c * b for c, b in zip(row, h)) % p for row in inv]
        if residues is None:
            residues, modulus = xp, p
        else:
            t = pow(modulus, -1, p)
            residues = [r + modulus * ((x - r) * t % p) for r, x in zip(residues, xp)]
            modulus *= p
        cand = _reconstruct(residues, modulus)
        if cand is not None and _verified(a, h, cand):
            return Unique(tuple(cand), good)


def solve_dixon(a, h, p=None, budget=None):
    """Unique solution by p-adic lifting (Dixon). Same contract as above."""
    budget = budget_or_default(budget)
    a, h, n = _int_system(a, h)
    if p is None:
        p, inv, tried = 1 << 31, None, 0
        while inv is None:
            p = next_prime(p)
            inv = inverse_mod(a, p)
            tried += 1
            if inv is None and tried == _EXACT_CHECK_AFTER and bareiss(a)[0] == 0:
                raise DomainError("matrix is singular")
    else:
        inv = inverse_mod(a, p)
        if inv is None:
            raise DomainError(f"matrix is singular modulo {p}")
    residues, modulus, r, step = [0] * n, 1, list(h), 0
    while True:
        step += 1
        try:
            budget.spend()
        except BudgetExceeded as exc:
            return ResourceLimit(str(exc))
        digit = [sum(c * b for c, b in zip(row, r)) % p for row in inv]
        residues = [x + modulus * d for x, d in zip(residues, digit)]
        modulus *= p
        r = [(b - sum(c * d for c, d in zip(row, digit))) // p for row, b in zip(a, r)]
        if step % 4 == 0 or not any(r):
            cand = _reconstruct(residues, modulus)
            if cand is not None and _verified(a, h, cand):
                return Unique(tuple(cand), p)


def hadamard_bound_bits(a):
    """Bits in an upper bound on |det A| (Hadamard's inequality, rounded up)."""
    bits = 0
    for row in a:
        s = sum(x * x for x in row)
        bits += (s.bit_length() + 1) // 2 + 1 if s else 0
    return bits


def det_multimodular(a, start=(1 << 31)):
    """Determinant of an integer matrix from residues, using the Hadamard
    bound to know when enough primes have been used."""
    a = [[require_int(x, "matrix entry") for x in row] for row in a]
    n, k = shape(a)
    if n != k:
        raise DimensionError("determinant needs a square matrix")
    need = hadamard_bound_bits(a) + 2  # sign plus margin
    p, modulus, residue = start, 1, 0
    while modulus.bit_length() <= need:
        p = next_prime(p)
        d = det_mod(a, p)
        t = pow(modulus, -1, p)
        residue = residue + modulus * ((d - residue) * t % p)
        modulus *= p
    return residue if residue <= modulus // 2 else residue - modulus


__all__ = ["det_mod", "det_multimodular", "hadamard_bound_bits", "inverse_mod", "solve_dixon",
           "solve_multimodular", "Fraction"]
