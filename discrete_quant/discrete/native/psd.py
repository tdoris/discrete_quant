"""Two fast implementations of the exact PSD test, and big-integer pair moments.

``psd_check_gmp``      a direct port of ``risk.psd_check`` (Bareiss elimination)
                       to GMP integers, threaded across rows.
``psd_check_modular``  the same answer by a different route: eliminate modulo
                       many 62-bit primes in parallel and decide exactly from
                       the residues.

Both return the ``PsdResult`` that ``risk.psd_check`` returns, including the
pivot count reported for a matrix that is not PSD.

How the modular method stays exact
----------------------------------
The Python algorithm walks the diagonal in order. With S the positions taken
as pivots so far, the Bareiss pivot at position k is the principal minor
det K[S + k], and the rest of its row holds the minors det K[S + k, S + j].
Every decision it makes is "is this minor negative" or "is this minor zero".

1. One prime proposes the pattern: position k is a pivot if the minor is
   non-zero mod that prime. Non-zero mod a prime is non-zero, so every
   proposed pivot is a true pivot; a proposed skip might be wrong.
2. Every prime then eliminates with that pattern fixed. A prime that meets a
   zero at a pivot position is dropped from that point on.
3. All minors of K are bounded in magnitude by Hadamard's bound H. Taking
   primes whose product exceeds 2H:
     * a pivot minor is reconstructed by Chinese remaindering, which gives its
       exact value and so its sign;
     * a skipped position is exact when the minor is zero modulo all of them.
       If it is non-zero modulo any, the proposal was wrong and a different
       proposing prime is used;
     * the rest of a skipped row is exactly zero when zero modulo all of them,
       and exactly non-zero otherwise, which proves the matrix is not PSD.
   Positions are judged in order and the first failure ends the test, as in
   the Python algorithm.
If the primes still usable at some position do not exceed the bound, the
method reports that it could not certify (it never guesses).
"""

import os
import random

import numpy as np

from ..errors import StrictTypeError
from ..moments import Moments
from ..risk import PsdResult, _integer_matrix

try:
    from . import _modular
    MODULAR = True
except ImportError:
    _modular, MODULAR = None, False
try:
    from . import _bigint
    GMP = True
except ImportError:
    _bigint, GMP = None, False


class CertificationError(RuntimeError):
    """The modular method could not reach an exact decision."""


def default_threads():
    return os.cpu_count() or 1


def pack(rows):
    """Python ints -> (little-endian uint64 limbs, signs) for the C++ side."""
    rows = [list(r) for r in rows]
    for r in rows:
        for x in r:
            if type(x) is not int:
                raise StrictTypeError("expected Python ints")
    bits = max((abs(x).bit_length() for r in rows for x in r), default=1)
    width = max(1, (bits + 63) // 64)
    size = 8 * width
    buf = b"".join(abs(x).to_bytes(size, "little") for r in rows for x in r)
    shape = (len(rows), len(rows[0]) if rows else 0, width)
    limbs = np.frombuffer(buf, dtype="<u8").reshape(shape)
    signs = np.array([[(x > 0) - (x < 0) for x in r] for r in rows], dtype=np.int8).reshape(shape[:2])
    return np.ascontiguousarray(limbs), signs


def _symmetric_integer(matrix):
    a = _integer_matrix(matrix)
    for i in range(len(a)):
        for j in range(i):
            if a[i][j] != a[j][i]:
                raise ValueError("matrix must be symmetric")
    return a


# -- GMP ----------------------------------------------------------------------

def psd_check_gmp(matrix, threads=None):
    if not GMP:
        raise RuntimeError("the GMP extension is not built: sh discrete_quant/discrete/native/build.sh")
    a = _symmetric_integer(matrix)
    if not a:
        return PsdResult(True, 0, True)
    limbs, signs = pack(a)
    psd, rank = _bigint.psd_check(limbs, signs, threads or default_threads())
    return PsdResult(psd, rank, psd and rank == len(a))


def pair_moments_big(columns, pairs, lo=0, hi=None, threads=None):
    """``Moments`` for pairs of integer rows of any width (e.g. rational
    returns on a common denominator), over columns [lo, hi)."""
    if not GMP:
        raise RuntimeError("the GMP extension is not built: sh discrete_quant/discrete/native/build.sh")
    limbs, signs = pack(columns)
    hi = limbs.shape[1] if hi is None else hi
    out = []
    raw = _bigint.pair_moments(limbs, signs, np.array(pairs, dtype=np.int64).reshape(-1, 2), lo, hi,
                               threads or default_threads())
    for sx, sy, qx, qy, qxy in raw:
        m = Moments()
        m.n, m.sx, m.sy, m.qx, m.qy, m.qxy = hi - lo, sx, sy, qx, qy, qxy
        out.append(m)
    return out


# -- multi-modular ------------------------------------------------------------

_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)   # deterministic below 2^64


def is_prime(n):
    if n < 2:
        return False
    for p in _BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def primes_below(start, count):
    """The ``count`` largest primes below ``start``."""
    out, n = [], start - 1 if start % 2 == 0 else start - 2
    while len(out) < count:
        if is_prime(n):
            out.append(n)
        n -= 2
    return out


def hadamard_bits(a):
    """b with |det of any square submatrix of a| < 2^b (Hadamard, by rows)."""
    bits = 0
    for row in a:
        norm_sq = sum(x * x for x in row)
        if norm_sq > 1:
            bits += (norm_sq.bit_length() + 1) // 2
    return bits + 1


class _Crt:
    """Chinese remaindering to the symmetric range for one fixed set of primes."""

    def __init__(self, primes):
        self.primes = primes
        self.modulus = 1
        for p in primes:
            self.modulus *= p
        self.half = self.modulus // 2
        self.coeff = []
        for p in primes:
            rest = self.modulus // p
            self.coeff.append(rest * pow(rest % p, -1, p))

    def signed(self, residues):
        x = sum(int(r) * c for r, c in zip(residues, self.coeff)) % self.modulus
        return x - self.modulus if x > self.half else x


def psd_check_modular(matrix, threads=None, attempts=4, seed=0, details=None):
    """Exact PSD test by multi-modular elimination. See the module docstring.
    ``details``, if a dict, receives the number of primes and the bound used."""
    if not MODULAR:
        raise RuntimeError("the modular extension is not built: sh discrete_quant/discrete/native/build.sh")
    a = _symmetric_integer(matrix)
    m = len(a)
    if m == 0:
        return PsdResult(True, 0, True)
    threads = threads or default_threads()
    limbs, signs = pack(a)
    bound_bits = hadamard_bits(a) + 1                      # product of primes must exceed 2H
    count = bound_bits // 61 + 2                           # every prime exceeds 2^61
    spare = max(2, count // 50)                            # room for primes that drop out
    primes = primes_below(1 << 62, count + spare)
    prime_array = np.array(primes, dtype=np.uint64)
    if details is not None:
        details.update(bound_bits=bound_bits, primes=len(primes), limbs=int(limbs.shape[2]))
    rng = random.Random(seed)
    for _ in range(attempts):
        # a proposing prime outside the verification set
        proposer = primes_below(rng.randrange(1 << 60, 1 << 61), 1)[0]
        mask = _modular.discover(limbs, signs, proposer)
        steps, minors, diag, row = _modular.verify(limbs, signs, prime_array, mask, threads)
        verdict = _decide(m, mask, primes, steps, minors, diag, row, bound_bits)
        if verdict is not None:
            return verdict
    raise CertificationError(f"no certified decision after {attempts} proposals")


def _decide(m, mask, primes, steps, minors, diag, row, bound_bits):
    """Walk the diagonal in order. Returns a PsdResult, or None if the proposed
    pattern was wrong and another proposing prime should be tried."""
    steps = [int(s) for s in steps]
    cache = {}

    def usable(need):
        idx = tuple(q for q, s in enumerate(steps) if s >= need)
        bits = sum(primes[q].bit_length() - 1 for q in idx)
        if bits <= bound_bits:
            raise CertificationError("too few primes can follow the pivot pattern")
        return idx

    rank = 0
    for k in range(m):
        if mask[k]:
            idx = usable(k + 1)                       # primes whose pivot at k was non-zero
            if idx not in cache:
                cache.clear()
                cache[idx] = _Crt([primes[q] for q in idx])
            minor = cache[idx].signed(minors[list(idx), k] if len(idx) < len(primes) else minors[:, k])
            if minor < 0:                             # previous minor is positive, so the pivot is negative
                return PsdResult(False, rank, False)
            rank += 1
        else:
            idx = list(usable(k))                     # primes that completed every step before k
            if diag[idx, k].any():
                return None                           # truly non-zero: the proposal was wrong here
            if row[idx, k].any():
                return PsdResult(False, rank, False)  # zero pivot beside a non-zero entry
    return PsdResult(True, rank, rank == m)
