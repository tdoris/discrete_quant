"""Exact transforms and convolutions.

* Walsh-Hadamard: an integer sum/difference transform; its inverse divides
  by the length, which is stated explicitly.
* Number-theoretic transform: the discrete Fourier transform over a finite
  field with a root of unity of the right order.
* Convolution of integer sequences: directly, or through number-theoretic
  transforms under several primes, recombined by the Chinese remainder
  theorem. The modulus is chosen from a bound on the result, so the
  recombined values are the integers themselves and not residues.
"""

from fractions import Fraction

from ..core import DimensionError, DomainError, Q, require_int
from ..scalar.modular import crt, ntt_prime, primitive_root


def _power_of_two(n):
    return n >= 1 and n & (n - 1) == 0


def walsh_hadamard(values):
    """Unnormalised Walsh-Hadamard transform (length a power of two)."""
    out = list(values)
    n = len(out)
    if not _power_of_two(n):
        raise DimensionError("length must be a power of two")
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            for j in range(i, i + h):
                out[j], out[j + h] = out[j] + out[j + h], out[j] - out[j + h]
        h *= 2
    return out


def inverse_walsh_hadamard(values, exact_integers=False):
    """Inverse transform: the forward transform divided by the length.
    With ``exact_integers`` the division must be exact and ints are returned."""
    n = len(values)
    out = walsh_hadamard(values)
    if exact_integers:
        if any(x % n for x in out):
            raise DomainError("input is not the transform of an integer sequence")
        return [x // n for x in out]
    return [Q(x) / n for x in out]


def xor_convolution(a, b):
    """c[k] = sum of a[i] b[j] over i XOR j = k, exactly, for integer input."""
    if len(a) != len(b):
        raise DimensionError("sequences differ in length")
    fa, fb = walsh_hadamard(a), walsh_hadamard(b)
    return inverse_walsh_hadamard([x * y for x, y in zip(fa, fb)], exact_integers=True)


def ntt(values, p, root=None, inverse=False):
    """Number-theoretic transform of length n | p - 1 modulo a prime p."""
    n = len(values)
    if not _power_of_two(n):
        raise DimensionError("length must be a power of two")
    if (p - 1) % n:
        raise DomainError("the modulus does not support this transform length")
    if root is None:
        root = pow(primitive_root(p), (p - 1) // n, p)
    if pow(root, n, p) != 1 or (n > 1 and pow(root, n // 2, p) == 1):
        raise DomainError("root does not have order n")
    if inverse:
        root = pow(root, -1, p)
    a = [require_int(v, "value") % p for v in values]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        w_len = pow(root, n // length, p)
        for start in range(0, n, length):
            w = 1
            for k in range(start, start + length // 2):
                u, v = a[k], a[k + length // 2] * w % p
                a[k], a[k + length // 2] = (u + v) % p, (u - v) % p
                w = w * w_len % p
        length *= 2
    if inverse:
        inv_n = pow(n, -1, p)
        a = [x * inv_n % p for x in a]
    return a


def convolve_direct(a, b):
    """Polynomial (acyclic) convolution over any ring with + and *."""
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def convolution_bound(a, b):
    """An upper bound on the absolute value of every entry of a * b."""
    return min(len(a), len(b)) * max(map(abs, a), default=0) * max(map(abs, b), default=0)


def convolve(a, b):
    """Exact integer convolution through number-theoretic transforms.

    Enough primes are used for their product to exceed twice the bound on
    the result, so the symmetric residue is the true integer.
    """
    a = [require_int(x, "value") for x in a]
    b = [require_int(x, "value") for x in b]
    if not a or not b:
        return []
    size = len(a) + len(b) - 1
    n = 1
    while n < size:
        n *= 2
    bound = convolution_bound(a, b)
    if bound == 0:
        return [0] * size
    primes, modulus, p = [], 1, 1 << 20
    while modulus <= 2 * bound:
        p = ntt_prime(n, above=p)
        primes.append(p)
        modulus *= p
    pad_a, pad_b = a + [0] * (n - len(a)), b + [0] * (n - len(b))
    parts = []
    for p in primes:
        fa, fb = ntt(pad_a, p), ntt(pad_b, p)
        parts.append(ntt([x * y % p for x, y in zip(fa, fb)], p, inverse=True))
    out = []
    for k in range(size):
        x, m = crt([part[k] for part in parts], primes)
        out.append(x if x <= m // 2 else x - m)
    return out


def cyclic_convolve(a, b):
    """Cyclic convolution of two equal-length sequences, by reduction of the
    acyclic one."""
    if len(a) != len(b):
        raise DimensionError("sequences differ in length")
    n = len(a)
    full = convolve_direct(a, b)
    out = [0] * n
    for k, v in enumerate(full):
        out[k % n] += v
    return out


__all__ = ["Fraction", "convolution_bound", "convolve", "convolve_direct", "cyclic_convolve",
           "inverse_walsh_hadamard", "ntt", "walsh_hadamard", "xor_convolution"]
