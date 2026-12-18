"""Integers, residues and fixed-point values.

Contents: number-theory helpers (gcd, primes, CRT, rational reconstruction),
the residue type ``Mod``, the fixed-point type ``Fixed`` and checked bounded
integer operations with an explicit overflow signal.
"""

from fractions import Fraction
from math import gcd, isqrt

from ..core import DcmError, DomainError, Q, StrictTypeError, is_int, require_int


class Overflow(DcmError, OverflowError):
    """A checked bounded-integer operation left its range."""


def egcd(a, b):
    """(g, x, y) with a*x + b*y = g = gcd(a, b) >= 0."""
    require_int(a, "a")
    require_int(b, "b")
    x0, x1, y0, y1 = 1, 0, 0, 1
    while b:
        q, r = divmod(a, b)
        a, b = b, r
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    if a < 0:
        a, x0, y0 = -a, -x0, -y0
    return a, x0, y0


def inv_mod(a, m):
    require_int(a, "a")
    require_int(m, "modulus")
    if m < 1:
        raise DomainError("the modulus must be positive")
    g, x, _ = egcd(a % m, m)
    if g != 1:
        raise DomainError(f"{a} has no inverse modulo {m}")
    return x % m


def exact_div(a, b):
    """a / b for integers, refusing a non-integer quotient."""
    require_int(a, "a")
    require_int(b, "b")
    if b == 0:
        raise DomainError("division by zero")
    q, r = divmod(a, b)
    if r:
        raise DomainError(f"{a} is not divisible by {b}")
    return q


_SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
_MR_LIMIT = 3317044064679887385961981  # the bases above are a proof below this


def is_prime(n):
    """Deterministic primality test, valid below about 3.3e24."""
    require_int(n, "n")
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    if n >= _MR_LIMIT:
        raise DomainError("is_prime is only proven below 3.3e24")
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _SMALL_PRIMES:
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


def next_prime(n):
    n = max(n + 1, 2)
    while not is_prime(n):
        n += 1
    return n


def factorise(n):
    """Prime factorisation by trial division (reference use only)."""
    require_int(n, "n")
    if n < 1:
        raise DomainError("factorise takes a positive integer")
    out = {}
    p = 2
    while p * p <= n:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
        p += 1 if p == 2 else 2
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def primitive_root(p):
    if not is_prime(p):
        raise DomainError("primitive_root needs a prime")
    if p == 2:
        return 1
    factors = factorise(p - 1)
    for g in range(2, p):
        if all(pow(g, (p - 1) // q, p) != 1 for q in factors):
            return g
    raise DomainError("no primitive root found")  # unreachable for a prime


def ntt_prime(length, above=0):
    """Smallest prime p > above with length | p - 1 (length a power of two)."""
    require_int(length, "length")
    if length < 1 or length & (length - 1):
        raise DomainError("length must be a power of two")
    k = max(above // length, 0) + 1
    while True:
        p = k * length + 1
        if p > above and is_prime(p):
            return p
        k += 1


def crt(residues, moduli):
    """The x in [0, M) with x = r_i (mod m_i); moduli pairwise coprime."""
    if len(residues) != len(moduli) or not moduli:
        raise DomainError("crt needs matching, non-empty residues and moduli")
    x, m = 0, 1
    for r, n in zip(residues, moduli):
        require_int(r, "residue")
        require_int(n, "modulus")
        if n < 1:
            raise DomainError("moduli must be positive")
        g, s, _ = egcd(m, n)
        if g != 1:
            raise DomainError("moduli are not pairwise coprime")
        x = (x + (r - x) * s % n * m) % (m * n)
        m *= n
    return x, m


def rational_reconstruct(a, m):
    """The fraction n/d with n = a*d (mod m), |n| and d at most sqrt(m/2),
    gcd(d, m) = 1, or None when no such fraction exists. When it exists it is
    unique. The caller still owes an exact check of the reconstructed value
    against the original problem."""
    require_int(a, "a")
    require_int(m, "m")
    if m < 2:
        raise DomainError("modulus must be at least 2")
    bound = isqrt((m - 1) // 2)
    r0, r1 = m, a % m
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 == 0 or abs(t1) > bound or gcd(abs(t1), m) != 1:
        return None
    if t1 < 0:
        r1, t1 = -r1, -t1
    if gcd(abs(r1), t1) != 1:
        return None
    return Fraction(r1, t1)


class Mod:
    """A residue class. Equality is decidable; there is no order."""

    __slots__ = ("value", "modulus")

    def __init__(self, value, modulus):
        require_int(value, "value")
        require_int(modulus, "modulus")
        if modulus < 2:
            raise DomainError("modulus must be at least 2")
        self.value = value % modulus
        self.modulus = modulus

    def _other(self, other):
        if isinstance(other, Mod):
            if other.modulus != self.modulus:
                raise DomainError("residues with different moduli")
            return other.value
        if is_int(other):
            return other % self.modulus
        raise StrictTypeError(f"cannot combine Mod with {type(other).__name__}")

    def __add__(self, o):
        return Mod(self.value + self._other(o), self.modulus)

    __radd__ = __add__

    def __sub__(self, o):
        return Mod(self.value - self._other(o), self.modulus)

    def __rsub__(self, o):
        return Mod(self._other(o) - self.value, self.modulus)

    def __mul__(self, o):
        return Mod(self.value * self._other(o), self.modulus)

    __rmul__ = __mul__

    def __neg__(self):
        return Mod(-self.value, self.modulus)

    def inverse(self):
        return Mod(inv_mod(self.value, self.modulus), self.modulus)

    def __truediv__(self, o):
        return Mod(self.value * inv_mod(self._other(o), self.modulus), self.modulus)

    def __rtruediv__(self, o):
        return Mod(self._other(o) * inv_mod(self.value, self.modulus), self.modulus)

    def __pow__(self, n):
        require_int(n, "exponent")
        if n < 0:
            return self.inverse() ** (-n)
        return Mod(pow(self.value, n, self.modulus), self.modulus)

    def __eq__(self, o):
        # Only residues of the same modulus are equal. An int is not a
        # residue: Mod(1, 3) == 4 would make equality non-transitive.
        if isinstance(o, Mod):
            return self.modulus == o.modulus and self.value == o.value
        return NotImplemented

    def __hash__(self):
        return hash((self.value, self.modulus))

    def _no_order(self, other):
        raise StrictTypeError("residues are not ordered")

    __lt__ = __le__ = __gt__ = __ge__ = _no_order

    def __repr__(self):
        return f"Mod({self.value}, {self.modulus})"


ROUNDINGS = ("exact", "floor", "ceil", "half_even", "toward_zero")


def round_fraction(x, mode):
    """Round a rational to an integer under a named rule. Returns (n, exact)."""
    x = Q(x)
    if mode not in ROUNDINGS:
        raise DomainError(f"unknown rounding {mode!r}")
    n, r = divmod(x.numerator, x.denominator)
    if r == 0:
        return n, True
    if mode == "exact":
        raise DomainError("value is not representable at the requested scale")
    if mode == "ceil":
        n += 1
    elif mode == "toward_zero":
        if x < 0:
            n += 1
    elif mode == "half_even":
        twice = 2 * r
        if twice > x.denominator or (twice == x.denominator and n & 1):
            n += 1
    return n, False


class Fixed:
    """A fixed-point value: ``units / scale`` with a declared positive scale.

    Addition needs equal scales. Changing scale is explicit and names its
    rounding rule; the default refuses to lose information.
    """

    __slots__ = ("units", "scale")

    def __init__(self, units, scale):
        require_int(units, "units")
        require_int(scale, "scale")
        if scale < 1:
            raise DomainError("scale must be positive")
        self.units = units
        self.scale = scale

    @classmethod
    def of(cls, value, scale, rounding="exact"):
        n, _ = round_fraction(Q(value) * scale, rounding)
        return cls(n, scale)

    @property
    def value(self):
        return Fraction(self.units, self.scale)

    def rescale(self, scale, rounding="exact"):
        n, _ = round_fraction(Fraction(self.units * scale, self.scale), rounding)
        return Fixed(n, scale)

    def _same(self, o):
        if not isinstance(o, Fixed):
            raise StrictTypeError("Fixed combines only with Fixed")
        if o.scale != self.scale:
            raise DomainError("fixed-point values with different scales")
        return o

    def __add__(self, o):
        return Fixed(self.units + self._same(o).units, self.scale)

    def __sub__(self, o):
        return Fixed(self.units - self._same(o).units, self.scale)

    def __neg__(self):
        return Fixed(-self.units, self.scale)

    def __mul__(self, o):
        if is_int(o):
            return Fixed(self.units * o, self.scale)
        if isinstance(o, Fixed):
            return Fixed(self.units * o.units, self.scale * o.scale)
        raise StrictTypeError("Fixed multiplies by an int or a Fixed")

    __rmul__ = __mul__

    def __eq__(self, o):
        return isinstance(o, Fixed) and self.scale == o.scale and self.units == o.units

    def __lt__(self, o):
        return self.units < self._same(o).units

    def __le__(self, o):
        return self.units <= self._same(o).units

    def __hash__(self):
        return hash((self.units, self.scale))

    def __repr__(self):
        return f"Fixed({self.units}, {self.scale})"


def fits(value, bits, signed=True):
    require_int(value, "value")
    require_int(bits, "bits")
    if bits < 1:
        raise DomainError("a machine width is at least one bit")
    if signed:
        return -(1 << (bits - 1)) <= value < (1 << (bits - 1))
    return 0 <= value < (1 << bits)


def checked(value, bits=64, signed=True):
    """Return value if it fits a machine integer of that width, else raise."""
    if not fits(value, bits, signed):
        raise Overflow(f"{value} does not fit {bits} bits")
    return value


def checked_sum(values, bits=64):
    """Sum with every partial sum checked against the width."""
    total = 0
    for v in values:
        total = checked(total + require_int(v), bits)
    return total


def with_fallback(bounded, exact):
    """Run the bounded computation; on Overflow run the exact one.

    Returns (result, used_fallback). Overflow is never accepted silently.
    """
    try:
        return bounded(), False
    except Overflow:
        return exact(), True
