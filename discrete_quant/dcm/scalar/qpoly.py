"""Univariate polynomials over the rationals, as coefficient tuples.

A polynomial is a tuple of Fractions, lowest degree first, with no trailing
zero; the zero polynomial is the empty tuple. These functions are the
low-level kernel used by the algebraic-number type and by
``dcm.structure.polynomial.Polynomial``.
"""

import math
from fractions import Fraction

from ..core import DomainError, Q


def norm(coeffs):
    out = [Q(c) for c in coeffs]
    while out and out[-1] == 0:
        out.pop()
    return tuple(out)


def degree(p):
    return len(p) - 1  # -1 for the zero polynomial


def add(p, q):
    n = max(len(p), len(q))
    return norm([(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)])


def neg(p):
    return tuple(-c for c in p)


def sub(p, q):
    return add(p, neg(q))


def scale(p, c):
    c = Q(c)
    return norm([a * c for a in p])


def mul(p, q):
    if not p or not q:
        return ()
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] += a * b
    return norm(out)


def divmod_(p, q):
    if not q:
        raise DomainError("polynomial division by zero")
    r = list(p)
    dq = len(q) - 1
    quo = [Fraction(0)] * max(len(p) - dq, 0)
    lead = q[-1]
    while len(r) - 1 >= dq and r:
        k = len(r) - 1 - dq
        c = r[-1] / lead
        quo[k] = c
        for i, b in enumerate(q):
            r[i + k] -= c * b
        r.pop()
        while r and r[-1] == 0:
            r.pop()
    return norm(quo), tuple(r)


def monic(p):
    return scale(p, 1 / p[-1]) if p else ()


def primitive(p):
    """p scaled by a positive rational to coprime integer coefficients.
    The sign of every coefficient is preserved."""
    if not p:
        return ()
    den = math.lcm(*(c.denominator for c in p))
    ints = [c.numerator * (den // c.denominator) for c in p]
    g = math.gcd(*ints)
    return tuple(Fraction(c // g) for c in ints)


def gcd(p, q):
    """Monic greatest common divisor. Remainders are kept primitive, which
    holds coefficient growth to what the inputs require."""
    p, q = primitive(p), primitive(q)
    while q:
        p, q = q, primitive(divmod_(p, q)[1])
    return monic(p)


def derivative(p):
    return norm([i * c for i, c in enumerate(p)][1:])


def evaluate(p, x):
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def compose(p, q):
    """p(q(x))."""
    out = ()
    for c in reversed(p):
        out = add(mul(out, q), (c,))
    return out


def power(p, n):
    out = (Fraction(1),)
    for _ in range(n):
        out = mul(out, p)
    return out


def squarefree(p):
    """The product of the distinct irreducible factors of p, monic."""
    if not p:
        raise DomainError("the zero polynomial has no square-free part")
    g = gcd(p, derivative(p))
    return monic(divmod_(p, g)[0]) if degree(g) > 0 else monic(p)


def sturm(p):
    """Sturm sequence of a square-free polynomial. Each member is scaled by
    a positive constant (to primitive form), which leaves every sign count
    unchanged and keeps the coefficients small."""
    seq = [primitive(p), primitive(derivative(p))]
    while seq[-1]:
        seq.append(primitive(neg(divmod_(seq[-2], seq[-1])[1])))
    seq.pop()
    return seq


def _variations(signs):
    count, last = 0, 0
    for s in signs:
        if s:
            if last and s != last:
                count += 1
            last = s
    return count


def _sign(x):
    return (x > 0) - (x < 0)


def count_roots(seq, lo, hi):
    """Distinct real roots in (lo, hi] of the polynomial heading the Sturm
    sequence. The endpoints must not be roots (callers ensure it)."""
    va = _variations([_sign(evaluate(s, lo)) for s in seq])
    vb = _variations([_sign(evaluate(s, hi)) for s in seq])
    return va - vb


def root_bound(p):
    """B with every real root strictly inside (-B, B)."""
    lead = abs(p[-1])
    return 1 + max((abs(c) / lead for c in p[:-1]), default=Fraction(0))


def isolate(p):
    """Isolating intervals for the distinct real roots of p, in increasing
    order. Each is (lo, hi): either lo == hi, an exact rational root, or an
    interval whose endpoints are not roots and which holds exactly one root."""
    sf = squarefree(p)
    if degree(sf) == 0:
        return []
    seq = sturm(sf)
    bound = root_bound(sf)

    # Bisection with an explicit work list: close roots need many halvings
    # and must not consume the interpreter's call stack.
    out, work = [], [(-bound, bound)]
    while work:
        item = work.pop()
        if item[0] == item[1]:
            out.append(item)
            continue
        lo, hi = item
        n = count_roots(seq, lo, hi)
        if n == 0:
            continue
        if n == 1:
            out.append((lo, hi))
            continue
        mid = (lo + hi) / 2
        if evaluate(sf, mid) == 0:
            eps = (hi - lo) / 4
            while (evaluate(sf, mid - eps) == 0 or evaluate(sf, mid + eps) == 0
                   or count_roots(seq, mid - eps, mid + eps) != 1):
                eps /= 2
            work.extend([(mid + eps, hi), (mid, mid), (lo, mid - eps)])
        else:
            work.extend([(mid, hi), (lo, mid)])
    out.sort()
    return out


def refine(sf, lo, hi):
    """One bisection step of an isolating interval of a square-free sf."""
    if lo == hi:
        return lo, hi
    mid = (lo + hi) / 2
    vm = evaluate(sf, mid)
    if vm == 0:
        return mid, mid
    if _sign(vm) == _sign(evaluate(sf, lo)):
        return mid, hi
    return lo, mid


def resultant(p, q):
    """Resultant of two non-zero polynomials, by the Euclidean recurrence."""
    if not p or not q:
        return Fraction(0)
    res = Fraction(1)
    while True:
        dp, dq = degree(p), degree(q)
        if dq == 0:
            return res * q[0] ** dp
        r = divmod_(p, q)[1]
        if not r:
            return Fraction(0)
        res *= (-1) ** (dp * dq) * q[-1] ** (dp - degree(r))
        # res(q, r) = c**deg(q) * res(q, r / c): continue with a primitive
        # remainder so that coefficients do not grow geometrically
        prim = primitive(r)
        c = r[-1] / prim[-1]
        res *= c ** dq
        p, q = q, prim


def interpolate(points):
    """The polynomial of least degree through distinct-x points [(x, y)]."""
    xs = [Q(x) for x, _ in points]
    if len(set(xs)) != len(xs):
        raise DomainError("interpolation nodes must be distinct")
    table = [Q(y) for _, y in points]
    n = len(xs)
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            table[i] = (table[i] - table[i - 1]) / (xs[i] - xs[i - j])
    out = ()
    for i in range(n - 1, -1, -1):
        out = add(mul(out, (-xs[i], Fraction(1))), (table[i],))
    return out


def squarefree_factors(p):
    """Yun's decomposition: [(f, k)] with p = c * prod f**k, the f monic,
    square-free and pairwise coprime."""
    if not p:
        raise DomainError("the zero polynomial has no factorisation")
    p = monic(p)
    dp = derivative(p)
    a = gcd(p, dp)
    b = divmod_(p, a)[0]
    c = divmod_(dp, a)[0]
    d = sub(c, derivative(b))
    out, k = [], 1
    while degree(b) > 0:
        a = gcd(b, d)
        if degree(a) > 0:
            out.append((a, k))
        b = divmod_(b, a)[0]
        c = divmod_(d, a)[0]
        d = sub(c, derivative(b))
        k += 1
    return out
