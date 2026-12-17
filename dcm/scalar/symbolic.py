"""Typed symbolic expressions.

An expression is an immutable tree with structural equality and hashing, so
shared subexpressions form a DAG. The constructors apply a small set of
sound rewrites (flattening, constant folding, collecting like terms and
non-negative integer powers). Structural equality is therefore sufficient
for semantic equality but not necessary: ``simplify`` is not a decision
procedure.

``evaluate`` returns the most specific exact type available: a Fraction when
the expression is rational, an ``Algebraic`` when it only needs roots, and a
computable ``Real`` when it uses exp, log, sin, cos or pi. Domain
restrictions (division by zero, even roots and logarithms of negatives) are
checked exactly on rational and algebraic values.
"""

from fractions import Fraction

from ..core import DomainError, Q, StrictTypeError, is_int, is_rational
from . import computable
from .algebraic import Algebraic
from .computable import Real

FUNCTIONS = ("exp", "log", "sin", "cos")
ZERO_PRODUCT_BITS = 64   # refinement applied to a lazy factor of an exact zero


class Expr:
    __slots__ = ("key", "_hash")

    def __init__(self, key):
        self.key = key
        self._hash = hash(key)

    def __eq__(self, other):
        return isinstance(other, Expr) and self.key == other.key

    def __hash__(self):
        return self._hash

    def __add__(self, o):
        return add(self, o)

    def __radd__(self, o):
        return add(o, self)

    def __sub__(self, o):
        return add(self, mul(-1, o))

    def __rsub__(self, o):
        return add(o, mul(-1, self))

    def __mul__(self, o):
        return mul(self, o)

    def __rmul__(self, o):
        return mul(o, self)

    def __neg__(self):
        return mul(-1, self)

    def __truediv__(self, o):
        return mul(self, power(o, -1))

    def __rtruediv__(self, o):
        return mul(o, power(self, -1))

    def __pow__(self, n):
        return power(self, n)

    def __repr__(self):
        return _show(self)


class Const(Expr):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = Q(value)
        super().__init__(("const", self.value))


class Sym(Expr):
    __slots__ = ("name",)

    def __init__(self, name):
        if not isinstance(name, str) or not name:
            raise StrictTypeError("a symbol needs a non-empty name")
        self.name = name
        super().__init__(("sym", name))


class Pi(Expr):
    __slots__ = ()

    def __init__(self):
        super().__init__(("pi",))


class Add(Expr):
    __slots__ = ("terms",)

    def __init__(self, terms):
        self.terms = tuple(terms)
        super().__init__(("add",) + tuple(t.key for t in self.terms))


class Mul(Expr):
    __slots__ = ("factors",)

    def __init__(self, factors):
        self.factors = tuple(factors)
        super().__init__(("mul",) + tuple(f.key for f in self.factors))


class Pow(Expr):
    """base ** exponent with a rational exponent. A fractional exponent
    denotes the principal real root."""

    __slots__ = ("base", "exponent")

    def __init__(self, base, exponent):
        self.base = base
        self.exponent = exponent
        super().__init__(("pow", base.key, exponent))


class Fn(Expr):
    __slots__ = ("name", "arg")

    def __init__(self, name, arg):
        if name not in FUNCTIONS:
            raise DomainError(f"unknown function {name!r}")
        self.name = name
        self.arg = arg
        super().__init__(("fn", name, arg.key))


def expr(x):
    if isinstance(x, Expr):
        return x
    if is_rational(x) or isinstance(x, str):
        return Const(x)
    raise StrictTypeError(f"cannot make an expression from {type(x).__name__}")


def _order(e):
    return repr(e.key)


def _split_coeff(e):
    """(rational coefficient, remaining expression or None)."""
    if isinstance(e, Const):
        return e.value, None
    if isinstance(e, Mul) and isinstance(e.factors[0], Const):
        rest = e.factors[1:]
        return e.factors[0].value, rest[0] if len(rest) == 1 else Mul(rest)
    return Fraction(1), e


_TOTAL = {}


def is_total(e):
    """True when e is defined for every real value of its symbols.

    Division, roots and logarithms are partial. A rewrite that deletes a
    partial subexpression (a - a = 0, 0 * a = 0, a**0 = 1) would also delete
    its domain restriction, so those rewrites apply to total expressions
    only; otherwise the term is kept with a zero coefficient and still
    raises DomainError where it is undefined.
    """
    hit = _TOTAL.get(e)
    if hit is None:
        if isinstance(e, Pow):
            ex, b = e.exponent, e.base
            if is_int(ex) and ex >= 0:
                hit = is_total(b)
            elif isinstance(b, Const):
                hit = b.value > 0 or (b.value < 0 and is_int(ex))
            else:
                hit = False
        elif isinstance(e, Fn) and e.name == "log":
            hit = isinstance(e.arg, Const) and e.arg.value > 0
        else:
            hit = all(is_total(c) for c in _children(e))
        _TOTAL[e] = hit
    return hit


def add(*args):
    coeffs, const = {}, Fraction(0)
    stack = [expr(a) for a in reversed(args)]
    while stack:
        e = stack.pop()
        if isinstance(e, Add):
            stack.extend(reversed(e.terms))
            continue
        c, rest = _split_coeff(e)
        if rest is None:
            const += c
        else:
            coeffs[rest] = coeffs.get(rest, Fraction(0)) + c
    terms = [mul(c, r) for r, c in coeffs.items() if c != 0 or not is_total(r)]
    terms.sort(key=_order)
    if const != 0 or not terms:
        terms.insert(0, Const(const))
    return terms[0] if len(terms) == 1 else Add(terms)


def mul(*args):
    powers, const = {}, Fraction(1)
    stack = [expr(a) for a in reversed(args)]
    while stack:
        e = stack.pop()
        if isinstance(e, Mul):
            stack.extend(reversed(e.factors))
        elif isinstance(e, Const):
            const *= e.value
        elif isinstance(e, Pow) and is_int(e.exponent) and e.exponent > 0:
            powers[e.base] = powers.get(e.base, 0) + e.exponent
        else:
            powers[e] = powers.get(e, 0) + 1
    if const == 0 and all(is_total(b) for b in powers):
        return Const(0)
    factors = [b if n == 1 else Pow(b, n) for b, n in powers.items()]
    factors.sort(key=_order)
    if const not in (0, 1) and len(factors) == 1 and isinstance(factors[0], Add):
        # a constant distributes over a sum, so that a - a collects to zero
        return add(*[mul(const, t) for t in factors[0].terms])
    if const != 1 or not factors:
        factors.insert(0, Const(const))
    return factors[0] if len(factors) == 1 else Mul(factors)


def power(base, exponent):
    base = expr(base)
    if isinstance(exponent, Fraction) and exponent.denominator == 1:
        exponent = exponent.numerator
    if not (is_int(exponent) or isinstance(exponent, Fraction)):
        raise StrictTypeError("exponent must be an int or a Fraction")
    if exponent == 1:
        return base
    if is_int(exponent):
        if exponent == 0:
            # the convention x**0 = 1, including 0**0, wherever x is defined
            return Const(1) if is_total(base) else add(1, mul(0, base))
        if isinstance(base, Const):
            if base.value == 0 and exponent < 0:
                raise DomainError("division by zero")
            return Const(base.value ** exponent)
        if isinstance(base, Pow) and is_int(base.exponent) and base.exponent > 0 and exponent > 0:
            return Pow(base.base, base.exponent * exponent)
    return Pow(base, exponent)


def sqrt(x):
    return power(x, Fraction(1, 2))


def exp(x):
    x = expr(x)
    return Const(1) if x == Const(0) else Fn("exp", x)


def log(x):
    x = expr(x)
    return Const(0) if x == Const(1) else Fn("log", x)


def sin(x):
    return Fn("sin", expr(x))


def cos(x):
    return Fn("cos", expr(x))


pi = Pi()


def symbols(names):
    return tuple(Sym(n) for n in names.split())


def free_symbols(e):
    e = expr(e)
    if isinstance(e, Sym):
        return {e.name}
    out = set()
    for child in _children(e):
        out |= free_symbols(child)
    return out


def _children(e):
    if isinstance(e, Add):
        return e.terms
    if isinstance(e, Mul):
        return e.factors
    if isinstance(e, Pow):
        return (e.base,)
    if isinstance(e, Fn):
        return (e.arg,)
    return ()


def subs(e, mapping):
    """Replace symbols (by name or Sym) with expressions or exact values."""
    table = {(k.name if isinstance(k, Sym) else k): expr(v) for k, v in mapping.items()}

    def go(e):
        if isinstance(e, Sym):
            return table.get(e.name, e)
        if isinstance(e, Add):
            return add(*[go(t) for t in e.terms])
        if isinstance(e, Mul):
            return mul(*[go(f) for f in e.factors])
        if isinstance(e, Pow):
            return power(go(e.base), e.exponent)
        if isinstance(e, Fn):
            return {"exp": exp, "log": log, "sin": sin, "cos": cos}[e.name](go(e.arg))
        return e

    return go(expr(e))


def diff(e, var):
    """Formal derivative with respect to a symbol."""
    name = var.name if isinstance(var, Sym) else var

    def go(e):
        if isinstance(e, (Const, Pi)):
            return Const(0)
        if isinstance(e, Sym):
            return Const(1 if e.name == name else 0)
        if isinstance(e, Add):
            return add(*[go(t) for t in e.terms])
        if isinstance(e, Mul):
            out = []
            for i, f in enumerate(e.factors):
                out.append(mul(go(f), *(e.factors[:i] + e.factors[i + 1:])))
            return add(*out)
        if isinstance(e, Pow):
            return mul(e.exponent, power(e.base, e.exponent - 1), go(e.base))
        if isinstance(e, Fn):
            inner = go(e.arg)
            if e.name == "exp":
                return mul(e, inner)
            if e.name == "log":
                return mul(power(e.arg, -1), inner)
            if e.name == "sin":
                return mul(cos(e.arg), inner)
            return mul(-1, sin(e.arg), inner)
        raise StrictTypeError(f"cannot differentiate {type(e).__name__}")

    return go(expr(e))


def _rank(v):
    return 2 if isinstance(v, Real) else 1 if isinstance(v, Algebraic) else 0


def _narrow(v):
    if isinstance(v, Algebraic) and v.is_rational:
        return v.as_fraction()
    return v


def _pow_value(base, exponent):
    if is_int(exponent):
        if exponent < 0 and not isinstance(base, Real):
            zero = base == 0 if isinstance(base, Fraction) else base.sign() == 0
            if zero:
                raise DomainError("division by zero")
        return base ** exponent
    num, den = exponent.numerator, exponent.denominator
    if isinstance(base, Real):
        if den == 2:
            return computable.sqrt(base) ** num
        return computable.exp(computable.log(base) * exponent)
    return Algebraic.of(base).nth_root(den) ** num


def evaluate(e, env=None):
    """Exact value of a closed expression: Fraction, Algebraic or Real."""
    env = {(k.name if isinstance(k, Sym) else k): v for k, v in (env or {}).items()}

    def go(e):
        if isinstance(e, Const):
            return e.value
        if isinstance(e, Pi):
            return computable.pi
        if isinstance(e, Sym):
            if e.name not in env:
                raise DomainError(f"no value for symbol {e.name!r}")
            v = env[e.name]
            if isinstance(v, (Algebraic, Real)):
                return v
            return Q(v)
        if isinstance(e, Add):
            vals = [go(t) for t in e.terms]
            return _fold(vals, lambda a, b: a + b)
        if isinstance(e, Mul):
            vals = [go(f) for f in e.factors]   # every factor is checked for its domain
            if any(isinstance(v, Fraction) and v == 0 for v in vals):
                lazy = [v for v in vals if isinstance(v, Real)]
                if not lazy:
                    return Fraction(0)          # an exact zero times defined exact values
                # Whether a lazy real is defined cannot always be decided.
                # Refine far enough to expose an evident violation, and keep
                # the product lazy so the obligation stays with the result.
                for v in lazy:
                    v.enclose(ZERO_PRODUCT_BITS)
            return _fold(vals, lambda a, b: a * b)
        if isinstance(e, Pow):
            return _narrow(_pow_value(go(e.base), e.exponent))
        if isinstance(e, Fn):
            v = go(e.arg)
            if e.name == "log" and not isinstance(v, Real):
                positive = v > 0 if isinstance(v, Fraction) else v.sign() > 0
                if not positive:
                    raise DomainError("log of a non-positive number")
            return getattr(computable, e.name)(Real.of(v))
        raise StrictTypeError(f"cannot evaluate {type(e).__name__}")

    return go(expr(e))


def _fold(vals, op):
    vals = sorted(vals, key=_rank)  # combine exact values first
    acc = vals[0]
    for v in vals[1:]:
        if isinstance(v, Real) and not isinstance(acc, Real):
            acc = Real.of(acc)
        acc = _narrow(op(acc, v)) if not isinstance(v, Real) else op(acc, v)
    return acc


def _show(e):
    if isinstance(e, Const):
        return str(e.value)
    if isinstance(e, Sym):
        return e.name
    if isinstance(e, Pi):
        return "pi"
    if isinstance(e, Add):
        return "(" + " + ".join(_show(t) for t in e.terms) + ")"
    if isinstance(e, Mul):
        return "*".join(_show(f) for f in e.factors)
    if isinstance(e, Pow):
        return f"{_show(e.base)}**({e.exponent})"
    return f"{e.name}({_show(e.arg)})"
