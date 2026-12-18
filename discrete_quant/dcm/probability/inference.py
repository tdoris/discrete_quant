"""Exact inference on factor graphs, weighted model counting and
interventions on discrete Bayesian networks.

A factor is a ``Tensor`` whose axes are variable names. Inference is a sum
of products, so the same variable-elimination routine gives marginal
weights (non-negative rationals), model counts (counting semiring), the
value of the most probable assignment (max-product) and satisfiability
(Boolean). Exact inference is exponential in the size of the largest
intermediate factor; the elimination order controls that size and can be
supplied.
"""

from fractions import Fraction
from itertools import product

from ..core import DimensionError, DomainError, Q, require_int
from ..scalar import semiring as sr_mod
from ..structure.tensor import Tensor, contract
from ..structure.weighted import Distribution


def eliminate(factors, keep=(), sr=sr_mod.RATIONAL, order=None):
    """Sum out every variable not in ``keep``. Returns a Tensor on ``keep``
    or a scalar when ``keep`` is empty."""
    factors = list(factors)
    keep = tuple(keep)
    if not factors:
        raise DimensionError("no factors")
    every = []
    for f in factors:
        for a in f.axes:
            if a not in every:
                every.append(a)
    hidden = [v for v in every if v not in keep]
    if order is not None:
        if sorted(map(repr, order)) != sorted(map(repr, hidden)):
            raise DomainError("order must list exactly the variables to eliminate")
        hidden = list(order)
    else:
        hidden = _min_degree_order(factors, hidden)
    scalars = []
    for v in hidden:
        touching = [f for f in factors if v in f.axes]
        rest = [f for f in factors if v not in f.axes]
        out_axes = []
        for f in touching:
            for a in f.axes:
                if a != v and a not in out_axes:
                    out_axes.append(a)
        merged = contract(touching, out_axes, sr)
        if out_axes:
            rest.append(merged)
        else:
            scalars.append(merged)
        factors = rest
    scale = sr.product(scalars)
    if not keep:
        return sr.mul(scale, sr.product(contract([f], (), sr) for f in factors)) if factors else scale
    if not factors:
        raise DimensionError("kept variables do not appear in any factor")
    out = contract(factors, keep, sr)
    return out.map(lambda x: sr.mul(scale, x), zero=sr.zero) if scalars else out


def _min_degree_order(factors, hidden):
    """Greedy order: eliminate the variable whose merged factor is smallest."""
    scopes = [set(f.axes) for f in factors]
    left, order = list(hidden), []
    while left:
        def cost(v):
            merged = set().union(*[s for s in scopes if v in s]) if any(v in s for s in scopes) else set()
            return (len(merged), left.index(v))
        v = min(left, key=cost)
        merged = set().union(*[s for s in scopes if v in s]) - {v}
        scopes = [s for s in scopes if v not in s] + ([merged] if merged else [])
        order.append(v)
        left.remove(v)
    return order


def most_probable(factors, cardinalities):
    """(assignment, value) maximising the product of the factors, by
    max-product elimination and sequential decoding. Ties are broken toward
    the smallest value of each variable in the order given."""
    sr = sr_mod.MAX_PRODUCT
    factors = list(factors)
    best = eliminate(factors, (), sr)
    # ``scale`` carries the factors that have become constants, so no
    # placeholder axis is ever invented.
    assignment, current, scale = {}, list(factors), sr.one
    for var, card in cardinalities.items():
        for value in range(card):
            trial = [_fix(f, var, value) for f in current]
            tensors = [t for t in trial if isinstance(t, Tensor)]
            const = sr.mul(scale, sr.product(t for t in trial if not isinstance(t, Tensor)))
            val = sr.mul(const, eliminate(tensors, (), sr)) if tensors else const
            if val == best:
                assignment[var] = value
                current, scale = tensors, const
                break
        else:
            raise DomainError("decoding failed")  # unreachable
    return assignment, best


def _fix(f, var, value):
    return f.slice(**{var: value}) if var in f.axes else f


def model_count(n_vars, clauses, weights=None):
    """Weighted model count of a CNF formula.

    Variables are 1..n_vars; a clause is a list of non-zero ints, negative
    for a negated literal. ``weights`` maps a literal to a weight (default 1
    for every literal), so with no weights the result is the number of
    satisfying assignments."""
    require_int(n_vars, "n_vars")
    weights = weights or {}
    exact_count = all(isinstance(w, int) for w in weights.values())
    sr = sr_mod.COUNTING if exact_count else sr_mod.NONNEG_RATIONAL
    conv = (lambda x: x) if exact_count else Q
    factors = []
    for v in range(1, n_vars + 1):
        factors.append(Tensor((v,), (2,), [conv(weights.get(-v, 1)), conv(weights.get(v, 1))],
                              sr.zero))
    for clause in clauses:
        vs = sorted({abs(l) for l in clause})
        if not vs or any(l == 0 or abs(l) > n_vars for l in clause):
            raise DomainError("bad clause")
        data = []
        for assign in product((0, 1), repeat=len(vs)):
            val = dict(zip(vs, assign))
            sat = any(val[abs(l)] == (1 if l > 0 else 0) for l in clause)
            data.append(sr.one if sat else sr.zero)
        factors.append(Tensor(tuple(vs), (2,) * len(vs), data, sr.zero))
    return eliminate(factors, (), sr)


class BayesNet:
    """A discrete Bayesian network with integer conditional weight tables.

    ``add(name, cardinality, parents, table)``: ``table`` maps each tuple of
    parent values to a list of non-negative weights over the variable's
    values (they need not be normalised; each row is normalised exactly).
    """

    def __init__(self):
        self.card = {}
        self.parents = {}
        self.tables = {}

    def add(self, name, cardinality, parents=(), table=None):
        if name in self.card:
            raise DomainError(f"duplicate variable {name!r}")
        parents = tuple(parents)
        for p in parents:
            if p not in self.card:
                raise DomainError(f"parent {p!r} must be added before {name!r}")
        expected = set(product(*[range(self.card[p]) for p in parents]))
        table = {tuple(k) if isinstance(k, (tuple, list)) else (k,): v for k, v in (table or {}).items()}
        if not parents and () not in table and len(table) == 0:
            raise DomainError("a table is required")
        if set(table) != expected:
            raise DomainError(f"table for {name!r} must have one row per parent assignment")
        rows = {}
        for key, row in table.items():
            row = [Q(x) for x in row]
            if len(row) != cardinality or any(x < 0 for x in row) or sum(row) == 0:
                raise DomainError(f"bad row {key!r} for {name!r}")
            total = sum(row)
            rows[key] = [x / total for x in row]
        self.card[name] = cardinality
        self.parents[name] = parents
        self.tables[name] = rows
        return self

    def _assignment(self, values):
        """Validate {variable: value}: known names, values in range."""
        values = dict(values)
        for name, val in values.items():
            if name not in self.card:
                raise DomainError(f"unknown variable {name!r}")
            require_int(val, "value")
            if not 0 <= val < self.card[name]:
                raise DomainError(f"value {val} is outside the range of {name!r}")
        return values

    def factors(self):
        out = []
        for name, parents in self.parents.items():
            axes = parents + (name,)
            shape = [self.card[a] for a in axes]
            data = {}
            for key, row in self.tables[name].items():
                for v, p in enumerate(row):
                    if p:
                        data[key + (v,)] = p
            out.append(Tensor(axes, shape, data, Fraction(0)))
        return out

    def marginal(self, variables, evidence=None):
        """Exact distribution of ``variables`` given ``evidence`` {var: value}.
        Outcomes are tuples in the order of ``variables``."""
        variables = tuple(variables)
        evidence = self._assignment(evidence or {})
        unknown = [v for v in variables if v not in self.card]
        if unknown:
            raise DomainError(f"unknown variables {unknown!r}")
        if set(variables) & set(evidence):
            raise DomainError("a queried variable is also in the evidence")
        factors = []
        const = Fraction(1)
        for f in self.factors():
            for var, val in evidence.items():
                if isinstance(f, Tensor) and var in f.axes:
                    f = f.slice(**{var: val})
            if isinstance(f, Tensor):
                factors.append(f)
            else:
                const *= f
        if not variables:
            raise DomainError("no variables queried")
        table = eliminate(factors, variables, sr_mod.RATIONAL)
        weights = {idx: v * const for idx, v in table.items()}
        if not weights:
            raise DomainError("the evidence has probability zero")
        full = {idx: weights.get(idx, Fraction(0)) for idx in table.indices()}
        return Distribution(full)

    def probability(self, evidence):
        """Probability of an assignment to some of the variables."""
        evidence = self._assignment(evidence)
        factors, const = [], Fraction(1)
        for f in self.factors():
            for var, val in evidence.items():
                if isinstance(f, Tensor) and var in f.axes:
                    f = f.slice(**{var: val})
            if isinstance(f, Tensor):
                factors.append(f)
            else:
                const *= f
        return const * (eliminate(factors, (), sr_mod.RATIONAL) if factors else Fraction(1))

    def do(self, interventions):
        """The network after setting variables by intervention: each
        intervened variable loses its parents and takes its value with
        probability one. Conditioning observes; this acts."""
        interventions = self._assignment(interventions)
        out = BayesNet()
        for name in self.card:
            if name in interventions:
                val = interventions[name]
                out.add(name, self.card[name], (), {(): [int(v == val) for v in range(self.card[name])]})
            else:
                out.add(name, self.card[name], self.parents[name], self.tables[name])
        return out
