"""Compiled summaries: one contract, its laws, and several instances.

A *summary* replaces a dataset D by a smaller state T(D) from which a
declared family of queries can still be answered:

    f(D) = g_f(T(D))        for every query f in the family F.

The augmented Gram matrix is the instance the rest of this package is
built on (F = every affine squared-error objective). This module states
the contract in general, so that other summaries can be written against
it and tested by the same laws. None of this is new mathematics: it is
the vocabulary of sufficient statistics, monoid homomorphisms, mergeable
summaries and algebraic aggregation, written down as an interface.

The contract (``Summary``)
--------------------------

    observation   what one observation is (a description)
    identity()    the state of the empty dataset
    lift(x)       the state of the dataset holding only x
    combine(a, b) the state of the two datasets together
    remove(s, x)  optional, unordered summaries: the state without one
                  occurrence of x
    remove_first(s, x), remove_last(s, x)
                  optional, ordered summaries: the state without its first
                  or its last observation, which must be x
    queries       name -> Query(answer, direct): ``answer(state, *args)``
                  reads the state; ``direct(data, *args)`` is the same
                  question asked of the raw data, used as the oracle
    exactness     EXACT or APPROXIMATE
    ordered       whether the order of observations is part of the data
    complexity    size of the state and cost of the operations (text)

``compile(data)`` folds ``lift`` over the data with ``combine``.

Laws
----

For an unordered summary a dataset is a multiset, and the laws are:

    L1  identity        combine(identity, s) = s = combine(s, identity)
    L2  associativity   combine(a, combine(b, c)) = combine(combine(a, b), c)
    L3  commutativity   combine(a, b) = combine(b, a)
    L4  homomorphism    T(A + B) = combine(T(A), T(B))   (+ is multiset union)
    L5  preservation    answer(T(D)) = direct(D) for every declared query
    L6  removal         remove(T(A + {x}), x) = T(A)     (if remove is given)
                        ordered: remove_first(T([x] + A), x) = T(A) and
                        remove_last(T(A + [x]), x) = T(A), where given

L1, L2 and L4 say T is a monoid homomorphism from datasets to states; with
L3 the result does not depend on how the data was partitioned or in what
order the parts arrived. L5 is the reason for having the summary.

For an *ordered* summary a dataset is a sequence, + is concatenation, and
L3 is not required: ``combine(a, b)`` means "a, then b". Such a state
usually has to carry its boundary (first and last observation) so that
the junction between two blocks can be accounted for. Removal from the
middle of a sequence is not an operation of the contract: only an end can
be taken off, and an ordered summary says which with ``remove_first`` and
``remove_last``.

An APPROXIMATE summary is one for which some law holds only up to an
error. It must say so; ``check_laws`` reports the violations it finds
rather than hiding them, and nothing downstream may treat its answers as
exact.

Mergeable is not the same as invertible. ``combine`` needs no inverse.
Where ``remove`` exists it is only meaningful for an observation that is
in the dataset; a state cannot in general tell whether it was. The
instances below say what each one can detect.

``check_laws`` tests these laws on given datasets. A pass is evidence on
those datasets, not a proof: it is a finite test, and nothing here proves a
law for all data. (The laws of the Gram instance that are theorems are in
``formal/``.) What it could not test on the datasets given, it lists in
the ``untested`` attribute of its result rather than counting as passed.

Refusals. ``answer`` and ``direct`` must agree on whether a question can
be answered at all. If one returns a value and the other raises a
``DcmError``, that is a violation of L5 in either direction: an ``answer``
that invents a value where the data has none is as wrong as one that
refuses a good question. When both refuse, the classes of the two errors
are not compared: the state and the data notice a bad request by
different means, and only the fact of refusal is part of the contract. An
exception that is not a ``DcmError`` is a defect and is not caught.

Dataset equivalence
-------------------

A summary induces an equivalence: D ~ D' when T(D) = T(D'). L5 says every
declared query is constant on a class. Two consequences are checkable:

* A query that takes different values on two equivalent datasets is not a
  function of the state, so no ``answer`` for it can exist. ``separates``
  looks for such a witness; the tests carry concrete ones.
* A summary S *refines* R on some datasets when S-equivalent implies
  R-equivalent there (S remembers at least as much). ``refines`` tests
  this on given datasets.

No claim is made that any state here is the smallest that preserves its
queries, or that it compresses optimally. The Gram state, for example,
has integer entries whose width grows with the data.

Instances
---------

    gram(columns)        exact, unordered, removal checked for consistency
    histogram()          exact, unordered, removal exact and detected
    power_sums(degree)   exact, unordered, removal undetected
    extremes()           exact, unordered, no removal possible
    transitions()        exact, ordered: combine is concatenation
    runs()               exact, ordered, removal at either end, detected
    float_moments()      approximate: float sums, laws hold up to rounding
"""

import inspect
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import permutations

from ..core import DcmError, DomainError, Q, StrictTypeError, is_int
from .sufficient import Gram

EXACT = "exact"
APPROXIMATE = "approximate"


class UnsupportedQuery(DcmError, KeyError):
    """The query is not in the summary's declared family."""


class NotRemovable(DcmError, TypeError):
    """The summary has no removal, or the observation is not in the data."""


@dataclass(frozen=True)
class Query:
    """A declared query: ``answer`` reads a state, ``direct`` reads the raw
    data. They must agree on every dataset (law L5)."""

    answer: object
    direct: object
    doc: str = ""


@dataclass(frozen=True)
class Summary:
    name: str
    observation: str
    identity: object
    lift: object
    combine: object
    queries: dict
    exactness: str = EXACT
    ordered: bool = False
    remove: object = None
    complexity: str = ""
    notes: str = ""
    equal: object = field(default=None, compare=False)
    remove_first: object = None
    remove_last: object = None

    def __post_init__(self):
        if self.exactness not in (EXACT, APPROXIMATE):
            raise DomainError("exactness is 'exact' or 'approximate'")
        if self.ordered and self.remove is not None:
            raise DomainError("an ordered summary removes at an end: declare remove_first or "
                              "remove_last, not remove")
        if not self.ordered and (self.remove_first is not None or self.remove_last is not None):
            raise DomainError("remove_first and remove_last belong to ordered summaries")

    @property
    def removable(self):
        return any(f is not None for f in (self.remove, self.remove_first, self.remove_last))

    def compile(self, data):
        """The state of a dataset: a left fold of ``lift`` with ``combine``."""
        state = self.identity()
        for x in data:
            state = self.combine(state, self.lift(x))
        return state

    def merge(self, states):
        out = self.identity()
        for s in states:
            out = self.combine(out, s)
        return out

    def without(self, state, x, end=None):
        """The state without one occurrence of ``x``. For an ordered
        summary ``end`` is "first" or "last"."""
        if self.ordered:
            if end not in ("first", "last"):
                raise DomainError("an ordered summary removes at an end: 'first' or 'last'")
            remove = self.remove_first if end == "first" else self.remove_last
        else:
            if end is not None:
                raise DomainError("an unordered summary has no ends")
            remove = self.remove
        if remove is None:
            raise NotRemovable(f"{self.name} does not support this removal")
        return remove(state, x)

    def query(self, state, name, *args):
        if name not in self.queries:
            raise UnsupportedQuery(f"{self.name} does not declare the query {name!r}; "
                                   f"it declares {sorted(self.queries)}")
        return self.queries[name].answer(state, *args)

    def same(self, a, b):
        """Whether two states are equal (the summary's notion, if it has
        one; plain equality otherwise)."""
        return self.equal(a, b) if self.equal is not None else a == b

    def equivalent(self, d1, d2):
        """Whether two datasets have the same state, so that no declared
        query can tell them apart."""
        return self.same(self.compile(d1), self.compile(d2))


# ---- the laws, as tests -----------------------------------------------------


@dataclass(frozen=True)
class Violation:
    law: str
    detail: str


class LawReport(list):
    """The violations ``check_laws`` found, as a list (empty when there
    were none), with ``untested``: what the given datasets and arguments
    did not exercise. An empty report with a non-empty ``untested`` is not
    a pass for those laws. The list covers the gaps the checker can see
    (no datasets, datasets too short for a law, queries without
    arguments); it cannot say that the datasets given were varied enough."""

    def __init__(self, violations=(), untested=()):
        super().__init__(violations)
        self.untested = tuple(untested)


def _outcome(fn, *args):
    """(True, value) or (False, the DcmError raised)."""
    try:
        return True, fn(*args)
    except DcmError as exc:
        return False, exc


def check_laws(summary, datasets, query_args=None, max_permutations=6):
    """Test the laws on the given datasets (lists of observations). Returns
    a ``LawReport``: the list of violations found, empty when there were
    none on these datasets, with what was not tested in ``.untested``.
    This is a finite test, not a proof.

    ``query_args`` maps a query name to a list of argument tuples; queries
    without an entry are asked with no arguments, and skipped if they need
    some (L5 is then untested for them, and listed as such).

    A refusal (``DcmError``) by ``answer`` and not ``direct``, or the
    reverse, violates L5; see "Refusals" in the module documentation."""
    s, out, untested = summary, [], []
    query_args = query_args or {}

    def bad(law, detail):
        out.append(Violation(law, detail))

    datasets = [list(d) for d in datasets]
    if not datasets:
        untested.append("every law: no dataset was given")
    elif not any(datasets):
        untested.append("L4 homomorphism: every dataset is empty, so only the empty split was tried")
    if not any(len(d) >= 3 for d in datasets):
        untested.append("L2 associativity: no dataset has three observations")
    if not s.ordered and not any(len(d) >= 2 for d in datasets):
        untested.append("L3 commutativity: no dataset has two observations to reorder")
    if s.removable and not any(datasets):
        untested.append("L6 removal: every dataset is empty")
    for name, q in s.queries.items():
        if name not in query_args and _needs_arguments(q.direct):
            untested.append(f"L5 preservation of {name!r}: it needs arguments and none were given")
    states = [s.compile(d) for d in datasets]
    e = s.identity()
    for d, t in zip(datasets, states):
        if not (s.same(s.combine(e, t), t) and s.same(s.combine(t, e), t)):
            bad("L1 identity", f"on {_short(d)}")
        for cut in {0, len(d) // 3, len(d) // 2, len(d)}:
            a, b = d[:cut], d[cut:]
            if not s.same(s.combine(s.compile(a), s.compile(b)), t):
                bad("L4 homomorphism", f"split at {cut} of {_short(d)}")
        if len(d) >= 3:
            i, j = len(d) // 3, 2 * len(d) // 3
            a, b, c = s.compile(d[:i]), s.compile(d[i:j]), s.compile(d[j:])
            if not s.same(s.combine(a, s.combine(b, c)), s.combine(s.combine(a, b), c)):
                bad("L2 associativity", f"on {_short(d)}")
        if not s.ordered:
            for k, perm in enumerate(_orders(d, max_permutations)):
                if not s.same(s.compile(perm), t):
                    bad("L3 commutativity", f"reordering {_short(d)}")
                    break
        for name, q in s.queries.items():
            if name not in query_args and _needs_arguments(q.direct):
                continue
            for args in query_args.get(name, [()]):
                # evaluated separately: a refusal by one side only is a violation either way
                answered, got = _outcome(q.answer, t, *args)
                defined, want = _outcome(q.direct, list(d), *args)
                if answered and not defined:
                    bad("L5 preservation", f"{name}{args} on {_short(d)}: the state answered "
                                           f"{got!r} where the data has no answer ({want!r})")
                elif defined and not answered:
                    bad("L5 preservation", f"{name}{args} on {_short(d)}: the state refused "
                                           f"({got!r}) where the data gives {want!r}")
                elif answered and got != want:
                    bad("L5 preservation", f"{name}{args} on {_short(d)}: {got!r} != {want!r}")
        if not d:
            continue
        if s.ordered:
            removals = [("first", s.remove_first, 0, d[1:]), ("last", s.remove_last, len(d) - 1, d[:-1])]
        else:
            removals = [("", s.remove, idx, d[:idx] + d[idx + 1:])
                        for idx in sorted({0, len(d) - 1, len(d) // 2})]
        for end, remove, idx, rest in removals:
            if remove is None:
                continue
            what = f"removing the {end} observation {d[idx]!r}" if end else f"removing {d[idx]!r}"
            removed, got = _outcome(remove, t, d[idx])
            if not removed:
                bad("L6 removal", f"{what} from {_short(d)} raised {got!r}")
            elif not s.same(got, s.compile(rest)):
                bad("L6 removal", f"{what} from {_short(d)} does not give the state of the rest")
    return LawReport(out, untested)


def _needs_arguments(direct):
    try:
        params = list(inspect.signature(direct).parameters.values())[1:]
    except (TypeError, ValueError):
        return False
    return any(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
               for p in params)


def _orders(d, limit):
    d = list(d)
    yield d[::-1]
    yield d[1:] + d[:1]
    if len(d) <= 4:
        for k, p in enumerate(permutations(d)):
            if k >= limit:
                break
            yield list(p)


def _short(d):
    text = repr(list(d))
    return text if len(text) <= 60 else text[:57] + "..."


def separates(summary, d1, d2, direct, *args):
    """A witness that ``direct`` is not a function of the state: True when
    the two datasets have the same state and different values of the
    query. Such a query cannot be added to the summary."""
    return summary.equivalent(d1, d2) and direct(list(d1), *args) != direct(list(d2), *args)


def refines(fine, coarse, datasets):
    """Whether, among the given datasets, equal states under ``fine`` imply
    equal states under ``coarse``. Returns (True, None) or (False, (d, d'))
    with a pair that ``fine`` identifies and ``coarse`` tells apart."""
    for i, d1 in enumerate(datasets):
        for d2 in datasets[i + 1:]:
            if fine.equivalent(d1, d2) and not coarse.equivalent(d1, d2):
                return False, (d1, d2)
    return True, None


# ---- helpers for exact values -----------------------------------------------


def _value(x):
    if isinstance(x, bool) or not isinstance(x, (int, Fraction)):
        raise StrictTypeError(f"an observation must be an int or a Fraction, got {type(x).__name__}")
    return x


def _need(n, least=1):
    if n < least:
        raise DomainError("the dataset is too small for this query")


def _mean(data):
    _need(len(data))
    return Q(sum(data)) / len(data)


def _variance(data):
    _need(len(data))
    m = _mean(data)
    return sum(((Q(x) - m) ** 2 for x in data), Fraction(0)) / len(data)


def _quantile_position(n, level):
    """The index, from 0, of the lower empirical quantile: the smallest
    value v with at least level * n observations <= v."""
    level = Q(level)
    if not 0 < level <= 1:
        raise DomainError("a quantile level lies in (0, 1]")
    need = level * n
    k = need.numerator // need.denominator
    return (k if k * need.denominator == need.numerator else k + 1) - 1


def _quantile(data, level):
    _need(len(data))
    return sorted(data)[_quantile_position(len(data), level)]


# ---- gram -------------------------------------------------------------------


def gram(columns):
    """The augmented Gram matrix of rows of ``columns`` values (an int or a
    ``Schema``). Queries: every first and second moment, and through them
    every affine least-squares fit.

    Removal subtracts and then checks that what is left is still a
    possible state. That catches some removals of rows that were never
    added, not all: see ``tests/test_summary.py`` for one it cannot see."""
    k = columns if is_int(columns) else len(columns.fields)

    def lift(row):
        return Gram.of([list(row)], None if is_int(columns) else columns)

    def remove(state, row):
        if state.n < 1:
            raise NotRemovable("the dataset is empty")
        try:
            return state - lift(row)
        except DomainError as exc:
            raise NotRemovable(f"that row cannot have been in the data: {exc}") from exc

    def rows(data):
        return [[Q(v) for v in r] for r in data]

    def cross(data, i, j):
        return sum((r[i] * r[j] for r in rows(data)), Fraction(0))

    def direct_cov(data, i, j):
        _need(len(data))
        mi, mj = _mean([r[i] for r in data]), _mean([r[j] for r in data])
        return sum(((Q(r[i]) - mi) * (Q(r[j]) - mj) for r in data), Fraction(0)) / len(data)

    def direct_slope(data, y, x):
        v = direct_cov(data, x, x)
        if v == 0:
            raise DomainError("the regressor is constant")
        return direct_cov(data, x, y) / v

    def slope(state, y, x):
        _need(state.n)
        v = state.covariance(x, x)
        if v == 0:
            raise DomainError("the regressor is constant")
        return state.covariance(x, y) / v

    def covariance(state, i, j):
        _need(state.n)
        return state.covariance(i, j)

    def mean(state, i):
        _need(state.n)
        return state.mean(i)

    return Summary(
        name=f"gram({k})", observation=f"a row of {k} exact numbers",
        identity=lambda: Gram(columns), lift=lift, combine=lambda a, b: a + b, remove=remove,
        queries={
            "count": Query(lambda s: s.n, len),
            "sum": Query(lambda s, i: Q(s.sums[i]), lambda d, i: sum((r[i] for r in rows(d)), Fraction(0))),
            "cross": Query(lambda s, i, j: Q(s.cross[i][j]), cross),
            "mean": Query(mean, lambda d, i: _mean([r[i] for r in d])),
            "covariance": Query(covariance, direct_cov, "population covariance"),
            "slope": Query(slope, direct_slope, "least-squares slope of column y on column x"),
        },
        complexity=f"state: 1 + {k} + {k}({k}+1)/2 numbers; lift and combine O({k}^2); "
                   "entries grow by about log2(n) bits beyond twice the input width",
        notes="every query that is a function of the first and second moments is supported; "
              "medians, quantiles, higher moments and anything depending on order are not")


# ---- histogram --------------------------------------------------------------


def histogram():
    """The multiset of values, as counts. Not a quadratic summary: it keeps
    the whole empirical distribution and forgets only the order. Queries:
    counts, quantiles, the median, the mode, extremes, the empirical
    distribution function, and every moment.

    The state has one entry per distinct value, so it is compact only when
    values repeat (prices on a tick grid, categories, small integers).

    Removal is exact and is refused when the value is not present."""

    def lift(x):
        return _Histogram({_value(x): 1})

    def combine(a, b):
        counts = Counter(a.counts)
        counts.update(b.counts)
        return _Histogram(counts)

    def remove(state, x):
        if state.counts.get(x, 0) < 1:
            raise NotRemovable(f"{x!r} is not in the data")
        counts = Counter(state.counts)
        counts[x] -= 1
        if counts[x] == 0:
            del counts[x]
        return _Histogram(counts)

    def quantile(state, level):
        _need(state.n)
        position, seen = _quantile_position(state.n, level), 0
        for v in sorted(state.counts):
            seen += state.counts[v]
            if seen > position:
                return v

    def mode(state):
        _need(state.n)
        top = max(state.counts.values())
        return min(v for v, c in state.counts.items() if c == top)

    def direct_mode(data):
        _need(len(data))
        c = Counter(data)
        top = max(c.values())
        return min(v for v in c if c[v] == top)

    def moment(state, order):
        _need(state.n)
        return sum((Q(v) ** order * c for v, c in state.counts.items()), Fraction(0)) / state.n

    def extreme(pick):
        def f(state):
            _need(state.n)
            return pick(state.counts)
        return f

    def direct_extreme(pick):
        def f(data):
            _need(len(data))
            return pick(data)
        return f

    return Summary(
        name="histogram", observation="one exact number (or any hashable, ordered value)",
        identity=lambda: _Histogram({}), lift=lift, combine=combine, remove=remove,
        queries={
            "count": Query(lambda s: s.n, len),
            "count_of": Query(lambda s, v: s.counts.get(v, 0), lambda d, v: d.count(v)),
            "distinct": Query(lambda s: len(s.counts), lambda d: len(set(d))),
            "cdf": Query(lambda s, v: sum(c for u, c in s.counts.items() if u <= v),
                         lambda d, v: sum(1 for u in d if u <= v), "number of observations <= v"),
            "quantile": Query(quantile, _quantile, "lower empirical quantile"),
            "median": Query(lambda s: quantile(s, Fraction(1, 2)), lambda d: _quantile(d, Fraction(1, 2))),
            "mode": Query(mode, direct_mode, "most frequent value; the smallest on a tie"),
            "min": Query(extreme(min), direct_extreme(min)),
            "max": Query(extreme(max), direct_extreme(max)),
            "moment": Query(moment, lambda d, order: _moment(d, order), "raw moment of any order"),
        },
        complexity="state: one count per distinct value; lift O(1), combine O(distinct values), "
                   "quantile O(d log d)",
        notes="any query that depends on the order of the observations is unsupported")


def _moment(data, order):
    _need(len(data))
    return sum((Q(x) ** order for x in data), Fraction(0)) / len(data)


class _Histogram:
    __slots__ = ("counts", "n")

    def __init__(self, counts):
        self.counts = dict(counts)
        self.n = sum(self.counts.values())

    def __eq__(self, other):
        return isinstance(other, _Histogram) and self.counts == other.counts

    def __hash__(self):
        return hash(frozenset(self.counts.items()))

    def __repr__(self):
        return f"Histogram({dict(sorted(self.counts.items()))})"


# ---- power sums -------------------------------------------------------------


def power_sums(degree):
    """(n, sum x, sum x^2, ..., sum x^degree) of one variable: the moments
    of order up to ``degree``. With degree 2 this is the Gram of one
    column; higher degrees are not quadratic. Queries: raw and central
    moments up to the degree.

    Removal subtracts the powers of x. It cannot tell whether x was in the
    data: removing a value that was never added gives a state without
    complaint, and that state may belong to no dataset."""
    if not is_int(degree) or degree < 1:
        raise DomainError("degree must be a positive integer")

    def lift(x):
        x = _value(x)
        return tuple(x ** j for j in range(degree + 1))

    def combine(a, b):
        return tuple(u + v for u, v in zip(a, b))

    def remove(state, x):
        if state[0] < 1:
            raise NotRemovable("the dataset is empty")
        return tuple(u - v for u, v in zip(state, lift(x)))

    def order_ok(order):
        if not is_int(order) or not 0 <= order <= degree:
            raise UnsupportedQuery(f"moments above order {degree} are not in this summary")

    def moment(state, order):
        order_ok(order)
        _need(state[0])
        return Q(state[order]) / state[0]

    def central(state, order):
        order_ok(order)
        _need(state[0])
        n, m = state[0], Q(state[1]) / state[0]
        total, binom = Fraction(0), 1
        for j in range(order + 1):          # sum_j C(order, j) (-m)^(order-j) sum x^j
            total += binom * (-m) ** (order - j) * state[j]
            binom = binom * (order - j) // (j + 1)
        return total / n

    def direct_central(data, order):
        order_ok(order)
        m = _mean(data)
        return sum(((Q(x) - m) ** order for x in data), Fraction(0)) / len(data)

    def direct_moment(data, order):
        order_ok(order)
        return _moment(data, order)

    return Summary(
        name=f"power_sums({degree})", observation="one exact number",
        identity=lambda: (0,) * (degree + 1), lift=lift, combine=combine, remove=remove,
        queries={
            "count": Query(lambda s: s[0], len),
            "moment": Query(moment, direct_moment, "raw moment"),
            "central_moment": Query(central, direct_central),
        },
        complexity=f"state: {degree + 1} integers; the j-th grows to about j times the input width",
        notes="moments above the degree, quantiles and order are unsupported")


# ---- extremes ---------------------------------------------------------------


def extremes():
    """(count, minimum, maximum). Mergeable, and not removable: after the
    minimum is taken away the state does not hold the next smallest value,
    so no ``remove`` can satisfy law L6."""

    def combine(a, b):
        if a[0] == 0:
            return b
        if b[0] == 0:
            return a
        return (a[0] + b[0], min(a[1], b[1]), max(a[2], b[2]))

    def pick(i):
        def f(state):
            _need(state[0])
            return state[i]
        return f

    def direct(fn):
        def f(data):
            _need(len(data))
            return fn(data)
        return f

    return Summary(
        name="extremes", observation="one value from an ordered set",
        identity=lambda: (0, None, None), lift=lambda x: (1, x, x), combine=combine,
        queries={
            "count": Query(lambda s: s[0], len),
            "min": Query(pick(1), direct(min)),
            "max": Query(pick(2), direct(max)),
            "range": Query(lambda s: pick(2)(s) - pick(1)(s), direct(lambda d: max(d) - min(d))),
        },
        complexity="state: three values; lift and combine O(1)",
        notes="no removal: mergeable is not invertible")


# ---- ordered: transitions ---------------------------------------------------


def transitions():
    """Counts of consecutive pairs (a, b) in a sequence, with the first and
    last observation. An *ordered* summary: ``combine(a, b)`` is "a, then
    b", and it adds the one transition across the junction, which is why
    the boundary observations are part of the state. Queries: transition
    counts, the number of runs, the number of changes, the first and last
    value, and (derived) the count of each value.

    ``combine`` is associative and not commutative. Removal is offered at
    neither end: the state does not hold the second or the second-to-last
    observation, which would become the new boundary."""

    def lift(x):
        return _Transitions(1, x, x, {})

    def combine(a, b):
        if a.n == 0:
            return b
        if b.n == 0:
            return a
        counts = Counter(a.counts)
        counts.update(b.counts)
        counts[(a.last, b.first)] += 1
        return _Transitions(a.n + b.n, a.first, b.last, counts)

    def pairs(data):
        return Counter(zip(data, data[1:]))

    def count_of(state, v):
        if state.n == 0:
            return 0
        return sum(c for (a, _), c in state.counts.items() if a == v) + (1 if state.last == v else 0)

    def changes(state):
        return sum(c for (a, b), c in state.counts.items() if a != b)

    def end(attr):
        def f(state):
            _need(state.n)
            return getattr(state, attr)
        return f

    def direct_end(i):
        def f(data):
            _need(len(data))
            return data[i]
        return f

    return Summary(
        name="transitions", observation="one value; the data is a sequence",
        identity=lambda: _Transitions(0, None, None, {}), lift=lift, combine=combine, ordered=True,
        queries={
            "count": Query(lambda s: s.n, len),
            "transition": Query(lambda s, a, b: s.counts.get((a, b), 0), lambda d, a, b: pairs(d)[(a, b)]),
            "changes": Query(changes, lambda d: sum(1 for a, b in zip(d, d[1:]) if a != b)),
            "runs": Query(lambda s: changes(s) + 1 if s.n else 0,
                          lambda d: sum(1 for a, b in zip(d, d[1:]) if a != b) + 1 if d else 0),
            "first": Query(end("first"), direct_end(0)),
            "last": Query(end("last"), direct_end(-1)),
            "count_of": Query(count_of, lambda d, v: d.count(v)),
        },
        complexity="state: one count per distinct consecutive pair, and two boundary values",
        notes="ordered: combine is concatenation and does not commute; patterns longer than two "
              "observations are unsupported")


# ---- ordered, with removal at the ends: runs ----------------------------------


def runs():
    """The run-length encoding of a sequence: its maximal runs of equal
    values, as (value, length) pairs in order. An *ordered* summary that
    keeps the whole sequence, so every query about order is supported; it
    is compact only when values repeat (a quote that seldom changes, a
    regime label, a sign).

    ``combine`` is concatenation: the last run of the left block and the
    first of the right are joined when they hold the same value.

    Removal is offered at both ends and is exact and detected: the first
    (or last) observation is taken off only if it is the value given.
    Unlike ``transitions``, the state holds what the next boundary will
    be."""

    def lift(x):
        return ((x, 1),)

    def combine(a, b):
        if not a or not b:
            return a or b
        if a[-1][0] == b[0][0]:
            return a[:-1] + ((a[-1][0], a[-1][1] + b[0][1]),) + b[1:]
        return a + b

    def take(position):
        def remove(state, x):
            if not state:
                raise NotRemovable("the dataset is empty")
            value, length = state[position]
            if value != x:
                which = "first" if position == 0 else "last"
                raise NotRemovable(f"the {which} observation is {value!r}, not {x!r}")
            shorter = ((value, length - 1),) if length > 1 else ()
            return shorter + state[1:] if position == 0 else state[:-1] + shorter
        return remove

    def end(position):
        def f(state):
            _need(len(state))
            return state[position][0]
        return f

    def direct_end(i):
        def f(data):
            _need(len(data))
            return data[i]
        return f

    def longest(state):
        _need(len(state))
        return max(length for _, length in state)

    def direct_longest(data):
        _need(len(data))
        best = current = 1
        for a, b in zip(data, data[1:]):
            current = current + 1 if a == b else 1
            best = max(best, current)
        return best

    def transition(state, a, b):
        same = sum(length - 1 for value, length in state if value == a) if a == b else 0
        return same + sum(1 for (u, _), (v, _) in zip(state, state[1:]) if (u, v) == (a, b))

    return Summary(
        name="runs", observation="one value; the data is a sequence",
        identity=lambda: (), lift=lift, combine=combine, ordered=True,
        remove_first=take(0), remove_last=take(-1),
        queries={
            "count": Query(lambda s: sum(length for _, length in s), len),
            "runs": Query(len, lambda d: sum(1 for a, b in zip(d, d[1:]) if a != b) + 1 if d else 0),
            "longest_run": Query(longest, direct_longest),
            "first": Query(end(0), direct_end(0)),
            "last": Query(end(-1), direct_end(-1)),
            "count_of": Query(lambda s, v: sum(length for value, length in s if value == v),
                              lambda d, v: d.count(v)),
            "transition": Query(transition,
                                lambda d, a, b: sum(1 for u, v in zip(d, d[1:]) if (u, v) == (a, b))),
            "at": Query(lambda s, i: _at(s, i), lambda d, i: _item(d, i), "the i-th observation"),
        },
        complexity="state: one (value, length) pair per run; lift O(1), combine O(1) plus the "
                   "copy, removal at an end O(1) plus the copy",
        notes="ordered and lossless: the sequence can be rebuilt; no smaller than the data when "
              "no value repeats")


def _item(data, i):
    if not is_int(i) or not 0 <= i < len(data):
        raise DomainError("no observation at that position")
    return data[i]


def _at(state, i):
    if not is_int(i) or i < 0:
        raise DomainError("no observation at that position")
    for value, length in state:
        if i < length:
            return value
        i -= length
    raise DomainError("no observation at that position")


class _Transitions:
    __slots__ = ("n", "first", "last", "counts")

    def __init__(self, n, first, last, counts):
        self.n, self.first, self.last = n, first, last
        self.counts = {k: v for k, v in counts.items() if v}

    def __eq__(self, other):
        return isinstance(other, _Transitions) and \
            (self.n, self.first, self.last, self.counts) == (other.n, other.first, other.last, other.counts)

    def __hash__(self):
        return hash((self.n, self.first, self.last, frozenset(self.counts.items())))

    def __repr__(self):
        return f"Transitions(n={self.n}, first={self.first!r}, last={self.last!r}, {self.counts})"


# ---- approximate: float moments ---------------------------------------------


def float_moments():
    """(n, sum x, sum x^2) accumulated in float64. APPROXIMATE: float
    addition is not associative, so L2, L3 and L4 hold only up to rounding
    and the state depends on the order and partition of the data. It is
    here as the contrast case; ``check_laws`` finds the violations."""

    def lift(x):
        x = float(x)
        return (1, x, x * x)

    def combine(a, b):
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    def variance(state):
        _need(state[0])
        m = state[1] / state[0]
        return state[2] / state[0] - m * m

    def mean(state):
        _need(state[0])
        return state[1] / state[0]

    return Summary(
        name="float_moments", observation="one number, converted to float64",
        identity=lambda: (0, 0.0, 0.0), lift=lift, combine=combine, exactness=APPROXIMATE,
        queries={
            "count": Query(lambda s: s[0], len),
            "mean": Query(mean, lambda d: float(_mean([Q(x) for x in d]))),
            "variance": Query(variance, lambda d: float(_variance([Q(x) for x in d])),
                              "one-pass formula; can lose every digit"),
        },
        complexity="state: three machine numbers; lift and combine O(1)",
        notes="approximate and order-sensitive: answers carry rounding error with no bound here")


INSTANCES = {"gram": gram, "histogram": histogram, "power_sums": power_sums, "extremes": extremes,
             "transitions": transitions, "runs": runs, "float_moments": float_moments}

__all__ = ["APPROXIMATE", "EXACT", "INSTANCES", "LawReport", "NotRemovable", "Query", "Summary",
           "UnsupportedQuery", "Violation", "check_laws", "extremes", "float_moments", "gram",
           "histogram", "power_sums", "refines", "runs", "separates", "transitions"]
