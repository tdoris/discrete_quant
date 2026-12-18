"""Sufficient statistics and exact second-moment quantities.

``Gram`` accumulates n, the column sums and the matrix of cross-products of
a fixed set of columns: the matrix Z^t Z of the data matrix with a leading
column of ones. For disjoint datasets it adds. Means, variances,
covariances and least-squares fits are rational functions of it.

Arithmetic. The count, sums and cross-products are held as Python ints for
as long as every observation is an integer, and accumulation then does no
rational arithmetic at all. A column value that is not an integer promotes
the entries it touches to ``Fraction``; nothing else changes, since an int
and a Fraction of the same value are equal and combine exactly. Entries of
``sums`` and ``cross`` are therefore ints or Fractions, and read-outs
(``mean``, ``covariance``, ``matrix``, fits) return Fractions. Python ints
have arbitrary precision, so there is no overflow and no bound to declare:
``bits`` reports the widest integer held, for sizing a fixed-width port.
With a schema the scale of each column is the schema's; without one the
stored integers carry no scale.

Removal. The statistics of a dataset are those of a superset minus those of
the rest, so a contribution that is known to be present can be taken out
again: ``a - b``, or ``add(row, weight=-1)`` for a rolling window. That the
removed observations really were present is a fact about the data which
the statistics cannot show, and it remains the caller's claim. What is
checked is necessary, not sufficient:

  * ``Gram.check`` (run by ``a - b``): a non-negative integer count, a
    symmetric matrix, and Z^t Z positive semidefinite with rank at most
    the count (so all sums are zero when the count is zero, and a single
    observation has no variance). Every dataset satisfies these, and a
    difference that violates one is refused with ``DomainError``.
  * ``add`` with a negative weight: only the count, the diagonal and the
    empty case, so that a rolling window stays O(k^2) per step. Call
    ``check`` to apply the rest.

A difference that passes is the statistics of the intended remainder only
if the membership claim was true. Removing [1] from the data {[0], [2], [5]}
passes every check and describes no subset of it.

Meaning. A ``Gram`` built from a ``Schema`` (``stats.schema``) knows the
name, unit and scale of each column, the scalar domain, the encoding, the
missing-data policy and the population. It combines only with a ``Gram``
whose schema is equal: the same shape is not enough. A ``Gram`` built from
a bare column count has no schema and combines only with others that have
none; ``declare`` attaches one. ``select`` and ``rescale`` are the exact
conversions between schemas, and columns can be named wherever an index is
accepted.

Transformation. If every observation z is replaced by the affine image
z' = A z + c, the statistics of the new observations follow from the old
ones alone: with Z the data matrix including its column of ones, the map is
a matrix B with Z' = Z B, and Z'^t Z' = B^t (Z^t Z) B. ``transform`` applies
any such map: a selection, a permutation, a rescaling, differences and
sums of columns, a rectangular or rank-deficient map. ``centre`` is the
case c = -mean. No observation is read again, and the result is positive
semidefinite whenever the source is, because it is a congruence.

  * The column of ones is not a measured column. It is always kept, which
    is what makes offsets possible, and it cannot be selected or mapped.
  * A response is a column like any other. To fit in the new feature
    space, include it in the map (``{"y": 1}``) beside the new features.
  * Only affine maps are available. The statistics of x^2, log x or
    max(x, 0) are not functions of these statistics.
  * Two transformed objects describe one dataset only if the same map was
    applied to both. With a schema, ``transform`` takes the fields of the
    new columns from the caller and records the map itself, coefficients
    and offsets, in the schema's lineage (``Schema.affine``). Blocks
    transformed by the same map merge; blocks transformed by different
    maps do not, whatever the new columns are called, and neither do
    the same rows under different or swapped names, and neither do
    blocks centred on different means. ``reinterpret`` is the explicit
    override: the caller's assertion that the statistics are of the
    columns another schema describes.

Evidence. Z^t Z is positive semidefinite for every dataset, and results
downstream rely on that (a ridge error bound, for one). ``Gram.evidence``
says on what grounds it holds for this object, as a
``certify.PsdEvidence``:

  * CONSTRUCTED for statistics accumulated here from observations with
    non-negative weights. Sums of such objects and affine transforms of
    them (``transform``, ``select``, ``rescale``, ``centre``) keep the
    weaker of the evidence they started from.
  * NONE after an observation is removed with a negative weight, for
    statistics supplied from outside (``Gram.untrusted``, an unpickled
    object) and for anything combined with such an object.
  * VERIFIED once ``check`` has decided it for the present numbers, which
    ``a - b`` does before returning.

``establish_psd`` returns the evidence, running the check only when there
is none; with a budget it can return ``ResourceLimit``, which leaves the
evidence as it was. CONSTRUCTED is provenance within this process, not a
proof: it holds if the operations of this class are correct. The state is
bound to it. ``n``, ``sums``, ``cross``, ``schema`` and ``evidence`` are
read-only, and ``sums`` and ``cross`` are returned as tuples, so the
numbers change only through ``add``, the arithmetic and the conversions
here, each of which sets the evidence that is true of its result. Numbers
from anywhere else enter through ``Gram.untrusted`` with evidence NONE.
The class cannot be subclassed, so the properties cannot be redefined.
(Python cannot stop code that writes to the private slots; doing so is
outside the contract, like writing to any object's internals.) Evidence is
not part of equality.

A correlation is C / sqrt(A B), which is generally irrational. It is kept
as the exact triple (C, A, B) in ``Correlation``; thresholds and
comparisons between two correlations are decided with integer arithmetic,
and an algebraic value is available on request.
"""

from fractions import Fraction
from operator import mul

from ..certify import PsdEvidence
from ..core import (DimensionError, DomainError, Ordering, Q, ResourceLimit, StrictTypeError,
                    is_int, ordering_of)
from ..operators import linalg
from ..scalar.algebraic import Algebraic
from .schema import INTEGER, Schema, SchemaError, require_same

INTERCEPT = "(intercept)"


def _exact(x):
    """An exact number for accumulation: an int stays an int, anything else
    goes through ``Q`` and comes back as an int when it is integral."""
    if type(x) is int:
        return x
    v = Q(x)
    return v.numerator if v.denominator == 1 else v


def _narrow(v):
    """The int equal to an integral Fraction; other values unchanged."""
    return v.numerator if type(v) is not int and v.denominator == 1 else v


class Gram:
    __slots__ = ("_k", "_n", "_sums", "_cross", "_schema", "_evidence", "_view")

    def __init_subclass__(cls, **kwargs):
        """Not subclassable: a subclass could redefine ``evidence`` or the
        state it describes."""
        raise TypeError("Gram cannot be subclassed")

    def __init__(self, columns):
        """``columns`` is a ``Schema``, or a column count for statistics
        that carry no schema."""
        if isinstance(columns, Schema):
            self._schema, k = columns, len(columns)
        else:
            if not is_int(columns) or columns < 1:
                raise DimensionError("number of columns must be a positive int")
            self._schema, k = None, columns
        self._k = k
        self._n = 0
        self._sums = [0] * k
        self._cross = [[0] * k for _ in range(k)]
        self._evidence = PsdEvidence.CONSTRUCTED      # the empty sum of outer products
        self._view = None

    # The state is read through these properties and written only by the
    # operations of this class, each of which keeps the evidence true of the
    # numbers. ``sums`` and ``cross`` are tuples: there is nothing to assign to.

    @property
    def k(self):
        """The number of measured columns."""
        return self._k

    @property
    def n(self):
        """The observation count."""
        return self._n

    @property
    def schema(self):
        return self._schema

    @property
    def evidence(self):
        """On what grounds Z^t Z is positive semidefinite (read-only)."""
        return self._evidence

    def _views(self):
        if self._view is None:
            self._view = (tuple(self._sums), tuple(tuple(r) for r in self._cross))
        return self._view

    @property
    def sums(self):
        """The column sums, as a tuple."""
        return self._views()[0]

    @property
    def cross(self):
        """The cross-products, as a tuple of row tuples."""
        return self._views()[1]

    @classmethod
    def untrusted(cls, n, sums, cross, schema=None):
        """Statistics supplied as numbers, from a file, another library or
        another accumulator. Shapes and exactness are checked; nothing is
        assumed about whether they describe a dataset, so the evidence is
        NONE until ``check`` or ``establish_psd`` decides it."""
        sums = [_exact(v) for v in sums]
        cross = [[_exact(v) for v in row] for row in cross]
        g = cls(len(sums) if schema is None else schema)
        if len(sums) != g._k or len(cross) != g._k or any(len(r) != g._k for r in cross):
            raise DimensionError("sums and cross-products do not match the columns")
        if not is_int(n):
            raise StrictTypeError("the observation count must be an int")
        if g._schema is not None and g._schema.domain == INTEGER \
                and any(type(v) is not int for v in sums + [v for r in cross for v in r]):
            raise SchemaError("the schema declares integer columns")
        g._n, g._sums, g._cross, g._evidence = n, sums, cross, PsdEvidence.NONE
        return g

    @classmethod
    def of(cls, rows, schema=None):
        """The statistics of a block of rows. Integer rows are accumulated
        column by column in integer arithmetic; a block containing any
        other value is added row by row."""
        rows = [tuple(r) for r in rows]
        if not rows:
            raise DimensionError("no rows")
        g = cls(len(rows[0]) if schema is None else schema)
        k = g._k
        if any(len(r) != k for r in rows):
            raise DimensionError("row has the wrong number of columns")
        cols = list(zip(*rows))
        if all(set(map(type, c)) == {int} for c in cols):
            g._n = len(rows)
            g._sums = [sum(c) for c in cols]
            for i in range(k):
                for j in range(i, k):
                    g._cross[i][j] = g._cross[j][i] = sum(map(mul, cols[i], cols[j]))
            g._view = None
        else:
            for r in rows:
                g.add(r)
        return g

    def _set(self, n, sums, cross, evidence):
        """Install computed statistics, with integral values held as ints,
        and the evidence that they are positive semidefinite."""
        self._n = n
        self._sums = [_narrow(v) for v in sums]
        self._cross = [[_narrow(v) for v in r] for r in cross]
        self._evidence = evidence
        self._view = None
        return self

    def _copy(self, schema):
        """The same numbers and evidence under another schema."""
        return Gram(schema)._set(self._n, self._sums, self._cross, self._evidence)

    def bits(self):
        """The bit length of the widest integer held: the count, and the
        numerators and denominators of the sums and cross-products."""
        values = [self._n] + list(self._sums) + [v for r in self._cross for v in r]
        return max(max(abs(v.numerator).bit_length(),
                       v.denominator.bit_length() if v.denominator != 1 else 0) for v in values)

    def __setstate__(self, state):
        """Also loads a pickle written before the schema slot existed."""
        slots = state[1] if isinstance(state, tuple) else state
        self._schema = None
        for name, value in slots.items():          # pickles written before the slots were private
            setattr(self, "_" + name.lstrip("_"), value)
        self._sums = list(self._sums)
        self._cross = [list(r) for r in self._cross]
        self._evidence = PsdEvidence.NONE         # a pickle is outside this process's control
        self._view = None

    def _like(self, schema=None):
        """An empty Gram over the same columns, or over ``schema``."""
        return Gram(schema or self._schema or self._k)

    def add(self, row, weight=1):
        """Add one observation ``weight`` times. A negative weight removes
        an observation the caller knows to be present; see the module
        documentation for what is and is not checked. A refused removal
        leaves the statistics unchanged."""
        row = list(row)
        integers = True
        for x in row:
            if type(x) is not int:
                integers = False
                break
        if not integers:
            row = [_exact(x) for x in row]
            integers = all(type(x) is int for x in row)
        if len(row) != self._k:
            raise DimensionError("row has the wrong number of columns")
        if not is_int(weight):
            raise StrictTypeError("an observation weight must be an int")
        if not integers and self._schema is not None and self._schema.domain == INTEGER:
            raise SchemaError("the schema declares integer columns")
        if weight < 0:
            n = self._n + weight
            if n < 0:
                raise DomainError("cannot remove more observations than are held")
            if any(self._cross[i][i] + weight * x * x < 0 for i, x in enumerate(row)):
                raise DomainError("the removed observation is not among those held")
            if n == 0 and any(
                    self._sums[i] + weight * x != 0
                    or any(self._cross[i][j] + weight * x * y != 0 for j, y in enumerate(row))
                    for i, x in enumerate(row)):
                raise DomainError("the removed observations are not the ones held")
            self._evidence = PsdEvidence.NONE     # a difference is not a sum of outer products
        self._view = None
        self._n += weight
        for i, x in enumerate(row):
            self._sums[i] += weight * x
            for j in range(i, self._k):
                v = weight * x * row[j]
                self._cross[i][j] += v
                if j != i:
                    self._cross[j][i] += v
        return self

    def _same(self, other):
        if not isinstance(other, Gram) or other._k != self._k:
            raise DimensionError("statistics are over different columns")
        require_same(self._schema, other._schema)

    def __add__(self, other):
        """Statistics of the union of two disjoint datasets with the same
        schema. ``SchemaError`` if the schemas differ."""
        self._same(other)
        return self._like()._set(
            self._n + other._n, [a + b for a, b in zip(self._sums, other._sums)],
            [[a + b for a, b in zip(r, s)] for r, s in zip(self._cross, other._cross)],
            self._evidence.meet(other._evidence))

    def __sub__(self, other):
        """Remove a sub-dataset the caller knows to be contained in this
        one. The difference is returned only if it passes ``check``; that
        is necessary for the claim, and does not prove it (see the module
        documentation)."""
        self._same(other)
        if other._n > self._n:
            raise DomainError("cannot remove more observations than are held")
        out = self._like()._set(
            self._n - other._n, [a - b for a, b in zip(self._sums, other._sums)],
            [[a - b for a, b in zip(r, s)] for r, s in zip(self._cross, other._cross)],
            PsdEvidence.NONE)                    # re-established by the check below
        try:
            out.check()
        except DomainError as exc:
            raise DomainError(f"the removed statistics are not a sub-dataset of these: {exc}") from None
        return out

    def check(self):
        """Raise ``DomainError`` unless these could be the statistics of
        some dataset: the count is a non-negative int, the cross-products
        are symmetric, and the matrix Z^t Z is positive semidefinite with
        rank at most the count. These conditions are necessary, not
        sufficient. Always computed, whatever the evidence already held;
        on success the evidence is VERIFIED. Returns self."""
        outcome = self._decide(None)
        if outcome is not None:
            raise DomainError(outcome)
        return self

    def _decide(self, budget):
        """None when the invariants hold (evidence becomes VERIFIED), a
        sentence when one fails (evidence becomes NONE), or a
        ``ResourceLimit`` (evidence unchanged)."""
        problem = None
        k = self._k
        if not is_int(self._n) or self._n < 0:
            problem = "the observation count is not a non-negative int"
        elif any(self._cross[i][j] != self._cross[j][i] for i in range(k) for j in range(i)):
            problem = "the cross-products are not symmetric"
        elif self._n == 0 and (any(self._sums) or any(any(r) for r in self._cross)):
            problem = "non-zero sums with no observations"
        else:
            decision = linalg.psd_decide(self.matrix(), budget)
            if isinstance(decision, ResourceLimit):
                return decision
            if not decision.is_psd:
                problem = "the moment matrix is not positive semidefinite"
            elif decision.rank > self._n:
                problem = "the moment matrix has a higher rank than the observation count allows"
        self._evidence = PsdEvidence.NONE if problem else PsdEvidence.VERIFIED
        return problem

    def establish_psd(self, budget=None):
        """The evidence that these statistics are positive semidefinite,
        deciding it now if there is none. Returns the ``PsdEvidence``;
        raises ``DomainError`` if the statistics fail; returns
        ``ResourceLimit`` if ``budget`` runs out first, in which case
        nothing has been established."""
        if self._evidence.established:
            return self._evidence
        outcome = self._decide(budget)
        if isinstance(outcome, ResourceLimit):
            return outcome
        if outcome is not None:
            raise DomainError(outcome)
        return self._evidence

    def __eq__(self, other):
        return (isinstance(other, Gram) and self._k == other._k and self._schema == other._schema
                and self._n == other._n
                and self._sums == other._sums and self._cross == other._cross)

    __hash__ = None

    # -- schema conversions ---------------------------------------------------

    def declare(self, schema):
        """These statistics with a schema attached. The caller states what
        the columns are; statistics that already have a schema are changed
        with ``select`` and ``rescale`` instead."""
        if self._schema is not None:
            raise SchemaError("these statistics already have a schema")
        if not isinstance(schema, Schema):
            raise StrictTypeError("declare expects a Schema")
        if len(schema) != self._k:
            raise DimensionError("the schema has a different number of columns")
        if schema.domain == INTEGER and any(
                x.denominator != 1 for x in self._sums + [v for r in self._cross for v in r]):
            raise SchemaError("the schema declares integer columns")
        return self._copy(schema)

    def select(self, columns):
        """The statistics of a subset of the columns, in the order given.
        Exact: no observation is read again."""
        idx = [self._col(c) for c in columns]
        if not idx:
            raise DimensionError("no columns selected")
        if len(set(idx)) != len(idx):
            raise SchemaError("a column can be selected only once")
        out = Gram(len(idx) if self._schema is None
                   else self._schema.select([self._schema.names[i] for i in idx]))
        return out._set(self._n, [self._sums[i] for i in idx],
                        [[self._cross[i][j] for j in idx] for i in idx],
                        self._evidence)            # a principal submatrix of Z^t Z

    def rescale(self, scales):
        """The statistics of the same observations stored at other scales:
        ``scales`` maps column names to new scales. A stored value is
        multiplied by new / old, so a sum by that factor and a cross-product
        by the factors of its two columns."""
        if self._schema is None:
            raise SchemaError("statistics without a schema have no scales; declare one first")
        schema, f = self._schema.rescale(scales)
        return Gram(schema)._set(
            self._n, [f[i] * v for i, v in enumerate(self._sums)],
            [[f[i] * f[j] * v for j, v in enumerate(r)] for i, r in enumerate(self._cross)],
            self._evidence)

    def transform(self, columns, offsets=None, fields=None):
        """The statistics of affinely transformed observations.

        ``columns`` lists the new columns. Each is a mapping from an
        existing column (index or field name) to its coefficient, or a
        sequence of k coefficients. ``offsets`` gives one constant per new
        column (default 0), so new column j of an observation x is
        sum_i columns[j][i] * x[i] + offsets[j].

        With a schema, ``fields`` is required: the ``Field`` (or name) of
        each new column, which only the caller can know. The new schema is
        ``Schema.affine`` of the old: its lineage identifies this map, so
        the result merges only with statistics transformed by the same
        coefficients and offsets from an equal source schema. The
        encoding, missing-data policy and population are kept. The domain
        stays integer if it was and every coefficient and offset is an
        integer, and is rational otherwise."""
        maps = []
        for spec in columns:
            if isinstance(spec, dict):
                vec = [Fraction(0)] * self._k
                for key, coeff in spec.items():
                    vec[self._col(key)] += Q(coeff)
            else:
                vec = [Q(c) for c in spec]
                if len(vec) != self._k:
                    raise DimensionError("a column map needs one coefficient per existing column")
            maps.append(vec)
        m = len(maps)
        if m == 0:
            raise DimensionError("no columns in the map")
        shift = [Fraction(0)] * m if offsets is None else [Q(c) for c in offsets]
        if len(shift) != m:
            raise DimensionError("one offset per new column is required")
        if self._schema is None:
            if fields is not None:
                raise SchemaError("statistics without a schema cannot be given fields; declare one first")
            out = Gram(m)
        else:
            if fields is None:
                raise SchemaError("the new columns need fields: pass fields=[...]")
            fields = tuple(fields)
            if len(fields) != m:
                raise DimensionError("one field per new column is required")
            out = Gram(self._schema.affine(maps, shift, fields))
        n = self._n
        u = linalg.matvec(maps, self._sums)                               # A s
        core = linalg.matmul(linalg.matmul(maps, self._cross), linalg.transpose(maps))
        return out._set(
            n, [u[j] + n * shift[j] for j in range(m)],
            [[core[j][l] + u[j] * shift[l] + shift[j] * u[l] + n * shift[j] * shift[l]
              for l in range(m)] for j in range(m)],
            self._evidence)                       # a congruence keeps what the source had

    def centre(self, columns=None):
        """The statistics with the mean subtracted from each of ``columns``
        (default: all). Needs at least one observation. It is the affine
        map with the identity matrix and the offsets -mean, so with a
        schema the shifts are part of the lineage: centred statistics add
        up only with statistics shifted by the same amounts."""
        self._need(1)
        chosen = set(range(self._k) if columns is None else (self._col(c) for c in columns))
        shift = [Fraction(-self._sums[i]) / self._n if i in chosen else Fraction(0)
                 for i in range(self._k)]
        identity = [[Fraction(int(i == j)) for i in range(self._k)] for j in range(self._k)]
        return self.transform(identity, shift,
                              None if self._schema is None else self._schema.fields)

    def reinterpret(self, schema):
        """The same statistics under another schema, on the caller's
        assertion that they are statistics of the columns it describes.
        This is the deliberate override of the checks that keep unlike
        statistics apart: nothing verifies it. Its use is for columns
        known to be the same that were derived by different routes (two
        sequences of maps that compose to one), whose lineages differ.
        The numbers and their evidence are unchanged."""
        if self._schema is None:
            return self.declare(schema)
        if not isinstance(schema, Schema):
            raise StrictTypeError("reinterpret expects a Schema")
        if len(schema) != self._k:
            raise DimensionError("the schema has a different number of columns")
        if schema.domain == INTEGER and any(
                type(x) is not int for x in self._sums + [v for r in self._cross for v in r]):
            raise SchemaError("the schema declares integer columns")
        return self._copy(schema)

    def as_rational(self):
        """The same statistics with the domain declared rational."""
        if self._schema is None:
            raise SchemaError("statistics without a schema have no declared domain")
        return self._copy(self._schema.as_rational())

    def matrix(self):
        """The full (k+1) x (k+1) matrix Z^t Z, ones column first."""
        top = [Fraction(self._n)] + [Fraction(v) for v in self._sums]
        return [top] + [[Fraction(self._sums[i])] + [Fraction(v) for v in self._cross[i]]
                        for i in range(self._k)]

    def _need(self, n):
        if self._n < n:
            raise DomainError(f"needs at least {n} observations, have {self._n}")

    def _col(self, i, what="column"):
        """A measured column as an index 0 <= i < k, from an index or, with
        a schema, a field name. Negative indices are refused: in the
        augmented matrix -1 would not mean the last measured column."""
        if isinstance(i, str):
            if self._schema is None:
                raise SchemaError(f"{what} {i!r}: statistics without a schema have no column names")
            return self._schema.index(i)
        if not is_int(i):
            raise StrictTypeError(f"{what} index must be an int or a field name")
        if not 0 <= i < self._k:
            raise DimensionError(f"{what} index {i} is outside 0..{self._k - 1}")
        return i

    def mean(self, i):
        i = self._col(i)
        self._need(1)
        return Fraction(self._sums[i]) / self._n

    def scatter(self, i, j):
        """n * sum(x y) - sum(x) sum(y): n squared times the covariance."""
        i, j = self._col(i), self._col(j)
        return self._n * self._cross[i][j] - self._sums[i] * self._sums[j]

    def covariance(self, i, j, sample=False):
        self._need(2 if sample else 1)
        return Fraction(self.scatter(i, j)) / (self._n * (self._n - 1 if sample else self._n))

    def variance(self, i, sample=False):
        return self.covariance(i, i, sample)

    def covariance_matrix(self, sample=False):
        return [[self.covariance(i, j, sample) for j in range(self._k)] for i in range(self._k)]

    def correlation(self, i, j):
        self._need(2)
        return Correlation(self.scatter(i, j), self.scatter(i, i), self.scatter(j, j))

    def regression(self, y, xs, intercept=True):
        """Least squares of column y on columns xs. Returns a ``Fit``.

        y and xs are measured columns: indices 0 to k-1 or, with a schema,
        field names. The intercept is requested with ``intercept`` and has
        no index. The fit carries the schema and the names of its terms."""
        xs = [self._col(i, "regressor") for i in xs]
        y = self._col(y, "response")
        if y in xs:
            raise DomainError("the response cannot also be a regressor")
        self._need(1)
        z = self.matrix()
        cols = ([0] if intercept else []) + [i + 1 for i in xs]
        g = [[z[a][b] for b in cols] for a in cols]
        h = [z[a][y + 1] for a in cols]
        res = linalg.solve(g, h)
        if isinstance(res, linalg.Inconsistent):
            raise DomainError("normal equations are inconsistent")  # cannot happen for a Gram matrix
        beta = res.solution if isinstance(res, linalg.Unique) else res.particular
        rss = z[y + 1][y + 1] - linalg.dot(beta, h)
        tss = z[y + 1][y + 1] - (Fraction(self._sums[y]) ** 2 / self._n if intercept else 0)
        label = (lambda i: i) if self._schema is None else (lambda i: self._schema.names[i])
        terms = ((INTERCEPT,) if intercept else ()) + tuple(label(i) for i in xs)
        return Fit(tuple(beta), isinstance(res, linalg.Unique), rss, tss, res,
                   label(y), terms, self._schema)


class Fit:
    """A least-squares fit. ``unique`` is False when the regressors are
    collinear; the coefficients are then one minimiser among a family
    (``system`` describes it) but ``rss`` is the same for all of them.

    ``terms`` names the coefficients in order: ``INTERCEPT`` first when
    there is one, then the regressors by field name (by index when the
    statistics had no schema). ``response`` names the fitted column. The
    coefficients relate stored values; ``in_units`` converts them."""

    __slots__ = ("coefficients", "unique", "rss", "tss", "system", "response", "terms", "schema")

    def __init__(self, coefficients, unique, rss, tss, system, response=None, terms=(), schema=None):
        self.coefficients = coefficients
        self.unique = unique
        self.rss = rss
        self.tss = tss
        self.system = system
        self.response = response
        self.terms = terms
        self.schema = schema

    def in_units(self):
        """The coefficients for values in the fields' units instead of
        stored values. With scales s (stored = unit value * s), a slope b
        becomes b * s_x / s_y and the intercept b / s_y."""
        if self.schema is None:
            raise SchemaError("a fit without a schema has no scales")
        scale = dict(zip(self.schema.names, self.schema.scales))
        sy = scale[self.response]
        return tuple(b / sy if t == INTERCEPT else b * scale[t] / sy
                     for b, t in zip(self.coefficients, self.terms))

    @property
    def r_squared(self):
        if self.tss == 0:
            raise DomainError("the response has no variation")
        return 1 - self.rss / self.tss

    def __repr__(self):
        return f"Fit({[str(c) for c in self.coefficients]}, unique={self.unique}, rss={self.rss})"


class Correlation:
    """The exact value C / sqrt(A * B) with A, B >= 0."""

    __slots__ = ("c", "a", "b")

    def __init__(self, c, a, b):
        self.c, self.a, self.b = Q(c), Q(a), Q(b)
        if self.a < 0 or self.b < 0:
            raise DomainError("scatter terms must be non-negative")
        if self.c * self.c > self.a * self.b:
            raise DomainError("not a correlation: C^2 exceeds A B")

    @property
    def defined(self):
        """False when either variable is constant."""
        return self.a > 0 and self.b > 0

    def _need(self):
        if not self.defined:
            raise DomainError("correlation is undefined: a variable is constant")

    def sign(self):
        self._need()
        return (self.c > 0) - (self.c < 0)

    def compare_to(self, threshold):
        """Exact Ordering of the correlation against a rational threshold."""
        self._need()
        t = Q(threshold)
        sc, st = self.sign(), (t > 0) - (t < 0)
        if sc != st:
            return ordering_of(sc - st)
        if sc == 0:
            return Ordering.EQUAL
        lhs, rhs = self.c * self.c, t * t * self.a * self.b
        return ordering_of(sc * ((lhs > rhs) - (lhs < rhs)))

    def exceeds(self, threshold):
        return self.compare_to(threshold) is Ordering.GREATER

    def compare(self, other):
        """Exact Ordering against another correlation."""
        self._need()
        other._need()
        s1, s2 = self.sign(), other.sign()
        if s1 != s2:
            return ordering_of(s1 - s2)
        if s1 == 0:
            return Ordering.EQUAL
        lhs = self.c * self.c * other.a * other.b
        rhs = other.c * other.c * self.a * self.b
        return ordering_of(s1 * ((lhs > rhs) - (lhs < rhs)))

    def squared(self):
        self._need()
        return self.c * self.c / (self.a * self.b)

    def value(self):
        """The correlation as an exact algebraic number."""
        self._need()
        return Algebraic.of(self.c) / Algebraic.of(self.a * self.b).sqrt()

    def __repr__(self):
        return f"Correlation({self.c} / sqrt({self.a} * {self.b}))"
