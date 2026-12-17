"""Labelled tensors with dense or sparse storage and one set of semantics.

A ``Tensor`` has named axes, a shape and a zero element. Dense storage is a
flat list in row-major order; sparse storage is a map from index tuples to
non-zero values. The two are interchangeable: equality, contraction,
slicing and marginalisation depend only on the mathematical content.

``contract`` is a generic sum of products over any semiring: matrix
multiplication, marginalisation of probability tables, counting and
shortest-path composition are the same operation under different algebras.
"""

from collections.abc import Sequence
from itertools import product

from ..core import DimensionError, DomainError, StrictTypeError, is_int
from ..scalar import semiring as sr_mod


def _is_seq(x):
    return isinstance(x, Sequence) and not isinstance(x, (str, bytes))


class Tensor:
    __slots__ = ("axes", "shape", "zero", "_dense", "_sparse")

    def __init__(self, axes, shape, data, zero=0, storage=None):
        """``data`` is a flat row-major list (dense) or a dict of index
        tuples (sparse). ``storage`` forces "dense" or "sparse"."""
        self.axes = tuple(axes)
        self.shape = tuple(shape)
        if len(set(self.axes)) != len(self.axes):
            raise DimensionError("axis labels must be distinct")
        if len(self.axes) != len(self.shape):
            raise DimensionError("one extent per axis is required")
        if any(not is_int(n) or n < 1 for n in self.shape):
            raise DimensionError("extents must be positive ints")
        self.zero = zero
        self._dense = self._sparse = None
        if isinstance(data, dict):
            for idx in data:
                self._check_index(idx)
            sparse = {tuple(i): v for i, v in data.items() if v != zero}
            if storage == "dense":
                self._dense = [sparse.get(i, zero) for i in self.indices()]
            else:
                self._sparse = sparse
        else:
            flat = list(data)
            if len(flat) != self.size:
                raise DimensionError(f"expected {self.size} entries, got {len(flat)}")
            if storage == "sparse":
                self._sparse = {i: v for i, v in zip(self.indices(), flat) if v != zero}
            else:
                self._dense = flat

    # ---- construction -------------------------------------------------

    @classmethod
    def from_nested(cls, axes, nested, zero=0, storage=None):
        shape, level = [], nested
        for _ in axes:
            if not _is_seq(level) or not len(level):
                raise DimensionError("nesting is shallower than the axes, or empty")
            shape.append(len(level))
            level = level[0]
        flat = [nested]
        for extent in shape:
            if any(not _is_seq(sub) or len(sub) != extent for sub in flat):
                raise DimensionError("nested data is ragged")
            flat = [x for sub in flat for x in sub]
        return cls(axes, shape, flat, zero, storage)

    @classmethod
    def from_function(cls, axes, shape, f, zero=0, storage=None):
        shape = tuple(shape)
        return cls(axes, shape, [f(*i) for i in product(*map(range, shape))], zero, storage)

    # ---- queries ------------------------------------------------------

    @property
    def size(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def storage(self):
        return "dense" if self._dense is not None else "sparse"

    def indices(self):
        return product(*map(range, self.shape))

    def _check_index(self, idx):
        if len(idx) != len(self.shape) or any(
                not is_int(i) or not 0 <= i < n for i, n in zip(idx, self.shape)):
            raise DimensionError(f"index {idx!r} is outside shape {self.shape}")

    def _offset(self, idx):
        off = 0
        for i, n in zip(idx, self.shape):
            off = off * n + i
        return off

    def __getitem__(self, idx):
        idx = idx if isinstance(idx, tuple) else (idx,)
        self._check_index(idx)
        if self._dense is not None:
            return self._dense[self._offset(idx)]
        return self._sparse.get(idx, self.zero)

    def items(self):
        """(index, value) for every non-zero entry."""
        if self._sparse is not None:
            return list(self._sparse.items())
        return [(i, v) for i, v in zip(self.indices(), self._dense) if v != self.zero]

    def nonzero(self):
        return dict(self.items())

    def to_dense(self):
        return Tensor(self.axes, self.shape, self.nonzero(), self.zero, "dense")

    def to_sparse(self):
        return Tensor(self.axes, self.shape, self.nonzero(), self.zero, "sparse")

    def to_nested(self):
        def build(prefix, depth):
            if depth == len(self.shape):
                return self[tuple(prefix)]
            return [build(prefix + [i], depth + 1) for i in range(self.shape[depth])]
        return build([], 0)

    def extent(self, axis):
        return self.shape[self._axis(axis)]

    def _axis(self, axis):
        try:
            return self.axes.index(axis)
        except ValueError:
            raise DimensionError(f"no axis {axis!r}") from None

    # ---- structure-preserving maps ------------------------------------

    def permute(self, axes):
        axes = tuple(axes)
        if sorted(map(str, axes)) != sorted(map(str, self.axes)) or set(axes) != set(self.axes):
            raise DimensionError("permute needs the same axis labels")
        order = [self._axis(a) for a in axes]
        data = {tuple(i[k] for k in order): v for i, v in self.items()}
        return Tensor(axes, [self.shape[k] for k in order], data, self.zero, self.storage)

    def rename(self, mapping):
        return Tensor([mapping.get(a, a) for a in self.axes], self.shape, self.nonzero(),
                      self.zero, self.storage)

    def slice(self, **fixed):
        """Fix some axes at given positions; the result drops those axes."""
        pos = {self._axis(a): i for a, i in fixed.items()}
        for k, i in pos.items():
            if not is_int(i) or not 0 <= i < self.shape[k]:
                raise DimensionError(f"position {i} is outside axis {self.axes[k]!r}")
        keep = [k for k in range(len(self.axes)) if k not in pos]
        if not keep:
            return self[tuple(pos[k] for k in range(len(self.axes)))]
        data = {tuple(i[k] for k in keep): v for i, v in self.items()
                if all(i[k] == p for k, p in pos.items())}
        return Tensor([self.axes[k] for k in keep], [self.shape[k] for k in keep], data,
                      self.zero, self.storage)

    def map(self, f, zero=None):
        """Apply f to every entry (including zeros); f(zero) is the new zero."""
        new_zero = f(self.zero) if zero is None else zero
        return Tensor(self.axes, self.shape, [f(self[i]) for i in self.indices()], new_zero,
                      self.storage)

    def marginalise(self, axes, sr=sr_mod.RATIONAL):
        """Sum out the named axes in the given semiring."""
        axes = [axes] if isinstance(axes, str) else list(axes)
        keep = [a for a in self.axes if a not in axes]
        for a in axes:
            self._axis(a)
        return contract([self], keep, sr)

    def total(self, sr=sr_mod.RATIONAL):
        return contract([self], (), sr)

    def _aligned(self, other):
        if not isinstance(other, Tensor):
            raise StrictTypeError("expected a Tensor")
        if set(self.axes) != set(other.axes):
            raise DimensionError("tensors have different axes")
        other = other.permute(self.axes) if other.axes != self.axes else other
        if other.shape != self.shape:
            raise DimensionError("tensors have different shapes")
        return other

    def combine(self, other, f, zero=None):
        """Entrywise combination of two tensors on the same axes."""
        other = self._aligned(other)
        new_zero = f(self.zero, other.zero) if zero is None else zero
        return Tensor(self.axes, self.shape, [f(self[i], other[i]) for i in self.indices()],
                      new_zero, self.storage)

    def __add__(self, other):
        return self.combine(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self.combine(other, lambda a, b: a - b)

    def scale(self, c):
        return self.map(lambda v: v * c)

    def __eq__(self, other):
        """Mathematical equality: same labelled entries, whatever the storage
        and whatever the order of the axes."""
        if not isinstance(other, Tensor):
            return NotImplemented
        if set(self.axes) != set(other.axes) or self.zero != other.zero:
            return False
        other = other.permute(self.axes) if other.axes != self.axes else other
        return self.shape == other.shape and self.nonzero() == other.nonzero()

    __hash__ = None

    def __repr__(self):
        return f"Tensor(axes={self.axes}, shape={self.shape}, {self.storage}, nnz={len(self.items())})"


def contract(tensors, output, sr=sr_mod.RATIONAL):
    """Generalised sum of products.

    Multiplies the tensors entrywise on shared axis labels and sums, in the
    semiring, over every label not in ``output``. With an empty ``output``
    the result is a scalar. Each tensor's zero must be the semiring's zero.
    """
    tensors = list(tensors)
    output = tuple(output)
    if not tensors:
        raise DimensionError("contract needs at least one tensor")
    for t in tensors:
        for v in (t._dense if t._dense is not None else t._sparse.values()):
            if not sr.contains(v):
                raise StrictTypeError(f"{v!r} is not an element of the {sr.name} semiring")
    extents = {}
    for t in tensors:
        if t.zero != sr.zero:
            raise DomainError(f"tensor zero {t.zero!r} is not the zero of the {sr.name} semiring")
        for a, n in zip(t.axes, t.shape):
            if extents.setdefault(a, n) != n:
                raise DimensionError(f"axis {a!r} has extents {extents[a]} and {n}")
    for a in output:
        if a not in extents:
            raise DimensionError(f"output axis {a!r} does not appear in any tensor")
    if len(set(output)) != len(output):
        raise DimensionError("output axes must be distinct")

    # Running relation: (labels, {assignment tuple: value}), joined one
    # tensor at a time; a label is summed out once no later tensor needs it.
    labels, table = (), {(): sr.one}
    for pos, t in enumerate(tensors):
        needed_later = set(output)
        for later in tensors[pos + 1:]:
            needed_later.update(later.axes)
        shared = [a for a in t.axes if a in labels]
        fresh = [a for a in t.axes if a not in labels]
        s_run = [labels.index(a) for a in shared]
        s_ten = [t.axes.index(a) for a in shared]
        f_ten = [t.axes.index(a) for a in fresh]
        buckets = {}
        for idx, v in t.items():
            buckets.setdefault(tuple(idx[k] for k in s_ten), []).append(
                (tuple(idx[k] for k in f_ten), v))
        joined_labels = labels + tuple(fresh)
        keep = [k for k, a in enumerate(joined_labels) if a in needed_later]
        new_table = {}
        for assign, val in table.items():
            for extra, v in buckets.get(tuple(assign[k] for k in s_run), ()):
                full = assign + extra
                key = tuple(full[k] for k in keep)
                term = sr.mul(val, v)
                new_table[key] = sr.add(new_table[key], term) if key in new_table else term
        labels = tuple(joined_labels[k] for k in keep)
        table = new_table
    if not output:
        return table.get((), sr.zero)
    order = [labels.index(a) for a in output]
    data = {tuple(i[k] for k in order): v for i, v in table.items()}
    storage = "dense" if all(t.storage == "dense" for t in tensors) else "sparse"
    return Tensor(output, [extents[a] for a in output], data, sr.zero, storage)


def outer(a, b, sr=sr_mod.RATIONAL):
    """Tensor product of two tensors with disjoint axes."""
    if set(a.axes) & set(b.axes):
        raise DimensionError("outer product needs disjoint axes")
    return contract([a, b], a.axes + b.axes, sr)
