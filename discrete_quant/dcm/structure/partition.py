"""Partitions, coarsening maps and multiresolution hierarchies.

A ``Partition`` splits a finite universe into disjoint non-empty cells. A
``Hierarchy`` is a chain of finite state spaces S0, S1, ... of increasing
resolution with a coarsening map from each level to the one before.

Mass moves down the hierarchy (fine to coarse) by summation over the fibres
of the coarsening map, and that is always well defined. Moving up is not: a
coarse object has a whole family of compatible refinements. ``refinements``
describes that family and the named constructors pick one member under a
stated rule.
"""

from fractions import Fraction
from itertools import product

from ..core import DimensionError, DomainError, Q, StrictTypeError, is_int, require_int


class Partition:
    __slots__ = ("cells", "_cell_of")

    def __init__(self, cells):
        self.cells = tuple(frozenset(c) for c in cells)
        self._cell_of = {}
        for i, c in enumerate(self.cells):
            if not c:
                raise DomainError("empty cell")
            for x in c:
                if x in self._cell_of:
                    raise DomainError(f"element {x!r} lies in two cells")
                self._cell_of[x] = i

    @classmethod
    def from_labels(cls, labels):
        """Group elements by a label: {element: label}."""
        groups = {}
        for x, lab in labels.items():
            groups.setdefault(lab, []).append(x)
        return cls(groups.values())

    @classmethod
    def discrete(cls, universe):
        return cls([[x] for x in universe])

    @classmethod
    def trivial(cls, universe):
        return cls([list(universe)])

    @property
    def universe(self):
        return frozenset(self._cell_of)

    def cell_of(self, x):
        try:
            return self._cell_of[x]
        except KeyError:
            raise DomainError(f"{x!r} is not in the universe") from None

    def refines(self, other):
        """True when every cell of self lies inside one cell of other."""
        if self.universe != other.universe:
            raise DimensionError("partitions of different universes")
        return all(len({other.cell_of(x) for x in c}) == 1 for c in self.cells)

    def coarsening_map(self, other):
        """Cell index of self -> cell index of other (self must refine other)."""
        if not self.refines(other):
            raise DomainError("the partition does not refine the target")
        return [other.cell_of(next(iter(c))) for c in self.cells]

    def meet(self, other):
        """Coarsest common refinement."""
        if self.universe != other.universe:
            raise DimensionError("partitions of different universes")
        groups = {}
        for x in self.universe:
            groups.setdefault((self.cell_of(x), other.cell_of(x)), []).append(x)
        # cells ordered by (cell of self, cell of other), not by hash order
        return Partition([groups[k] for k in sorted(groups)])

    def join(self, other):
        """Finest common coarsening."""
        if self.universe != other.universe:
            raise DimensionError("partitions of different universes")
        parent = {x: x for x in self.universe}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for part in (self, other):
            for c in part.cells:
                items = list(c)
                for y in items[1:]:
                    parent[find(y)] = find(items[0])
        groups, order = {}, []
        for c in self.cells:              # components in order of first cell of self
            root = find(next(iter(c)))
            if root not in groups:
                groups[root] = []
                order.append(root)
            groups[root].extend(c)
        return Partition([groups[r] for r in order])

    def push_forward(self, weights):
        """Sum element weights {element: w} within each cell."""
        out = [0] * len(self.cells)
        for x, w in weights.items():
            out[self.cell_of(x)] += w
        return out

    def __eq__(self, other):
        return isinstance(other, Partition) and set(self.cells) == set(other.cells)

    def __hash__(self):
        return hash(frozenset(self.cells))

    def __len__(self):
        return len(self.cells)

    def __repr__(self):
        return f"Partition({[sorted(c, key=repr) for c in self.cells]})"


class Hierarchy:
    """A refinement system: level sizes and coarsening maps.

    ``maps[k][i]`` is the state of level k that state i of level k+1
    coarsens to. Every coarse state must have at least one fine state above
    it (the maps are onto).
    """

    def __init__(self, sizes, maps):
        self.sizes = list(sizes)
        self.maps = [list(m) for m in maps]
        if len(self.maps) != len(self.sizes) - 1:
            raise DimensionError("one map is needed between each pair of adjacent levels")
        for k, m in enumerate(self.maps):
            if len(m) != self.sizes[k + 1]:
                raise DimensionError(f"map {k} must list every state of level {k + 1}")
            if any(not is_int(i) or not 0 <= i < self.sizes[k] for i in m):
                raise DomainError(f"map {k} points outside level {k}")
            if set(m) != set(range(self.sizes[k])):
                raise DomainError(f"map {k} is not onto level {k}")

    @classmethod
    def dyadic(cls, levels, base=1):
        """Each state splits in two at every level: sizes base, 2 base, ..."""
        sizes = [base << k for k in range(levels)]
        return cls(sizes, [[i // 2 for i in range(sizes[k + 1])] for k in range(levels - 1)])

    @property
    def depth(self):
        return len(self.sizes)

    def fibre(self, level, state):
        """States of level+1 that coarsen to ``state`` of ``level``."""
        return [i for i, parent in enumerate(self.maps[level]) if parent == state]

    def coarsen(self, weights, level, to=None):
        """Push weights on ``level`` down to level ``to`` (default: one step)."""
        to = level - 1 if to is None else to
        if not 0 <= to <= level < self.depth:
            raise DomainError("bad levels")
        if len(weights) != self.sizes[level]:
            raise DimensionError("weights do not match the level")
        out = list(weights)
        for k in range(level - 1, to - 1, -1):
            nxt = [0] * self.sizes[k]
            for i, w in enumerate(out):
                nxt[self.maps[k][i]] += w
            out = nxt
        return out

    def consistent(self, fine, fine_level, coarse, coarse_level):
        """True when the fine weights aggregate exactly to the coarse ones."""
        return self.coarsen(fine, fine_level, coarse_level) == list(coarse)

    def refinements(self, weights, level):
        """Every non-negative integer refinement of integer weights to
        level+1. The number of members is finite but grows quickly; this is
        a generator."""
        if len(weights) != self.sizes[level]:
            raise DimensionError("weights do not match the level")
        fibres = [self.fibre(level, s) for s in range(self.sizes[level])]
        choices = [list(_compositions(w, len(f))) for w, f in zip(weights, fibres)]
        for combo in product(*choices):
            out = [0] * self.sizes[level + 1]
            for fib, split in zip(fibres, combo):
                for i, v in zip(fib, split):
                    out[i] = v
            yield out

    def count_refinements(self, weights, level):
        from math import comb
        total = 1
        for s, w in enumerate(weights):
            k = len(self.fibre(level, s))
            total *= comb(w + k - 1, k - 1)
        return total

    def _masses(self, weights, level):
        """Non-negative masses on a level that has a finer level above it."""
        require_int(level, "level")
        if not 0 <= level < len(self.sizes) - 1:
            raise DomainError("no finer level to refine to")
        weights = [w if is_int(w) else Q(w) for w in weights]
        if len(weights) != self.sizes[level]:
            raise DimensionError("weights do not match the level")
        if any(w < 0 for w in weights):
            raise DomainError("masses must be non-negative")
        return weights

    def refine_even(self, weights, level):
        """Split each integer mass as evenly as possible over its fibre; the
        remainder goes to the first states of the fibre. Preserves the
        coarse weights exactly."""
        weights = self._masses(weights, level)
        if any(not is_int(w) for w in weights):
            raise StrictTypeError("even refinement splits integer masses")
        out = [0] * self.sizes[level + 1]
        for s, w in enumerate(weights):
            fib = self.fibre(level, s)
            q, r = divmod(w, len(fib))
            for j, i in enumerate(fib):
                out[i] = q + (1 if j < r else 0)
        return out

    def refine_proportional(self, weights, level, prior):
        """Split each mass in proportion to prior weights on level+1,
        returning rationals. A fibre with zero prior mass and positive
        weight has no proportional refinement."""
        weights = self._masses(weights, level)
        prior = [Q(v) for v in prior]
        if len(prior) != self.sizes[level + 1]:
            raise DimensionError("prior does not match the finer level")
        if any(v < 0 for v in prior):
            raise DomainError("prior weights must be non-negative")
        out = [Fraction(0)] * self.sizes[level + 1]
        for s, w in enumerate(weights):
            fib = self.fibre(level, s)
            mass = sum((Q(prior[i]) for i in fib), Fraction(0))
            if mass == 0:
                if w != 0:
                    raise DomainError(f"state {s} has weight but its fibre has no prior mass")
                continue
            for i in fib:
                out[i] = Q(w) * Q(prior[i]) / mass
        return out


def _compositions(n, k):
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _compositions(n - first, k - 1):
            yield (first,) + rest
