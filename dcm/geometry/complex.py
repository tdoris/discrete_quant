"""Simplicial complexes, boundary maps and homology.

A complex is a set of simplices closed under taking faces. With vertices in
a fixed order each simplex has a standard orientation, and the boundary map
of dimension k is an integer matrix with rows for (k-1)-simplices and
columns for k-simplices. The composite of two successive boundary maps is
zero; ``check`` verifies it on the actual matrices.

Homology is computed over the integers: the free rank (Betti number) from
exact ranks and the torsion from the Smith normal form.
"""

from itertools import combinations

from ..core import DomainError
from ..operators import linalg


class SimplicialComplex:
    def __init__(self, simplices):
        """``simplices``: any generating set; faces are added automatically."""
        found = set()
        for s in simplices:
            verts = tuple(sorted(set(s)))
            if not verts:
                raise DomainError("empty simplex")
            for k in range(1, len(verts) + 1):
                found.update(combinations(verts, k))
        if not found:
            raise DomainError("a complex needs at least one simplex")
        self.dimension = max(len(s) for s in found) - 1
        self.simplices = [sorted(s for s in found if len(s) == k + 1)
                          for k in range(self.dimension + 1)]
        self._index = [{s: i for i, s in enumerate(level)} for level in self.simplices]

    def count(self, k):
        return len(self.simplices[k]) if 0 <= k <= self.dimension else 0

    def boundary(self, k):
        """Matrix of the boundary map from k-chains to (k-1)-chains."""
        if not 1 <= k <= self.dimension:
            raise DomainError(f"no boundary map in dimension {k}")
        rows, cols = self.count(k - 1), self.count(k)
        m = [[0] * cols for _ in range(rows)]
        for j, s in enumerate(self.simplices[k]):
            for i in range(len(s)):
                face = s[:i] + s[i + 1:]
                m[self._index[k - 1][face]][j] = (-1) ** i
        return m

    def check(self):
        """True when every composite of successive boundary maps is zero."""
        for k in range(2, self.dimension + 1):
            prod = linalg.matmul(self.boundary(k - 1), self.boundary(k), linalg.sr_mod.INTEGER)
            if any(x != 0 for row in prod for x in row):
                return False
        return True

    def _rank(self, k):
        return linalg.rank(self.boundary(k)) if 1 <= k <= self.dimension else 0

    def betti(self):
        """Betti numbers b_0, ..., b_dim: b_k = dim ker d_k - rank d_{k+1}."""
        return [self.count(k) - self._rank(k) - self._rank(k + 1)
                for k in range(self.dimension + 1)]

    def torsion(self, k):
        """Torsion coefficients of H_k: invariant factors > 1 of d_{k+1}."""
        if not 0 <= k < self.dimension:
            return []
        return [d for d in linalg.smith_invariants(self.boundary(k + 1)) if d > 1]

    def homology(self):
        """[(betti number, torsion coefficients)] for each dimension."""
        b = self.betti()
        return [(b[k], self.torsion(k)) for k in range(self.dimension + 1)]

    def euler_characteristic(self):
        return sum((-1) ** k * self.count(k) for k in range(self.dimension + 1))

    def components(self):
        return self.betti()[0]
