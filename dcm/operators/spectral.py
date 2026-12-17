"""Exact spectral quantities.

Eigenvalues are roots of the characteristic polynomial and are represented
as real algebraic numbers with exact multiplicities. Repeated eigenvalues
are therefore reported as such instead of being split by rounding, and a
spectral gap is an exact algebraic number that can be compared with zero or
with any threshold.

Eigenvectors are returned for rational eigenvalues only. Eigenvectors for
irrational eigenvalues need arithmetic in a number field, which this
reference implementation does not provide.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..core import DimensionError, DomainError
from ..scalar import qpoly
from ..scalar.algebraic import Algebraic
from . import linalg


@dataclass(frozen=True)
class Spectrum:
    """Real eigenvalues in increasing order with multiplicities.
    ``complex_count`` eigenvalues (with multiplicity) are not real."""

    eigenvalues: tuple
    multiplicities: tuple
    complex_count: int

    @property
    def all_real(self):
        return self.complex_count == 0

    def pairs(self):
        return list(zip(self.eigenvalues, self.multiplicities))


def spectrum(a):
    a = linalg.matrix(a)
    n = len(a)
    if n == 0:
        raise DimensionError("empty matrix")
    cp = qpoly.norm(linalg.charpoly(a))
    found = []
    for factor, mult in qpoly.squarefree_factors(cp):
        for root in Algebraic.roots(factor):
            found.append((root, mult))
    found.sort(key=_Key)
    return Spectrum(tuple(r for r, _ in found), tuple(m for _, m in found),
                    n - sum(m for _, m in found))


class _Key:
    """Sort key giving algebraic numbers their exact order."""

    __slots__ = ("v",)

    def __init__(self, pair):
        self.v = pair[0]

    def __lt__(self, other):
        return self.v < other.v


def eigenvectors(a, eigenvalue):
    """A basis of the eigenspace of a rational eigenvalue (possibly empty)."""
    a = linalg.matrix(a)
    lam = Fraction(eigenvalue)
    shifted = [[x - (lam if i == j else 0) for j, x in enumerate(row)] for i, row in enumerate(a)]
    return linalg.nullspace(shifted)


def is_symmetric(a):
    return all(a[i][j] == a[j][i] for i in range(len(a)) for j in range(i))


def spectral_gap(a):
    """For a symmetric matrix: (largest eigenvalue, its multiplicity, gap to
    the next distinct eigenvalue or None when there is only one)."""
    a = linalg.matrix(a)
    if not is_symmetric(a):
        raise DomainError("spectral_gap needs a symmetric matrix")
    sp = spectrum(a)
    top, mult = sp.eigenvalues[-1], sp.multiplicities[-1]
    gap = top - sp.eigenvalues[-2] if len(sp.eigenvalues) > 1 else None
    return top, mult, gap


def explained_share_exceeds(a, k, threshold):
    """Exact test: do the k largest eigenvalues (with multiplicity) of a
    symmetric positive semidefinite matrix carry more than ``threshold`` of
    the trace? Raises when the k-th and (k+1)-th eigenvalues are equal, since
    the top-k subspace is then not defined."""
    a = linalg.matrix(a)
    sp = spectrum(a)
    if not is_symmetric(a) or sp.eigenvalues[0] < 0:
        raise DomainError("needs a symmetric positive semidefinite matrix")
    expanded = []
    for lam, m in reversed(sp.pairs()):
        expanded.extend([lam] * m)
    if not 0 < k <= len(expanded):
        raise DomainError("k out of range")
    if k < len(expanded) and expanded[k - 1] == expanded[k]:
        raise DomainError("the k-th eigenvalue is repeated: the top-k subspace is not defined")
    top = expanded[0]
    for lam in expanded[1:k]:
        top = top + lam
    return top > Fraction(threshold) * linalg.trace(a)
