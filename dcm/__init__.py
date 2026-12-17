"""Discrete Computational Mathematics: an exact, certified foundation.

The package is layered; a module may import from layers below it and never
from above.

    L0  dcm.core          types, coercion, results, budgets, random bits
    L1  dcm.scalar        rationals, residues, fixed point, intervals,
                          algebraic numbers, computable reals, symbolic
                          expressions, semirings
    L2  dcm.structure     tensors, graphs, polynomials, weighted spaces,
                          partitions and hierarchies, multisets, streams
    L3  dcm.operators     linear algebra, modular solvers, spectra, discrete
                          calculus, transforms, combinatorics, aggregation
        dcm.certify       independent certificate checking
    L4  dcm.probability   spaces, Bayes, Markov kernels, sampling, inference
        dcm.stats         sufficient statistics, ranks, exact tests
        dcm.information   entropy, divergences, codes, description length
        dcm.optimise      linear, integer and quadratic programmes, search
        dcm.geometry      exact predicates, simplicial homology
        dcm.dynamics      finite systems, decision processes
    L5  dcm.learn         regression, lasso, trees, clustering, lattices

The five interface contracts of the specification are exported here.
"""

from .certify import Invalid, Valid, verify
from .core import (BitSource, Budget, Comparison, DcmError, DimensionError, DomainError, Ordering,
                   Q, ResourceLimit, StrictTypeError, Unresolved)
from .operators.linalg import AffineFamily, Inconsistent, Unique, solve
from .scalar import compare, enclose as refine


def aggregate(a, b):
    """Combine the statistics of two disjoint, compatibly encoded datasets.

    Defined for the types whose combination is exact and associative:
    ``stats.sufficient.Gram`` and ``structure.weighted.Evidence``. Normalised
    objects such as distributions do not aggregate, because they have
    forgotten how much data they stand for.
    """
    from .stats.sufficient import Gram
    from .structure.weighted import Evidence

    for kind in (Gram, Evidence):
        if isinstance(a, kind) and isinstance(b, kind):
            return a + b
    raise StrictTypeError(f"cannot aggregate {type(a).__name__} with {type(b).__name__}")


__all__ = ["AffineFamily", "BitSource", "Budget", "Comparison", "DcmError", "DimensionError",
           "DomainError", "Inconsistent", "Invalid", "Ordering", "Q", "ResourceLimit",
           "StrictTypeError", "Unique", "Unresolved", "Valid", "aggregate", "compare", "refine",
           "solve", "verify"]
