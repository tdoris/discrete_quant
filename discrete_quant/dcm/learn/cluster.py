"""K-means and nearest neighbours with exact distances.

Centroids are rational, squared distances are compared exactly, and the
cases a floating-point implementation resolves by accident are resolved by
stated rules: a point equidistant from two centroids goes to the lower
index, and an emptied cluster is handled by a named policy. Lloyd's
iteration then terminates exactly, at a fixed point of the assignment.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..core import DimensionError, DomainError, Q, require_int

EMPTY_POLICIES = ("error", "keep", "drop")


def _points(points):
    out = [tuple(Q(c) for c in p) for p in points]
    if not out:
        raise DimensionError("no points")
    if any(len(p) != len(out[0]) for p in out):
        raise DimensionError("points differ in dimension")
    return out


def squared_distance(a, b):
    return sum(((x - y) ** 2 for x, y in zip(a, b)), Fraction(0))


def assign(points, centroids):
    """Index of the nearest centroid for each point; ties to the lower index."""
    labels = []
    for p in points:
        best, best_d = 0, squared_distance(p, centroids[0])
        for k in range(1, len(centroids)):
            d = squared_distance(p, centroids[k])
            if d < best_d:
                best, best_d = k, d
        labels.append(best)
    return labels


def inertia(points, centroids, labels):
    return sum((squared_distance(p, centroids[k]) for p, k in zip(points, labels)), Fraction(0))


@dataclass(frozen=True)
class KMeansResult:
    centroids: tuple
    labels: tuple
    inertia: Fraction
    iterations: int


def kmeans(points, initial, empty="error", max_iterations=None):
    """Lloyd's algorithm from the given initial centroids.

    empty   what to do when a cluster loses all its points:
            "error" raise, "keep" leave its centroid where it was,
            "drop" remove the cluster.
    The iteration stops when the assignment repeats. Each step does not
    increase the exact inertia and there are finitely many assignments, so
    this happens without any tolerance.
    """
    if empty not in EMPTY_POLICIES:
        raise DomainError(f"empty must be one of {EMPTY_POLICIES}")
    points = _points(points)
    centroids = _points(initial)
    if len(centroids[0]) != len(points[0]):
        raise DimensionError("centroids and points differ in dimension")
    labels, iterations = None, 0
    while True:
        new_labels = assign(points, centroids)
        if new_labels == labels:
            break
        labels = new_labels
        iterations += 1
        if max_iterations is not None and iterations > max_iterations:
            raise DomainError("iteration limit reached before the assignment settled")
        updated, kept = [], []
        for k in range(len(centroids)):
            members = [p for p, lab in zip(points, labels) if lab == k]
            if members:
                dim = len(members[0])
                updated.append(tuple(sum((m[i] for m in members), Fraction(0)) / len(members)
                                     for i in range(dim)))
                kept.append(k)
            elif empty == "error":
                raise DomainError(f"cluster {k} is empty")
            elif empty == "keep":
                updated.append(centroids[k])
                kept.append(k)
        if empty == "drop" and len(kept) != len(centroids):
            labels = None   # indices changed: reassign from scratch
        centroids = updated
    return KMeansResult(tuple(centroids), tuple(labels), inertia(points, centroids, labels),
                        iterations)


def nearest(points, query, k):
    """Indices of the k nearest points, ordered by (distance, index), and
    the indices tied with the k-th at the boundary but left out."""
    points = _points(points)
    q = tuple(Q(c) for c in query)
    if len(q) != len(points[0]):
        raise DimensionError("query and points differ in dimension")
    require_int(k, "k")
    if not 1 <= k <= len(points):
        raise DomainError("k out of range")
    ranked = sorted(range(len(points)), key=lambda i: (squared_distance(points[i], q), i))
    chosen = ranked[:k]
    edge = squared_distance(points[chosen[-1]], q)
    left_out = [i for i in ranked[k:] if squared_distance(points[i], q) == edge]
    return chosen, left_out


def knn_classify(points, labels, query, k):
    """(label, votes, tied labels, boundary ties). The label is the first
    in sorted order among those with the most votes."""
    chosen, left_out = nearest(points, query, k)
    votes = {}
    for i in chosen:
        votes[labels[i]] = votes.get(labels[i], 0) + 1
    best = max(votes.values())
    tied = sorted((lab for lab, c in votes.items() if c == best), key=repr)
    return tied[0], votes, tied, left_out
