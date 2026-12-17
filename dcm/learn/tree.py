"""Classification trees and forests from integer counts.

A node holds the class counts of the training rows that reach it. A split
"feature j <= t" is scored by the weighted Gini impurity of its two sides,

    n_L (1 - sum (c_L / n_L)^2)  +  n_R (1 - sum (c_R / n_R)^2),

a rational number, and candidate splits are compared exactly. Equal scores
are resolved by a fixed rule (lowest feature index, then lowest threshold),
so a tree is a deterministic function of its data. A split is made only if
it strictly reduces impurity.

A forest draws its bootstrap samples and feature subsets from a
``BitSource``, so it is reproducible from the seed.
"""

from dataclasses import dataclass
from fractions import Fraction

from ..core import BitSource, DimensionError, DomainError, StrictTypeError
from ..probability.sampling import choose, uniform_int


def gini_weighted(counts):
    """n * (1 - sum (c / n)^2) for a mapping of class counts."""
    n = sum(counts.values())
    if n == 0:
        return Fraction(0)
    return n - Fraction(sum(c * c for c in counts.values()), n)


def _counts(labels):
    out = {}
    for lab in labels:
        out[lab] = out.get(lab, 0) + 1
    return out


@dataclass
class Node:
    counts: dict
    feature: object = None
    threshold: object = None
    left: object = None
    right: object = None

    @property
    def is_leaf(self):
        return self.feature is None

    def majority(self):
        """(label, tied labels): the most frequent class; ties go to the
        first label in sorted order, and the full tie set is returned."""
        best = max(self.counts.values())
        tied = sorted((lab for lab, c in self.counts.items() if c == best), key=repr)
        return tied[0], tied

    def depth(self):
        return 0 if self.is_leaf else 1 + max(self.left.depth(), self.right.depth())

    def leaves(self):
        return 1 if self.is_leaf else self.left.leaves() + self.right.leaves()


def best_split(rows, labels, features):
    """(score, feature, threshold) of the best split, or None when no split
    separates the rows. The score is the weighted impurity after splitting."""
    best = None
    total = _counts(labels)
    for j in features:
        order = sorted(range(len(rows)), key=lambda i: rows[i][j])
        left, right = {}, dict(total)
        for pos, i in enumerate(order[:-1]):
            lab = labels[i]
            left[lab] = left.get(lab, 0) + 1
            right[lab] -= 1
            if rows[order[pos + 1]][j] == rows[i][j]:
                continue
            score = gini_weighted(left) + gini_weighted(right)
            # ties go to the lowest feature index, then the lowest threshold
            if best is None or score < best[0] or (score == best[0] and j < best[1]):
                best = (score, j, rows[i][j])
    return best


def fit_tree(rows, labels, max_depth=None, min_samples=2, features=None, feature_picker=None):
    """Grow a tree. ``feature_picker(features)`` may return the subset of
    features to consider at a node (used by forests)."""
    rows, labels = [list(r) for r in rows], list(labels)
    if not rows or len(rows) != len(labels):
        raise DimensionError("rows and labels must be non-empty and of equal length")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise DimensionError("ragged rows")
    for r in rows:
        for v in r:
            if isinstance(v, float):
                raise StrictTypeError("feature values must be exact")
    features = list(range(width)) if features is None else list(features)

    def grow(idx, depth):
        node = Node(_counts(labels[i] for i in idx))
        if (len(node.counts) == 1 or len(idx) < min_samples
                or (max_depth is not None and depth >= max_depth)):
            return node
        sub_rows = [rows[i] for i in idx]
        sub_labels = [labels[i] for i in idx]
        cand = feature_picker(features) if feature_picker else features
        split = best_split(sub_rows, sub_labels, cand)
        if split is None or split[0] >= gini_weighted(node.counts):
            return node
        _, j, t = split
        node.feature, node.threshold = j, t
        node.left = grow([i for i in idx if rows[i][j] <= t], depth + 1)
        node.right = grow([i for i in idx if rows[i][j] > t], depth + 1)
        return node

    return grow(list(range(len(rows))), 0)


def leaf_for(tree, row):
    node = tree
    while not node.is_leaf:
        node = node.left if row[node.feature] <= node.threshold else node.right
    return node


def predict(tree, row):
    return leaf_for(tree, row).majority()[0]


def predict_counts(tree, row):
    """Class counts of the training rows in the leaf the row falls into."""
    return dict(leaf_for(tree, row).counts)


class Forest:
    def __init__(self, trees):
        self.trees = list(trees)

    def votes(self, row):
        out = {}
        for t in self.trees:
            lab = predict(t, row)
            out[lab] = out.get(lab, 0) + 1
        return out

    def predict(self, row):
        """(label, tied labels) by plurality of tree votes."""
        v = self.votes(row)
        best = max(v.values())
        tied = sorted((lab for lab, c in v.items() if c == best), key=repr)
        return tied[0], tied


def fit_forest(rows, labels, n_trees, bits, max_features=None, max_depth=None, min_samples=2):
    if not isinstance(bits, BitSource):
        raise StrictTypeError("a BitSource is required")
    if n_trees < 1:
        raise DomainError("n_trees must be positive")
    rows, labels = [list(r) for r in rows], list(labels)
    width = len(rows[0])
    k = width if max_features is None else max_features
    if not 1 <= k <= width:
        raise DomainError("max_features out of range")
    trees = []
    for _ in range(n_trees):
        idx = [uniform_int(len(rows), bits) for _ in range(len(rows))]
        picker = (lambda feats: choose(feats, k, bits)) if k < width else None
        trees.append(fit_tree([rows[i] for i in idx], [labels[i] for i in idx], max_depth,
                              min_samples, feature_picker=picker))
    return Forest(trees)
