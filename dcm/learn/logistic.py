"""Classification with rational odds, and certified logistic loss.

Logistic regression needs exp and log, so its loss is not rational. Two
routes are provided.

* ``NaiveBayes``: a categorical model whose posterior odds are ratios of
  integer counts. Everything is exact, including ties.
* ``log_loss``: the logistic loss of given rational coefficients as a
  computable real, and ``compare_log_loss`` to decide which of two
  candidate coefficient vectors fits better. This certifies a comparison
  between candidates; it does not produce the minimiser, which is
  transcendental in general.
"""

from fractions import Fraction

from ..core import DimensionError, DomainError, Q, require_int
from ..scalar import compare, computable
from ..scalar.computable import Real
from ..structure.weighted import Distribution


class NaiveBayes:
    """Categorical naive Bayes with add-``smoothing`` counts.

    ``cardinalities`` lists the number of values of each feature; feature
    values are ints in range. With smoothing 0 an unseen value has
    probability zero and can rule a class out entirely.
    """

    def __init__(self, cardinalities, smoothing=1):
        self.card = [require_int(c, "cardinality") for c in cardinalities]
        require_int(smoothing, "smoothing")
        if smoothing < 0 or any(c < 1 for c in self.card):
            raise DomainError("smoothing must be non-negative and cardinalities positive")
        self.smoothing = smoothing
        self.class_counts = {}
        self.feature_counts = {}

    def observe(self, row, label):
        if len(row) != len(self.card):
            raise DimensionError("row has the wrong number of features")
        for v, c in zip(row, self.card):
            if not isinstance(v, int) or not 0 <= v < c:
                raise DomainError(f"feature value {v!r} is out of range")
        self.class_counts[label] = self.class_counts.get(label, 0) + 1
        table = self.feature_counts.setdefault(label, [[0] * c for c in self.card])
        for j, v in enumerate(row):
            table[j][v] += 1
        return self

    def fit(self, rows, labels):
        for r, lab in zip(rows, labels):
            self.observe(r, lab)
        return self

    def weights(self, row):
        """Unnormalised posterior weight of each class, as exact rationals."""
        if not self.class_counts:
            raise DomainError("no observations")
        out = {}
        for label, n in self.class_counts.items():
            w = Fraction(n)
            for j, v in enumerate(row):
                num = self.feature_counts[label][j][v] + self.smoothing
                den = n + self.smoothing * self.card[j]
                w *= Fraction(num, den)
            out[label] = w
        return out

    def posterior(self, row):
        w = self.weights(row)
        if all(v == 0 for v in w.values()):
            raise DomainError("every class has probability zero for this row")
        return Distribution(w)

    def predict(self, row):
        """(label, tied labels): ties go to the first label in sorted order."""
        w = self.weights(row)
        best = max(w.values())
        tied = sorted((lab for lab, v in w.items() if v == best), key=repr)
        return tied[0], tied


def _margins(beta, xs, ys):
    beta = [Q(b) for b in beta]
    out = []
    for row, y in zip(xs, ys):
        if y not in (0, 1):
            raise DomainError("labels must be 0 or 1")
        if len(row) != len(beta):
            raise DimensionError("row and coefficients differ in length")
        z = sum((Q(v) * b for v, b in zip(row, beta)), Fraction(0))
        out.append(z if y == 1 else -z)
    return out


def sigmoid(z):
    """1 / (1 + exp(-z)) as a computable real."""
    return 1 / (1 + computable.exp(-Real.of(z)))


def log_loss(beta, xs, ys):
    """Sum over observations of log(1 + exp(-margin)), a computable real."""
    total = Real.of(0)
    for m in _margins(beta, xs, ys):
        total = total + computable.log(1 + computable.exp(Real.of(-m)))
    return total


def compare_log_loss(beta_a, beta_b, xs, ys, budget=None):
    """Comparison of the losses of two candidates: LESS means beta_a fits
    better. UNDETERMINED when they cannot be separated within the budget
    (in particular when the two candidates are the same)."""
    return compare(log_loss(beta_a, xs, ys), log_loss(beta_b, xs, ys), budget)


def gradient_enclosure(beta, xs, ys, bits=40):
    """Rational intervals containing each component of the loss gradient."""
    beta = [Q(b) for b in beta]
    out = [Real.of(0)] * len(beta)
    for row, y in zip(xs, ys):
        z = sum((Q(v) * b for v, b in zip(row, beta)), Fraction(0))
        resid = sigmoid(z) - y
        for j, v in enumerate(row):
            if Q(v) != 0:
                out[j] = out[j] + resid * Q(v)
    return [r.enclose(bits) for r in out]
