"""Aggregations with explicit identities for empty input.

``total`` and ``product`` return the semiring's identities on empty input.
``minimum`` and ``maximum`` have no identity in an ordinary ordered domain,
so on empty input they raise unless a default is given.
"""

from fractions import Fraction

from ..core import DimensionError, DomainError, Q, is_rational, require_exact
from ..scalar import semiring as sr_mod

_MISSING = object()


def total(values, sr=sr_mod.RATIONAL):
    return sr.sum(sr.check(v) for v in values)


def product(values, sr=sr_mod.RATIONAL):
    return sr.product(sr.check(v) for v in values)


def count(values, where=None):
    return sum(1 for v in values if where is None or where(v))


def _extreme(values, default, better, name):
    it = iter(require_exact(values))
    try:
        best = next(it)
    except StopIteration:
        if default is _MISSING:
            raise DomainError(f"{name} of an empty collection has no value") from None
        return default
    for v in it:
        if better(v, best):
            best = v
    return best


def minimum(values, default=_MISSING):
    return _extreme(values, default, lambda a, b: a < b, "minimum")


def maximum(values, default=_MISSING):
    return _extreme(values, default, lambda a, b: a > b, "maximum")


def argmin(values, key=None):
    """Indices of every minimal element: ties are reported, not broken."""
    values = list(values)
    if not values:
        raise DomainError("argmin of an empty collection has no value")
    keys = [key(v) for v in values] if key else values
    best = minimum(keys)
    return [i for i, k in enumerate(keys) if k == best]


def argmax(values, key=None):
    values = list(values)
    if not values:
        raise DomainError("argmax of an empty collection has no value")
    keys = [key(v) for v in values] if key else values
    best = maximum(keys)
    return [i for i, k in enumerate(keys) if k == best]


def mean(values):
    values = [Q(v) for v in values]
    if not values:
        raise DomainError("mean of an empty collection has no value")
    return sum(values, Fraction(0)) / len(values)


def weighted_mean(values, weights):
    values, weights = [Q(v) for v in values], [Q(w) for w in weights]
    if len(values) != len(weights):
        raise DimensionError("values and weights differ in length")
    if any(w < 0 for w in weights):
        raise DomainError("weights must be non-negative")
    w = sum(weights, Fraction(0))
    if w == 0:
        raise DomainError("weights sum to zero")
    return sum((v * x for v, x in zip(values, weights)), Fraction(0)) / w


__all__ = ["argmax", "argmin", "count", "is_rational", "maximum", "mean", "minimum", "product",
           "total", "weighted_mean"]
