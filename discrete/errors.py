"""Exception types for the exact numeric core."""


class DiscreteError(Exception):
    """Base class for all errors raised by the discrete core."""


class StrictTypeError(DiscreteError, TypeError):
    """A float (or other non-exact value) reached the strict core."""


class UndefinedError(DiscreteError, ArithmeticError):
    """The requested quantity is mathematically undefined on this input
    (e.g. correlation of a constant series, variance with n < 2)."""


class ScaleMismatchError(DiscreteError, ValueError):
    """Two fixed-point values with different scales were combined."""


class UnitMismatchError(DiscreteError, ValueError):
    """Two money values with different currency or quantum were combined."""


class OffLadderError(DiscreteError, ValueError):
    """A price or tick index is not a valid state of the ladder."""


class LadderVersionError(DiscreteError, ValueError):
    """Tick states from different ladder versions were combined."""
