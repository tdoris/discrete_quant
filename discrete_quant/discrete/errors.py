"""Exception types for the finance package.

They extend the foundation's hierarchy (``dcm.core``), so an error raised by
a foundation routine on behalf of this package is caught by the same handlers.
"""

from ..dcm.core import DcmError, DomainError, StrictTypeError
from ..dcm.stats.schema import SchemaError

# The base class and the strict-type error are the foundation's own.
DiscreteError = DcmError

__all__ = ["DiscreteError", "StrictTypeError", "UndefinedError", "ScaleMismatchError", "SchemaError",
           "UnitMismatchError", "OffLadderError", "LadderVersionError"]


class UndefinedError(DomainError, ArithmeticError):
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
