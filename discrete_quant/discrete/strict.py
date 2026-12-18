"""Strict-mode type checks: the core accepts Python ``int`` only.

``bool`` is rejected (it is an ``int`` subclass but never a quantity), and so
are fixed-width integers such as ``numpy.int64``, which can overflow silently.
Convert at the boundary with ``int(x)``.
"""

from .errors import StrictTypeError


def require_int(value, name="value"):
    if type(value) is not int:
        raise StrictTypeError(
            f"{name} must be a Python int in the strict core, "
            f"got {type(value).__name__}"
        )
    return value
