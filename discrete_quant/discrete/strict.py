"""Strict-mode type checks: the core accepts Python ``int`` only.

``bool`` is rejected (it is an ``int`` subclass but never a quantity), and so
are fixed-width integers such as ``numpy.int64``, which can overflow silently.
Convert at the boundary with ``int(x)``. The check is the foundation's.
"""

from ..dcm.core import require_int

__all__ = ["require_int"]
