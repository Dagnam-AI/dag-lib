"""The compiled dataset engine of ``dagnam-core``, when this process has one.

The one place that imports it. The Python in ``_polars_utils`` and ``assign`` is the
reference: it gives the same results and runs where there is no engine.
"""

from __future__ import annotations

from typing import Any

ENGINE_API = 1
"""The binding contract this release was written against."""

_core: Any = None
# An optional import: where there is no native wheel (free-threaded 3.13, PyPy, Windows on Arm,
# an older glibc) ``dagnam-core`` installs a stub whose ``engine`` raises ImportError. That is the
# only exception caught: any other is a defect to see.
try:
    from dagnam_core import engine as _core
except ImportError:
    _core = None

_ACTIVE: Any = _core if getattr(_core, "ENGINE_API", None) == ENGINE_API else None


def active() -> Any:
    """The compiled engine, or ``None`` when the Python code runs."""
    return _ACTIVE
