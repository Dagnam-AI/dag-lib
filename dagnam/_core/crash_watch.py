"""Whether an uncaught exception is ending this process.

An exit handler is not told how the process leaves. ``sys.excepthook`` runs before it, and only
for an uncaught exception (``KeyboardInterrupt`` included, ``SystemExit`` not).
"""

from __future__ import annotations

from collections.abc import Callable
import sys
from types import TracebackType


def watch() -> Callable[[], bool]:
    """Chain onto ``sys.excepthook``; the answer says whether it has been reached since.

    A call of the hook by hand is not counted: the interpreter alone sets ``sys.last_value``
    first. At an interactive prompt an exception ends nothing, so it is not counted either.
    """
    crashed = False
    previous = sys.excepthook

    def hook(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        nonlocal crashed
        uncaught = getattr(sys, "last_value", None) is error
        crashed = crashed or (uncaught and not hasattr(sys, "ps1"))
        previous(kind, error, trace)

    sys.excepthook = hook
    return lambda: crashed
