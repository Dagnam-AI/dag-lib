"""Say, at most once a day and only to a person at a terminal, that a newer version exists.

The platform names the latest client version in a response header. The clients only remember it,
and the ``dagnam`` command writes the line as it ends: used as a package, nothing is ever written.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
import os
from pathlib import Path
import re
from typing import TextIO

from dagnam._core import config
from dagnam._core.exceptions import DagnamError
from dagnam._core.wire import installed_version

HEADER = "dagnam-latest-client"
OPT_OUT = "DAGNAM_NO_UPDATE_NOTICE"
_DAY = 86_400
# Digits only: nothing else the server sends can reach the terminal.
_RELEASE = re.compile(r"([0-9]{1,9})\.([0-9]{1,9})\.([0-9]{1,9})")
_PRE_RELEASE = re.compile(r"\.?(?:a|b|rc|dev)[0-9]")

_latest: tuple[int, ...] | None = None


def note(headers: Mapping[str, str]) -> None:
    """Remember the highest ``MAJOR.MINOR.PATCH`` an answer has named; ignore anything else."""
    global _latest
    found = _RELEASE.fullmatch(str(headers.get(HEADER, "")))
    if found is None:
        return
    seen = tuple(int(part) for part in found.groups())
    _latest = seen if _latest is None else max(_latest, seen)


def line(installed: str) -> str | None:
    """The sentence to show when a remembered version is above ``installed``, else ``None``."""
    found = _RELEASE.match(installed)
    if _latest is None or found is None:
        return None
    current = tuple(int(part) for part in found.groups())
    # A release candidate is older than the release it is a candidate for.
    final = _PRE_RELEASE.match(installed, found.end()) is None
    if _latest < current or (_latest == current and final):
        return None
    latest = ".".join(str(part) for part in _latest)
    return (
        f"A newer dagnam is available: {latest} (installed: {installed}). "
        "Upgrade with: pip install --upgrade dagnam"
    )


def _said_today(stamp: Path, now: float) -> bool:
    try:
        return 0 <= now - stamp.stat().st_mtime < _DAY
    except OSError:
        return False


def emit(stream: TextIO | None, *, now: float, stamp: Path) -> bool:
    """Write :func:`line` to a terminal ``stream``, once per day as recorded by ``stamp``.

    True when written. No stream, a broken one, or an unwritable stamp never raises.
    ``stream`` is ``None`` when the process has no standard error: ``print(file=None)`` would
    write to standard output instead.
    """
    text = line(installed_version())
    if stream is None or text is None or os.environ.get(OPT_OUT):
        return False
    try:
        if not stream.isatty() or _said_today(stamp, now):
            return False
        print(text, file=stream, flush=True)
    except (OSError, ValueError):  # a closed or broken stream
        return False
    with suppress(OSError, DagnamError):
        config.prepare_directory()  # refuses a settings folder that is linked or someone else's
        stamp.touch(mode=0o600)
        os.utime(stamp, (now, now))
    return True
