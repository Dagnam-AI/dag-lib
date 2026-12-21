"""The shape of an API v2 request: where paths start, how they are built, how the client names itself.

Imports nothing from the package, so every layer may use it.
"""

from __future__ import annotations

from importlib import metadata
import re
from urllib.parse import quote

API_BASE = "/v2"
BUILD_PATH = "/health/build"
PROBLEM_JSON = "application/problem+json"

_SEGMENT = re.compile(r"\{(\w+)\}")


def installed_version() -> str:
    """The version of the installed ``dagnam`` distribution, ``"unknown"`` when it is not installed.

    Not a number on purpose: a platform that decides whether a library is too old from its
    ``User-Agent`` must read an unparseable version as "not too old", never as version 0.
    """
    try:
        return metadata.version("dagnam")
    except metadata.PackageNotFoundError:
        return "unknown"


USER_AGENT = f"dagnam/{installed_version()}"


def _segment(value: object) -> str:
    text = str(value)
    if text in {"", ".", ".."}:
        raise ValueError(f"path segment {text!r} would change the route")
    return quote(text, safe="")


def v2(template: str, /, **segments: object) -> str:
    """``/v2`` plus ``template`` with each ``{name}`` filled by a percent-encoded segment.

    A segment that is empty, ``.`` or ``..`` is refused: it would address another route. A
    missing segment is a ``KeyError`` and a surplus one a ``ValueError``: both are mistakes in
    the calling code, not in what a user typed.
    """
    names = set(_SEGMENT.findall(template))
    if unused := sorted(set(segments) - names):
        raise ValueError(f"unused path segments: {', '.join(unused)}")
    return API_BASE + _SEGMENT.sub(lambda found: _segment(segments[found.group(1)]), template)
