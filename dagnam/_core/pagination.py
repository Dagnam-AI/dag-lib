"""Cursor pages: the platform serves a list a page at a time as ``{items, next_cursor}``.

``iter_items`` walks every page and yields every item; a caller that wants one page calls the
method itself and reads ``items`` and ``next_cursor``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

from dagnam._core.exceptions import ResponseError
from dagnam._types import JsonObject

_OK = 200
"""The status a malformed page arrived with: the platform answered, with the wrong shape."""


def page_params(limit: int | None, cursor: str | None) -> dict[str, str]:
    """The query of one page request: only what was given."""
    params: dict[str, str] = {}
    if limit is not None:
        params["limit"] = str(limit)
    if cursor is not None:
        params["cursor"] = cursor
    return params


def _read_page(page: JsonObject, seen: set[str]) -> tuple[list[JsonObject], str | None]:
    """The objects of a page and the cursor that follows it, or None for the last page."""
    items = page.get("items")
    if not isinstance(items, list):
        raise ResponseError(_OK, "malformed page: no list of items")
    following = page.get("next_cursor")
    if following is not None and not isinstance(following, str):
        raise ResponseError(_OK, "malformed page: next_cursor is not text")
    if following in seen:
        raise ResponseError(_OK, "malformed page: next_cursor did not advance")
    return [item for item in items if isinstance(item, dict)], following or None


def iter_items(fetch: Callable[[str | None], JsonObject]) -> Iterator[JsonObject]:
    """Every item of every page, in order. ``fetch(cursor)`` returns one page; ``None`` is the first."""
    seen: set[str] = set()
    cursor: str | None = None
    while True:
        items, cursor = _read_page(fetch(cursor), seen)
        yield from items
        if cursor is None:
            return
        seen.add(cursor)


async def aiter_items(
    fetch: Callable[[str | None], Awaitable[JsonObject]],
) -> AsyncIterator[JsonObject]:
    """:func:`iter_items` for an async ``fetch``."""
    seen: set[str] = set()
    cursor: str | None = None
    while True:
        items, cursor = _read_page(await fetch(cursor), seen)
        for item in items:
            yield item
        if cursor is None:
            return
        seen.add(cursor)
