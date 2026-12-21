"""Cursor pages: walking a list the platform serves a page at a time."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import cast

import pytest

from dagnam._core.exceptions import ResponseError
from dagnam._core.pagination import aiter_items, iter_items, page_params
from dagnam._types import JsonObject


def _fetcher(
    pages: Mapping[str | None, Mapping[str, object]],
) -> tuple[Callable[[str | None], JsonObject], list[str | None]]:
    asked: list[str | None] = []

    def fetch(cursor: str | None) -> JsonObject:
        asked.append(cursor)
        return cast("JsonObject", pages[cursor])

    return fetch, asked


def _afetcher(
    pages: Mapping[str | None, Mapping[str, object]],
) -> tuple[Callable[[str | None], Awaitable[JsonObject]], list[str | None]]:
    fetch, asked = _fetcher(pages)

    async def afetch(cursor: str | None) -> JsonObject:
        return fetch(cursor)

    return afetch, asked


THREE = {
    None: {"items": [{"n": 1}, {"n": 2}], "next_cursor": "c1"},
    "c1": {"items": [{"n": 3}], "next_cursor": "c2"},
    "c2": {"items": [{"n": 4}], "next_cursor": None},
}


def test_every_item_of_every_page_is_yielded_in_order() -> None:
    fetch, asked = _fetcher(THREE)
    assert [item["n"] for item in iter_items(fetch)] == [1, 2, 3, 4]
    assert asked == [None, "c1", "c2"]


def test_the_walk_is_lazy() -> None:
    fetch, asked = _fetcher(THREE)
    walk = iter_items(fetch)
    assert next(walk) == {"n": 1}
    assert asked == [None]


@pytest.mark.parametrize("ending", [{}, {"next_cursor": None}, {"next_cursor": ""}])
def test_an_absent_or_empty_cursor_ends_the_walk(ending: JsonObject) -> None:
    fetch, asked = _fetcher({None: {"items": [{"n": 1}], **ending}})
    assert list(iter_items(fetch)) == [{"n": 1}]
    assert asked == [None]


def test_a_cursor_that_does_not_advance_is_an_error_not_a_loop() -> None:
    fetch, _ = _fetcher(
        {None: {"items": [], "next_cursor": "a"}, "a": {"items": [], "next_cursor": "a"}}
    )
    with pytest.raises(ResponseError, match="next_cursor did not advance"):
        list(iter_items(fetch))


def test_a_cursor_that_comes_back_is_an_error_too() -> None:
    pages: Mapping[str | None, Mapping[str, object]] = {
        None: {"items": [], "next_cursor": "a"},
        "a": {"items": [], "next_cursor": "b"},
        "b": {"items": [], "next_cursor": "a"},
    }
    fetch, asked = _fetcher(pages)
    with pytest.raises(ResponseError, match="did not advance"):
        list(iter_items(fetch))
    assert asked == [None, "a", "b"]


def test_an_entry_that_is_not_an_object_is_skipped_and_a_missing_list_is_an_error() -> None:
    fetch, _ = _fetcher({None: {"items": [{"n": 1}, 7, "x", None, [1]], "next_cursor": None}})
    assert list(iter_items(fetch)) == [{"n": 1}]
    for bad in ({}, {"items": None}, {"items": {"n": 1}}, {"items": "x"}):
        fetch, _ = _fetcher({None: bad})
        with pytest.raises(ResponseError, match="malformed page"):
            list(iter_items(fetch))


def test_a_cursor_that_is_not_text_is_an_error() -> None:
    fetch, _ = _fetcher({None: {"items": [], "next_cursor": 5}})
    with pytest.raises(ResponseError, match="malformed page: next_cursor"):
        list(iter_items(fetch))


def test_page_params_omit_what_was_not_given() -> None:
    assert page_params(None, None) == {}
    assert page_params(10, None) == {"limit": "10"}
    assert page_params(None, "abc") == {"cursor": "abc"}
    assert page_params(0, "") == {"limit": "0", "cursor": ""}


# the async twins ---------------------------------------------------------------


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_async_every_item_of_every_page_is_yielded_in_order() -> None:
    fetch, asked = _afetcher(THREE)
    assert [item["n"] async for item in aiter_items(fetch)] == [1, 2, 3, 4]
    assert asked == [None, "c1", "c2"]


@pytest.mark.anyio
@pytest.mark.parametrize("ending", [{}, {"next_cursor": None}, {"next_cursor": ""}])
async def test_async_an_absent_or_empty_cursor_ends_the_walk(ending: JsonObject) -> None:
    fetch, asked = _afetcher({None: {"items": [{"n": 1}], **ending}})
    assert [item async for item in aiter_items(fetch)] == [{"n": 1}]
    assert asked == [None]


@pytest.mark.anyio
async def test_async_a_cursor_that_does_not_advance_is_an_error_not_a_loop() -> None:
    fetch, _ = _afetcher(
        {None: {"items": [], "next_cursor": "a"}, "a": {"items": [], "next_cursor": "a"}}
    )
    with pytest.raises(ResponseError, match="did not advance"):
        [item async for item in aiter_items(fetch)]


@pytest.mark.anyio
async def test_async_an_entry_that_is_not_an_object_is_skipped_and_a_missing_list_is_an_error() -> (
    None
):
    fetch, _ = _afetcher({None: {"items": [{"n": 1}, 7], "next_cursor": None}})
    assert [item async for item in aiter_items(fetch)] == [{"n": 1}]
    fetch, _ = _afetcher({None: {}})
    with pytest.raises(ResponseError, match="malformed page"):
        [item async for item in aiter_items(fetch)]


@pytest.mark.anyio
async def test_async_a_cursor_that_is_not_text_is_an_error() -> None:
    fetch, _ = _afetcher({None: {"items": [], "next_cursor": 5}})
    with pytest.raises(ResponseError, match="malformed page: next_cursor"):
        [item async for item in aiter_items(fetch)]
