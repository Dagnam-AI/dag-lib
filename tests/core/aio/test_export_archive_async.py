"""Async mirror of ``tests/core/client/test_export_archive.py``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.exceptions import APIError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

    from dagnam._core.aio import AsyncDagnamClient

pytestmark = pytest.mark.anyio

JOB = "/v2/training/jobs/j1"


async def test_export_sends_only_what_was_given(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{JOB}/checkpoints/c1/restore").mock(
        return_value=httpx.Response(201, json={"id": "j2"})
    )
    assert await client.export_checkpoint("j1", "c1") == {"id": "j2"}
    assert json.loads(route.calls[-1].request.content) == {"export_only": True}
    await client.export_checkpoint("j1", "c1", rate_id="r1", max_duration_seconds=60)
    assert json.loads(route.calls[-1].request.content) == {
        "export_only": True,
        "rate_id": "r1",
        "max_duration_seconds": 60,
    }


async def test_the_continue_quote_is_read(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(f"{JOB}/continue-quote").mock(
        return_value=httpx.Response(200, json={"class": "gpu-a"})
    )
    assert await client.get_continue_quote("j1") == {"class": "gpu-a"}


async def test_an_archive_is_asked_for_once(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{JOB}/archive").mock(return_value=httpx.Response(503))
    with pytest.raises(APIError):
        await client.request_run_archive("j1")
    assert route.call_count == 1
    route.mock(return_value=httpx.Response(202, json={"id": "a1"}))
    assert await client.request_run_archive("j1") == {"id": "a1"}
    assert route.calls[-1].request.content == b""
