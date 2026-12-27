"""Async mirror of ``tests/core/client/test_sync_rollback_and_pool.py``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.exceptions import APIError, DeploymentStateError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

    from dagnam._core.aio import AsyncDagnamClient

pytestmark = pytest.mark.anyio

BASE = "/v2/deployments"


async def test_rollback_posts_no_body_with_an_idempotency_key(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{BASE}/d1/rollback").mock(
        return_value=httpx.Response(202, json={"id": "rev-2"})
    )
    assert await client.rollback_deployment("d1") == {"id": "rev-2"}
    assert route.calls[-1].request.content == b""
    assert route.calls[-1].request.headers["Idempotency-Key"]
    await client.rollback_deployment("d1", idempotency_key="mine")
    assert route.calls[-1].request.headers["Idempotency-Key"] == "mine"


async def test_a_refused_rollback_is_typed(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.post(f"{BASE}/d1/rollback").mock(
        return_value=httpx.Response(409, json={"detail": "no earlier revision served"})
    )
    with pytest.raises(DeploymentStateError, match="no earlier revision served"):
        await client.rollback_deployment("d1")


async def test_a_rollback_with_no_answer_names_its_key(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr(client, "_async_sleep", no_wait)
    mock.post(f"{BASE}/d1/rollback").mock(side_effect=httpx.ConnectError("gone"))
    with pytest.raises(APIError, match="idempotency key mine"):
        await client.rollback_deployment("d1", idempotency_key="mine")


async def test_a_pool_attach_sends_the_rate_only_when_given(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.put(f"{BASE}/d1/pool").mock(
        return_value=httpx.Response(202, json={"id": "pool-1"})
    )
    await client.attach_deployment_pool("d1")
    assert route.calls[-1].request.content == b""
    await client.attach_deployment_pool("d1", rate_id="r1")
    assert json.loads(route.calls[-1].request.content) == {"rate_id": "r1"}


async def test_a_pool_detach_is_not_retried(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.delete(f"{BASE}/d1/pool").mock(side_effect=httpx.ConnectError("gone"))
    with pytest.raises(APIError) as lost:
        await client.detach_deployment_pool("d1")
    assert route.call_count == 1
    assert any("may have been made" in note for note in lost.value.__notes__)
