"""Async playground client mixin."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import APIError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

BASE = "/v2/playground"


async def test_async_playground_surface(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    ok = httpx.Response(200, json={"id": "s1"})
    listed = mock.get(f"{BASE}/sessions").mock(return_value=ok)
    contract = mock.get(f"{BASE}/deployments/d1/contract").mock(return_value=ok)
    got = mock.get(f"{BASE}/sessions/s1").mock(return_value=ok)
    made = mock.post(f"{BASE}/sessions").mock(return_value=ok)
    changed = mock.patch(f"{BASE}/sessions/s1").mock(return_value=ok)
    deleted = mock.delete(f"{BASE}/sessions/s1").mock(return_value=httpx.Response(204))

    await client.list_playground_sessions(mine=False)
    assert dict(listed.calls[0].request.url.params) == {"mine": "false"}
    await client.get_playground_contract("d1")
    await client.get_playground_session("s1")
    await client.create_playground_session({"title": "t"})
    assert json.loads(made.calls[0].request.content) == {"title": "t"}
    await client.update_playground_session("s1", {"title": "new"})
    await client.delete_playground_session("s1")
    assert all(route.called for route in (contract, got, changed, deleted))

    mock.delete(f"{BASE}/sessions/s2").mock(return_value=httpx.Response(404))
    with pytest.raises(APIError):
        await client.delete_playground_session("s2")
