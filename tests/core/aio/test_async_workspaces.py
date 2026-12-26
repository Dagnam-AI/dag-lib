import httpx
import pytest
from tests.typing_helpers import RespxMockRouter

from dagnam._core.aio import AsyncDagnamClient

pytestmark = pytest.mark.anyio


async def test_list_workspaces(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    body = {"items": [], "next_cursor": None}
    mock.get("/v2/workspaces").mock(return_value=httpx.Response(200, json=body))
    assert await client.list_workspaces() == body


async def test_list_plans(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    body = {"items": [], "next_cursor": None}
    route = mock.get("/v2/plans").mock(return_value=httpx.Response(200, json=body))
    assert await client.list_plans() == body
    assert "Authorization" not in route.calls[0].request.headers


async def test_get_credit_history(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    body = {"items": [], "next_cursor": None}
    mock.get("/v2/entitlements/credits/history").mock(return_value=httpx.Response(200, json=body))
    assert await client.get_credit_history() == body


async def test_get_usage(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    body = {"items": [], "next_cursor": None}
    mock.get("/v2/entitlements/usage?from=start&to=end&meter=compute").mock(
        return_value=httpx.Response(200, json=body)
    )
    assert await client.get_usage("start", "end", "compute") == body


async def test_get_me(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    body = {"items": [], "next_cursor": None}
    mock.get("/v2/auth/me").mock(return_value=httpx.Response(200, json=body))
    assert await client.get_me() == body


async def test_get_platform_build(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    body = {"items": [], "next_cursor": None}
    mock.get("/health/build").mock(return_value=httpx.Response(200, json=body))
    assert await client.get_platform_build() == body
