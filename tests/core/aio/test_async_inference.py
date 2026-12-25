"""Async inference client mixin."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import (
    APIError,
    DeploymentNotFoundError,
    DeploymentValidationError,
    StreamError,
)

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

BASE = "/v2/inference/dep1"
SSE = {"Content-Type": "text/event-stream"}


async def test_async_predict_batch_health_schema_and_rate(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    predict = mock.post(f"{BASE}/predict").mock(
        return_value=httpx.Response(200, json={"prediction": {}, "latency_ms": 1.0})
    )
    mock.post(f"{BASE}/predict/batch").mock(
        return_value=httpx.Response(200, json={"predictions": []})
    )
    mock.get(f"{BASE}/health").mock(return_value=httpx.Response(200, json={"status": "running"}))
    mock.get(f"{BASE}/schema").mock(return_value=httpx.Response(200, json={}))
    mock.get("/v2/inference/rates/gpu-a").mock(return_value=httpx.Response(200, json={}))

    await client.predict("dep1", {"x": 1})
    await client.predict_batch("dep1", [{"x": 1}])
    await client.deployment_health("dep1")
    await client.schema("dep1")
    await client.inference_rate("gpu-a")

    assert json.loads(predict.calls[0].request.content) == {"input": {"x": 1}}


async def test_async_predict_404(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.post(f"{BASE}/predict").mock(
        return_value=httpx.Response(404, headers={"Content-Type": "application/problem+json"})
    )
    with pytest.raises(DeploymentNotFoundError):
        await client.predict("dep1", {})


async def test_async_predict_is_never_sent_twice(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{BASE}/predict").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(APIError):
        await client.predict("dep1", {})
    assert route.call_count == 1


async def test_async_stream_posts_the_input_with_the_key_and_yields_events(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{BASE}/predict/stream").mock(
        return_value=httpx.Response(
            200,
            headers=SSE,
            text='event: token\ndata: {"token": "a"}\n\nevent: complete\ndata: {}\n\n',
        )
    )
    events = [event.event async for event in client.stream_predict("dep1", {"text": "hi"})]
    assert events == ["token", "complete"]
    sent = route.calls[0].request
    assert json.loads(sent.content) == {"input": {"text": "hi"}}
    assert sent.headers["Authorization"].startswith("Bearer ")
    assert not sent.url.query


async def test_async_stream_without_a_terminal_event_is_an_error(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.post(f"{BASE}/predict/stream").mock(
        return_value=httpx.Response(200, headers=SSE, text="event: token\ndata: {}\n\n")
    )
    with pytest.raises(StreamError):
        async for _ in client.stream_predict("dep1", {}):
            pass


async def test_async_stream_input_over_the_limit_is_refused_locally(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{BASE}/predict/stream")
    with pytest.raises(DeploymentValidationError):
        async for _ in client.stream_predict("dep1", {"text": "x" * 65_536}):
            pass
    assert not route.called


async def test_async_token_rates(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    page = {"items": [], "next_cursor": None}
    mock.get("/v2/inference/token-rates").mock(return_value=httpx.Response(200, json=page))
    assert await client.list_token_rates() == page
