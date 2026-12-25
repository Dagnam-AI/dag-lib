"""Async inference client methods (mirror of ``_core/client/inference.py``)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
from httpx_sse import EventSource

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.base import DEFAULT_PREDICT_TIMEOUT, DEFAULT_TIMEOUT
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_deployment,
    raise_for_generic,
    response_json_object,
)
from dagnam._core.client.inference import inference_path, stream_body
from dagnam._core.sse import (
    TERMINAL_INFERENCE_EVENTS,
    SSEEvent,
    aiter_sse_once,
    parse_raw_event,
)
from dagnam._types import JsonArray, JsonObject, JsonValue


def _predict_timeout(read: int) -> httpx.Timeout:
    """A long read wait with the connect phase kept short (a cold start is slow to answer, not to reach)."""
    return httpx.Timeout(read, connect=min(DEFAULT_TIMEOUT, read))


class AsyncInferenceMixin(BaseAsyncDagnamClient):
    """Async Inference resource methods."""

    async def _inference_request(
        self,
        method: str,
        deployment_id: str,
        suffix: str,
        *,
        json_body: JsonValue = None,
        timeout: httpx.Timeout | int | None = None,
    ) -> JsonObject:
        resp = await self._request(
            method,
            inference_path(deployment_id, suffix),
            json=json_body,
            timeout=timeout,
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        )
        return response_json_object(resp)

    async def predict(
        self, deployment_id: str, inputs: JsonObject, timeout: int = DEFAULT_PREDICT_TIMEOUT
    ) -> JsonObject:
        return await self._inference_request(
            "POST",
            deployment_id,
            "/predict",
            json_body={"input": inputs},
            timeout=_predict_timeout(timeout),
        )

    async def predict_batch(
        self, deployment_id: str, inputs: JsonArray, timeout: int = DEFAULT_PREDICT_TIMEOUT
    ) -> JsonObject:
        return await self._inference_request(
            "POST",
            deployment_id,
            "/predict/batch",
            json_body={"inputs": inputs},
            timeout=_predict_timeout(timeout),
        )

    async def _open_inference_stream(
        self, deployment_id: str, inputs: JsonObject
    ) -> AsyncIterator[SSEEvent]:
        """One (and only) connection's worth of streaming-predict events."""
        async with self._open_sse(
            "POST",
            inference_path(deployment_id, "/predict/stream"),
            json=stream_body(inputs),
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        ) as response:
            async for sse in EventSource(response).aiter_sse():
                yield parse_raw_event(sse)

    def stream_predict(self, deployment_id: str, inputs: JsonObject) -> AsyncIterator[SSEEvent]:
        """Yield streaming-predict SSE events (``token`` … ``complete``/``error``).

        Single-shot by design: an inference stream is not resumable, so a
        transport drop raises ``StreamError`` instead of reconnecting (a
        reconnect would replay generation from the start).
        """
        return aiter_sse_once(
            lambda: self._open_inference_stream(deployment_id, inputs),
            terminal_events=TERMINAL_INFERENCE_EVENTS,
            transient_errors=(httpx.TransportError, ConnectionError, OSError),
            resource_label=f"inference stream {deployment_id}",
        )

    async def deployment_health(self, deployment_id: str) -> JsonObject:
        return await self._inference_request("GET", deployment_id, "/health")

    async def schema(self, deployment_id: str, timeout: int | None = None) -> JsonObject:
        return await self._inference_request("GET", deployment_id, "/schema", timeout=timeout)

    async def list_token_rates(self) -> JsonObject:
        resp = await self._request("GET", "/v2/inference/token-rates", raise_for=raise_for_generic)
        return response_json_object(resp)

    async def inference_rate(self, gpu_class: str) -> JsonObject:
        resp = await self._request(
            "GET",
            f"/v2/inference/rates/{quote_path_segment(gpu_class)}",
            raise_for=raise_for_generic,
        )
        return response_json_object(resp)
