"""Async inference client methods."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
from httpx_sse import aconnect_sse

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.base import DEFAULT_PREDICT_TIMEOUT, DEFAULT_TIMEOUT
from dagnam._core.client.base_download import SSE_READ_TIMEOUT, scrub_secret_params
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_deployment,
    stream_query_params,
)
from dagnam._core.exceptions import APIError
from dagnam._core.sse import (
    TERMINAL_INFERENCE_EVENTS,
    SSEEvent,
    aiter_sse_once,
    parse_raw_event,
)
from dagnam._types import JsonArray, JsonObject


def _predict_timeout(read: int) -> httpx.Timeout:
    """A long read wait with the connect phase kept short (a cold start is slow to answer, not to reach)."""
    return httpx.Timeout(read, connect=min(DEFAULT_TIMEOUT, read))


class AsyncInferenceMixin(BaseAsyncDagnamClient):
    """Async Inference resource methods."""

    async def predict(
        self, deployment_id: str, inputs: JsonObject, timeout: int = DEFAULT_PREDICT_TIMEOUT
    ) -> JsonObject:
        """Async mirror of ``InferenceClientMixin.predict``: sends ``{"input": inputs}``."""
        resp = await self._request(
            "POST",
            f"/api/v1/inference/{quote_path_segment(deployment_id)}/predict",
            json={"input": inputs},
            headers=self._headers(),
            timeout=_predict_timeout(timeout),
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        )
        return resp.json()

    async def predict_batch(
        self, deployment_id: str, inputs: JsonArray, timeout: int = DEFAULT_PREDICT_TIMEOUT
    ) -> JsonArray:
        resp = await self._request(
            "POST",
            f"/api/v1/inference/{quote_path_segment(deployment_id)}/predict/batch",
            json={"inputs": inputs},
            headers=self._headers(),
            timeout=_predict_timeout(timeout),
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        )
        return resp.json()

    async def mint_inference_stream_token(self, deployment_id: str) -> str:
        """Mint a short-lived stream-access token for streaming inference."""
        resp = await self._request(
            "POST",
            f"/api/v1/inference/{quote_path_segment(deployment_id)}/stream-access-token",
            headers=self._headers(),
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        )
        return str(resp.json()["token"])

    async def _open_inference_stream(
        self, deployment_id: str, inputs: JsonObject
    ) -> AsyncIterator[SSEEvent]:
        """One (and only) connection's worth of streaming-predict events.

        The input goes in a header-authenticated session POST; the stream URL
        carries only the session id and its short-lived token (see the sync twin).
        """
        stream_path = f"/api/v1/inference/{quote_path_segment(deployment_id)}/predict/stream"
        session = (
            await self._request(
                "POST",
                f"{stream_path}/session",
                json={"input": inputs},
                headers=self._headers(),
                raise_for=lambda r: raise_for_deployment(r, deployment_id),
            )
        ).json()
        url = f"{self.api_url}{stream_path}/{quote_path_segment(str(session['session_id']))}"
        try:
            async with aconnect_sse(
                self._client,
                "GET",
                url,
                params=stream_query_params(str(session["token"])),
                headers={"Accept": "text/event-stream"},
                timeout=httpx.Timeout(self.timeout, read=SSE_READ_TIMEOUT),
            ) as event_source:
                response = event_source.response
                if not 200 <= response.status_code < 300:
                    await response.aread()
                    raise_for_deployment(response, deployment_id)
                async for sse in event_source.aiter_sse():
                    yield parse_raw_event(sse)
        except httpx.ConnectError as exc:
            raise APIError(0, f"Connection failed: {scrub_secret_params(str(exc))}") from exc
        except httpx.ConnectTimeout as exc:
            raise APIError(0, f"Request timed out: {scrub_secret_params(str(exc))}") from exc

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
        resp = await self._request(
            "GET",
            f"/api/v1/inference/{quote_path_segment(deployment_id)}/health",
            headers=self._headers(),
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        )
        return resp.json()

    async def schema(self, deployment_id: str, timeout: int | None = None) -> JsonObject:
        """Return a deployment's inference schema. ``GET /api/v1/inference/{id}/schema``."""
        resp = await self._request(
            "GET",
            f"/api/v1/inference/{quote_path_segment(deployment_id)}/schema",
            headers=self._headers(),
            timeout=timeout,
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        )
        return resp.json()
