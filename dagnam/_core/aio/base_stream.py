"""The async twin of the event-stream opener: the credential in a header, never in the URL."""

from __future__ import annotations

try:
    import httpx
except ImportError as _exc:
    raise ImportError(
        "dagnam.aio requires httpx. Install with: pip install 'dagnam[aio]'"
    ) from _exc

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
import logging
from typing import Any

from dagnam._core._retry import RetryBudget, run_with_retry_async
from dagnam._core.client.base_download import SSE_READ_TIMEOUT, scrub_secret_params
from dagnam._core.client.common import build_url, safe_response_text
from dagnam._core.client.rejections import annotate_api_error
from dagnam._core.exceptions import APIError

_LOGGER = logging.getLogger("dagnam.http")


class AsyncStreamMixin:
    """``_open_sse`` for the asynchronous client."""

    api_url: str
    api_key: str
    timeout: float
    _client: httpx.AsyncClient
    _retry_budget: RetryBudget
    _async_sleep: Callable[[float], Awaitable[None]]
    _rng: Callable[[], float]

    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    @asynccontextmanager
    async def _open_sse(
        self,
        method: str,
        path: str,
        *,
        raise_for: Callable[[httpx.Response], None],
        json: Any = None,
        last_event_id: str | None = None,
        key: str | None = None,
    ) -> AsyncGenerator[httpx.Response]:
        """Open an event stream and yield its response; the open is retried (a 429 waits).

        Same contract as the synchronous opener: the credential in ``Authorization``, a resume
        in ``Last-Event-ID``, no redirect followed, a refused open raised through ``raise_for``
        and a transport failure an ``APIError`` with no URL secret in it.
        """
        headers = {**self._headers(), "Accept": "text/event-stream"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if last_event_id:
            headers["Last-Event-ID"] = last_event_id
        url = build_url(self.api_url, path)

        async def attempt() -> httpx.Response:
            request = self._client.build_request(
                method.upper(),
                url,
                json=json,
                headers=headers,
                timeout=httpx.Timeout(self.timeout, read=SSE_READ_TIMEOUT),
            )
            try:
                resp = await self._client.send(request, stream=True)
            except httpx.ConnectError as exc:
                raise APIError(0, f"Connection failed: {scrub_secret_params(str(exc))}") from exc
            except httpx.TimeoutException as exc:
                raise APIError(0, f"Request timed out: {scrub_secret_params(str(exc))}") from exc
            if resp.is_success:
                return resp
            try:
                await resp.aread()  # a refusal is small: read it so the mapper sees its markers
                try:
                    raise_for(resp)
                except APIError as exc:
                    annotate_api_error(exc, resp)
                    exc.retry_after_header = resp.headers.get("retry-after")
                    raise
                raise APIError(resp.status_code, safe_response_text(resp))
            finally:
                await resp.aclose()

        resp = await run_with_retry_async(
            attempt,
            retryable=True,
            budget=self._retry_budget,
            sleep=self._async_sleep,
            rng=self._rng,
            logger=_LOGGER,
            label=f"{method.upper()} {path}",
        )
        try:
            yield resp
        finally:
            await resp.aclose()
