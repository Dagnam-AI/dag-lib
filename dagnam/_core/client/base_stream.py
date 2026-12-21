"""Open a server-sent-event stream with the credential in a header, never in the URL."""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any

import requests

from dagnam._core._retry import RetryBudget, run_with_retry
from dagnam._core.client.base_download import (
    ALLOW_REDIRECTS,
    SSE_READ_TIMEOUT,
    STREAM_CONNECT_TIMEOUT,
    DownloadMixin,
    scrub_secret_params,
)
from dagnam._core.client.common import build_url, read_error_prefix, safe_response_text
from dagnam._core.client.rejections import annotate_api_error
from dagnam._core.exceptions import APIError

_LOGGER = logging.getLogger("dagnam.http")
NOTHING_STARTED = frozenset({429, 503})
"""Answers that prove a refused open started nothing, so even a POST may be sent again."""


class StartedError(Exception):
    """An open that may have started work: it must not be sent again."""

    def __init__(self, error: APIError) -> None:
        self.error = error
        super().__init__(str(error))


def guard_retry(method: str, error: APIError) -> None:
    """Stop the retry loop for a non-GET open unless the platform's answer proves nothing began.

    A transport error or a timeout may have happened after the platform accepted the request
    (a cold predict stream waits minutes): sending it again would start the work twice.
    """
    if method.upper() != "GET" and error.status_code not in NOTHING_STARTED:
        raise StartedError(error) from error


class StreamMixin(DownloadMixin):
    """``_open_sse`` for the synchronous client."""

    api_url: str
    api_key: str
    _session: requests.Session
    _retry_budget: RetryBudget
    _sleep: Callable[[float], None]
    _rng: Callable[[], float]

    def _open_sse(
        self,
        method: str,
        path: str,
        *,
        raise_for: Callable[[requests.Response], None],
        json: Any = None,
        last_event_id: str | None = None,
        key: str | None = None,
    ) -> requests.Response:
        """Open an event stream; the open itself is retried like any request (a 429 waits).

        The credential is ``Authorization: Bearer <key or the client's key>``; ``Last-Event-ID``
        resumes after the last event seen. A redirect is never followed. A refused open raises
        what ``raise_for`` maps it to (an ``APIError`` when it maps nothing); a transport
        failure is an ``APIError`` whose text carries no URL secret.
        """
        headers = {**self._headers(), "Accept": "text/event-stream"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if last_event_id:
            headers["Last-Event-ID"] = last_event_id
        url = build_url(self.api_url, path)

        def attempt() -> requests.Response:
            try:
                resp = self._session.request(
                    method.upper(),
                    url,
                    json=json,
                    headers=headers,
                    stream=True,
                    timeout=(STREAM_CONNECT_TIMEOUT, SSE_READ_TIMEOUT),
                    allow_redirects=ALLOW_REDIRECTS,
                )
            except requests.ConnectionError as exc:
                raise APIError(0, f"Connection failed: {scrub_secret_params(str(exc))}") from exc
            except requests.Timeout as exc:
                raise APIError(0, f"Request timed out: {scrub_secret_params(str(exc))}") from exc
            except requests.RequestException as exc:
                raise APIError(
                    0, f"Request failed: {type(exc).__name__}"
                ) from exc  # its text holds the URL
            if 200 <= resp.status_code < 300:
                return resp
            refusal = read_error_prefix(resp)  # a refusal is small, and a hostile body is not
            try:
                raise_for(refusal)
            except APIError as exc:
                annotate_api_error(exc, refusal)
                exc.retry_after_header = refusal.headers.get("Retry-After")
                raise
            raise APIError(refusal.status_code, safe_response_text(refusal))

        def guarded() -> requests.Response:
            try:
                return attempt()
            except APIError as exc:
                guard_retry(method, exc)
                raise

        try:
            return run_with_retry(
                guarded,
                retryable=True,
                budget=self._retry_budget,
                sleep=self._sleep,
                rng=self._rng,
                logger=_LOGGER,
                label=f"{method.upper()} {path}",
            )
        except StartedError as started:
            raise started.error from None
