"""Base async client transport for Dagnam.AI."""

from __future__ import annotations

try:
    import httpx
except ImportError as _exc:
    raise ImportError(
        "dagnam.aio requires httpx. Install with: pip install 'dagnam[aio]'"
    ) from _exc

import asyncio
import logging
from pathlib import Path, PurePosixPath
import random
import re
from typing import Awaitable, Callable, override
import uuid

from dagnam._core import signin, update_notice
from dagnam._core._resume import UNAVAILABLE_WAIT_CAP, idempotency_unavailable
from dagnam._core._retry import RetryBudget, run_with_retry_async
from dagnam._core.aio.base_stream import AsyncStreamMixin
from dagnam._core.client.base_download import (
    REDIRECT_STATUSES,
    REFUSED_REDIRECT,
    resolve_max_download_bytes,
    scrub_secret_params,
)
from dagnam._core.client.common import bearer_headers
from dagnam._core.client.rejections import annotate_api_error, register_api_prefix
from dagnam._core.exceptions import APIError, DagnamError, DownloadTooLargeError
from dagnam._core.files import replacing
from dagnam._core.transfer import is_safe_target
from dagnam._core.wire import USER_AGENT
from dagnam._types import FormData, JsonValue, QueryParams, UploadFiles

DEFAULT_TIMEOUT = 30
_WINDOWS_RESERVED_FILENAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


class BaseAsyncDagnamClient(AsyncStreamMixin):
    """Shared httpx transport helpers for the async Dagnam client."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        register_api_prefix(self.api_url)
        signin.check_issuer(api_key, self.api_url)
        self.api_key = api_key
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=timeout, follow_redirects=False, headers={"User-Agent": USER_AGENT}
        )
        self._retry_budget = RetryBudget()
        self._async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
        self._rng: Callable[[], float] = random.random

    async def __aenter__(self) -> BaseAsyncDagnamClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    @override
    def _headers(self) -> dict[str, str]:
        return bearer_headers(self.api_key)

    @override
    async def _auth_headers(self) -> dict[str, str]:
        """:meth:`_headers`, rotating a session that is about to expire off the event loop."""
        if signin.expiring(self.api_key):
            self.api_key = await asyncio.to_thread(signin.current, self.api_key)
        return self._headers()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        json: JsonValue = None,
        data: FormData | None = None,
        files: UploadFiles | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        raise_for: Callable[[httpx.Response], None] | None = None,
        idempotent: bool = False,
        idempotency_key: str | None = None,
        retry: bool = True,
    ) -> httpx.Response:
        """Issue an async request, retrying transient failures when ``raise_for`` is set.

        With ``raise_for=None`` (default) behavior is unchanged: no status raise
        and no retry — existing async call sites stay byte-compatible until each
        mixin opts in. When ``raise_for`` is supplied, transient 429/5xx (and
        status-0 transport failures) retry per the shared policy; the mapper
        still runs on the final response so domain 404s keep their exact types.
        ``retry=False`` sends the request once, whatever it answers.
        """
        url = f"{self.api_url}{path}"
        req_headers = dict(headers or await self._auth_headers())
        if idempotent and idempotency_key is None:
            idempotency_key = str(uuid.uuid4())
        if idempotency_key is not None:
            req_headers["Idempotency-Key"] = idempotency_key
        method_upper = method.upper()
        original = self.api_key
        refreshed = False
        retryable = (
            retry
            and raise_for is not None
            and (method_upper in {"GET", "HEAD", "PUT", "DELETE"} or bool(idempotency_key))
        )

        async def _send() -> httpx.Response:
            try:
                resp = await self._client.request(
                    method_upper,
                    url,
                    headers=req_headers,
                    params=params,
                    json=json,
                    data=data,
                    files=files,
                    timeout=timeout or self.timeout,
                )
            except httpx.TransportError as exc:
                detail = scrub_secret_params(str(exc))
                if original:
                    detail = detail.replace(original, "***")
                # httpx.TransportError is the umbrella base covering
                # ConnectError/TimeoutException *and* ReadError, WriteError,
                # CloseError, ProtocolError, ProxyError — the sync client's
                # blanket requests.RequestException catch has no narrower
                # equivalent, so match that breadth here. Preserve the existing
                # timeout-specific message where it applies.
                if isinstance(exc, httpx.TimeoutException):
                    raise APIError(
                        0,
                        f"Request timed out: {detail}",
                    ) from None
                raise APIError(
                    0,
                    f"Connection failed: {detail}",
                ) from None
            if url.startswith(self.api_url + "/"):  # redirects are never followed here
                update_notice.note(resp.headers)
            return resp

        unanswered = False  # an attempt so far may have been carried out

        async def _once() -> httpx.Response:
            nonlocal refreshed
            resp = await _send()
            if (
                resp.status_code == 401
                and not refreshed
                and isinstance(original, signin.AccessToken)
                and req_headers.get("Authorization") == f"Bearer {original}"
                and url.startswith(self.api_url + "/")
            ):
                await resp.aclose()
                self.api_key = signin.AccessToken.of(
                    await asyncio.to_thread(signin.refresh, original)
                )
                refreshed = True
                req_headers["Authorization"] = f"Bearer {self.api_key}"
                resp = await _send()
            if raise_for is not None:
                try:
                    raise_for(resp)
                except APIError as exc:
                    annotate_api_error(exc, resp)
                    exc.retry_after_header = resp.headers.get("Retry-After")
                    if idempotency_unavailable(resp):
                        exc.retry_after_cap = UNAVAILABLE_WAIT_CAP
                    raise
            return resp

        async def _attempt() -> httpx.Response:
            nonlocal unanswered
            try:
                return await _once()
            except DagnamError as exc:
                exc.after_unanswered = unanswered
                if isinstance(exc, APIError) and not 400 <= exc.status_code < 500:
                    unanswered = True
                raise

        return await run_with_retry_async(
            _attempt,
            retryable=retryable,
            budget=self._retry_budget,
            sleep=self._async_sleep,
            rng=self._rng,
            logger=logging.getLogger("dagnam.http"),
            label=f"{method_upper} {url}",
            idempotency_key=idempotency_key,
        )

    async def _stream_response_to_file(self, resp: httpx.Response, dest: Path) -> None:
        """Stream an open httpx response body to ``dest``, bounded by the cap.

        ``dest`` changes only once the whole body is on disk; a link there is replaced.

        ``resp`` must come from an open ``self._client.stream(...)`` context so
        the body is never buffered in memory (a large checkpoint would OOM). An
        oversized ``Content-Length`` is rejected up-front and a body that crosses
        ``max_download_bytes`` mid-stream aborts and leaves ``dest`` as it was.
        """
        max_bytes = resolve_max_download_bytes()
        total = resp.headers.get("content-length")
        total_bytes = int(total) if total is not None else None
        if total_bytes is not None and total_bytes > max_bytes:
            raise DownloadTooLargeError(
                0, f"Download of {total_bytes} bytes exceeds max_download_bytes={max_bytes}"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with replacing(dest) as fh:
            async for chunk in resp.aiter_bytes():
                written += len(chunk)
                if written > max_bytes:
                    raise DownloadTooLargeError(
                        0, f"Download exceeded max_download_bytes={max_bytes}"
                    )
                fh.write(chunk)


def _extract_content_disposition_raw(header: str | None) -> str | None:
    """Extract the raw (unsanitized) filename value from a Content-Disposition header.

    Supports both ``filename="name"`` and ``filename=name`` forms. Returns
    ``None`` when the header is absent or carries no filename parameter.
    """
    if not header:
        return None
    m = re.search(r'filename="([^"]*)"', header) or re.search(r"filename=([^\s;]+)", header)
    return m.group(1) if m else None


def redirect_location(resp: httpx.Response, api_url: str) -> str | None:
    """The absolute ``Location`` of a 302, 303, 307 or 308 answer, else ``None``.

    A target that is neither ``https`` nor the API's own origin is an ``APIError`` (its text
    never names the URL: it carries a signature).
    """
    location = resp.headers.get("location")
    if resp.status_code not in REDIRECT_STATUSES or not location:
        return None
    target = str(resp.url.join(location))  # a relative Location is joined
    if not is_safe_target(target, api_url):
        raise APIError(0, REFUSED_REDIRECT)
    return target


def refuse_second_redirect(resp: httpx.Response) -> None:
    """A download follows one redirect; a second is an ``APIError``."""
    if resp.status_code in REDIRECT_STATUSES and resp.headers.get("location"):
        raise APIError(
            resp.status_code, "The download redirected more than once; refusing to follow it."
        )


def parse_content_disposition_filename(header: str | None) -> str:
    """Extract filename from Content-Disposition header.

    Rejects (raises ``ValueError``) any separator, drive letter, ``..``, or
    Windows-reserved name via ``_sanitize_filename`` - see the sync mirror in
    ``dagnam._core.client.base`` for the rationale.
    """
    raw = _extract_content_disposition_raw(header)
    return _sanitize_filename(raw) if raw is not None else "data"


def content_disposition_safe_name(header: str | None, *, default: str) -> str:
    """Extract a Content-Disposition filename that is always safe to join under a directory.

    Mirrors ``dagnam._core.client.base.content_disposition_safe_name``: reduces
    a hostile or malformed filename to its bare basename instead of rejecting
    it. The basename is stripped of every path separator, drive letter, and
    colon prefix, and reserved device stems fall back to ``default``, so the
    returned name provably joins strictly inside ``dest_dir`` on both POSIX
    and Windows - which is why no ``is_relative_to`` runtime assertion is
    needed (it would be an unreachable/uncoverable branch given these
    guarantees).
    """
    raw = _extract_content_disposition_raw(header)
    if raw is None:
        return default
    # Reduce to a bare basename with NO path separator, drive letter, or NTFS
    # alternate-data-stream prefix: PurePosixPath(...).name strips "/" and "\\"
    # components, then rsplit(":", 1)[-1] drops any leading "<drive>:" / "name:stream"
    # prefix (colon is a path-defining char on Windows, a supported platform).
    # The result therefore contains no "/", "\\", or ":" and always joins
    # strictly inside dest_dir on POSIX and Windows alike. A Windows reserved
    # device stem (CON, NUL, COM1, ...) is rejected to "default" so the write
    # can never be redirected to a console/device instead of a file in dest_dir.
    candidate = PurePosixPath(raw.replace("\\", "/")).name.rsplit(":", 1)[-1]
    reserved_stem = candidate.rstrip(" .").split(".", 1)[0].lower()
    if candidate in {"", ".", ".."} or reserved_stem in _WINDOWS_RESERVED_FILENAMES:
        return default
    return candidate


def _sanitize_filename(filename: str) -> str:
    filename = filename.strip()
    normalized = filename.replace("\\", "/")
    windows_stem = normalized.rstrip(" .").split(".", 1)[0].lower()
    if (
        "/" in normalized
        or ":" in normalized
        or normalized in {"", ".", ".."}
        or windows_stem in _WINDOWS_RESERVED_FILENAMES
    ):
        raise ValueError(f"Unsafe filename in Content-Disposition header: {filename!r}")
    return normalized
