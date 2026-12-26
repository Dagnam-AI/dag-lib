"""Base HTTP client helpers for the Dagnam.AI API."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import logging
from pathlib import PurePosixPath
import random
import re
import time
from typing import Any, override
import uuid

import requests

from dagnam._core import signin, update_notice
from dagnam._core._resume import (
    UNAVAILABLE_WAIT_CAP,
    idempotency_in_progress,
    idempotency_unavailable,
    resume_create,
)
from dagnam._core._retry import RetryBudget, run_with_retry
from dagnam._core.client.base_download import scrub_secret_params
from dagnam._core.client.base_stream import StreamMixin
from dagnam._core.client.common import build_url
from dagnam._core.client.rejections import annotate_api_error, register_api_prefix
from dagnam._core.exceptions import APIError, DagnamError, ResponseError
from dagnam._core.wire import USER_AGENT
from dagnam._types import JsonObject, JsonValue, StatusResponseLike

_HTTP_LOGGER = logging.getLogger("dagnam.http")

DEFAULT_TIMEOUT = 30  # seconds (used for both connect and per-read on non-streaming calls)
# The platform holds a call for up to 750 s of cold start, then allows 180 s for a prediction or 300 s
# for a batch. Giving up sooner loses the answer to a start that is still billed, so predict calls wait
# past the longer of the two.
DEFAULT_PREDICT_TIMEOUT = 1110  # seconds


_WINDOWS_RESERVED_FILENAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def is_success_response(response: StatusResponseLike) -> bool:
    code = getattr(response, "status_code", None)
    if isinstance(code, int):
        return 200 <= code < 300
    return bool(getattr(response, "ok", False))


class BaseDagnamClient(StreamMixin):
    """Shared transport helpers for the synchronous Dagnam client."""

    def __init__(self, api_url: str, api_key: str) -> None:
        self.api_url = api_url.rstrip("/")
        register_api_prefix(self.api_url)
        signin.check_issuer(api_key, self.api_url)
        self.api_key = api_key
        self.resume_creates = False
        """Let a create this caller repeats find what its first ask made, across processes.

        Off, every create sends a random ``Idempotency-Key``: a process that died
        after the platform committed -- Ctrl+C on a slow submit -- asks again
        under a new key and gets a second resource. On, the creates marked
        ``resumable`` derive the key from the request (:mod:`dagnam._core._resume`),
        so the same ask inside the platform's 24-hour replay window returns what
        the first one created. Only for a caller that never means the same
        request as two creates, as ``dagnam audit run`` never does.
        """
        self._session = requests.Session()
        self._retry_budget = RetryBudget()
        self._sleep: Callable[[float], None] = time.sleep
        self._rng: Callable[[], float] = random.random

    @property
    def identity(self) -> str:
        """Who this client asks as: a digest of the host and the key, never either of them.

        Two clients with the same identity see the same account; a local record of what one saw
        proves nothing about what the other will see.
        """
        # The device key stays fixed while its bearer rotates.
        credential = (
            self.api_key.thumbprint
            if isinstance(self.api_key, signin.AccessToken)
            else self.api_key
        )
        return hashlib.sha256(f"{self.api_url}\n{credential}".encode()).hexdigest()[:16]

    @override
    def _headers(self) -> dict[str, str]:
        # Uploads, downloads and streams do not pass through the 401 retry.
        self.api_key = signin.current(self.api_key)
        return {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}

    def _request(
        self,
        method: str,
        path_or_url: str,
        *,
        raise_for: Callable[[requests.Response], None],
        json: Any = None,
        params: Any = None,
        data: Any = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | tuple[float, float] = DEFAULT_TIMEOUT,
        allow_redirects: bool = True,
        idempotent: bool = False,
        idempotency_key: str | None = None,
        resumable: bool = False,
        resume_salt: str | None = None,
        confirm: Callable[[requests.Response], bool] | None = None,
        retry: bool = True,
        authenticated: bool = True,
    ) -> requests.Response:
        """Issue a request with shared transport mapping, status mapping, and retry.

        ``raise_for`` is the per-endpoint status mapper (e.g.
        ``lambda r: raise_for_dataset(r, dataset_id)``); it turns a transient
        429/5xx into ``APIError`` (retried) and a domain 404 into its typed
        exception (surfaced immediately). POSTs retry only when ``idempotent`` (a
        key is minted) or a key is supplied.

        ``resumable`` marks a create whose body names ids minted for this one
        caller, so that on a client with ``resume_creates`` and no key of the
        caller's own the key is derived from the request, not minted. A body that
        could be anyone's (a project is a title) is keyed through ``resume_salt``
        instead: a value only this caller holds, saved before the create, mixed
        into the key. ``confirm`` reads back what a replayed answer names (see
        :func:`dagnam._core._resume.confirmed_by`); ``retry=False`` sends the
        request once, whatever it answers.
        """
        url = (
            path_or_url
            if path_or_url.startswith(("http://", "https://"))
            else build_url(self.api_url, path_or_url)
        )
        req_headers = dict(self._headers()) if authenticated else {"User-Agent": USER_AGENT}
        if headers:
            req_headers.update(headers)
        method_upper = method.upper()
        original = self.api_key
        refreshed = False
        replayed, in_progress = False, False

        def send(key: str | None) -> requests.Response:
            sent = req_headers if key is None else {**req_headers, "Idempotency-Key": key}
            unanswered = False  # an attempt so far may have been carried out

            def _send() -> requests.Response:
                nonlocal replayed, in_progress
                replayed, in_progress = False, False
                try:
                    resp = self._session.request(
                        method_upper,
                        url,
                        json=json,
                        params=params,
                        data=data,
                        headers=sent,
                        timeout=timeout,
                        allow_redirects=allow_redirects,
                    )
                except requests.RequestException as exc:
                    detail = scrub_secret_params(str(exc))
                    if original:
                        detail = detail.replace(original, "***")
                    raise APIError(
                        0,
                        f"Request failed: {detail}",
                    ) from None
                if str(resp.url).startswith(self.api_url + "/"):  # not after a redirect away
                    update_notice.note(resp.headers)
                return resp

            def _once() -> requests.Response:
                nonlocal refreshed, replayed, in_progress
                resp = _send()
                if (
                    resp.status_code == 401
                    and not refreshed
                    and isinstance(original, signin.AccessToken)
                    # A consumed stream cannot be sent a second time.
                    and (data is None or isinstance(data, (bytes, str, dict, list, tuple)))
                    and sent.get("Authorization") == f"Bearer {original}"
                    and url.startswith(self.api_url + "/")
                ):
                    resp.close()
                    self.api_key = signin.AccessToken.of(signin.refresh(original))
                    refreshed = True
                    # Later sends of this call (a replay, a 409 wait) use the new bearer too.
                    req_headers["Authorization"] = sent["Authorization"] = f"Bearer {self.api_key}"
                    resp = _send()
                replayed = resp.headers.get("Idempotency-Replayed") == "true"
                in_progress = idempotency_in_progress(resp)
                try:
                    raise_for(resp)
                except APIError as exc:
                    annotate_api_error(exc, resp)
                    exc.retry_after_header = resp.headers.get("Retry-After")
                    if idempotency_unavailable(resp):
                        exc.retry_after_cap = UNAVAILABLE_WAIT_CAP
                    raise
                return resp

            def _attempt() -> requests.Response:
                nonlocal unanswered
                try:
                    return _once()
                except DagnamError as exc:
                    exc.after_unanswered = unanswered
                    if isinstance(exc, APIError) and not 400 <= exc.status_code < 500:
                        unanswered = True
                    raise

            return run_with_retry(
                _attempt,
                retryable=retry and (method_upper in {"GET", "HEAD", "PUT", "DELETE"} or bool(key)),
                budget=self._retry_budget,
                sleep=self._sleep,
                rng=self._rng,
                logger=_HTTP_LOGGER,
                label=f"{method_upper} {url}",
                idempotency_key=key,
            )

        if (
            (resumable or resume_salt is not None)
            and self.resume_creates
            and idempotency_key is None
        ):
            keyed = json if resume_salt is None else {"salt": resume_salt, "body": json}
            return resume_create(
                send,
                lambda: (replayed, in_progress),
                method_upper,
                url,
                keyed,
                sleep=self._sleep,
                confirm=confirm,
            )
        if idempotent and idempotency_key is None:
            idempotency_key = str(uuid.uuid4())
        return send(idempotency_key)

    @staticmethod
    def _expect_object(value: JsonValue | str | None) -> JsonObject:
        """Narrow a decoded response body to a JSON object or raise ResponseError.

        Shared by the resource mixins so every ``GET``/``POST`` that promises an
        object body fails loudly (rather than mis-typing) when the backend
        returns a list, scalar, or empty body.
        """
        if isinstance(value, dict):
            return value
        raise ResponseError(0, f"Expected JSON object, got {type(value).__name__}")


def _extract_content_disposition_raw(header: str | None) -> str | None:
    """Extract the raw (unsanitized) filename value from a Content-Disposition header.

    Supports both ``filename="name"`` and ``filename=name`` forms. Returns
    ``None`` when the header is absent or carries no filename parameter.
    """
    if not header:
        return None
    # Try quoted form first: filename="..."
    match = re.search(r'filename="([^"]*)"', header)
    if match:
        return match.group(1)
    # Try unquoted form: filename=...
    match = re.search(r"filename=([^\s;]+)", header)
    if match:
        return match.group(1)
    return None


def parse_content_disposition_filename(header: str | None) -> str:
    """Extract filename from a Content-Disposition header value.

    Supports both ``filename="name"`` and ``filename=name`` forms.
    Returns ``"data"`` when the header is absent or contains no filename.
    Rejects (raises ``ValueError``) any separator, drive letter, ``..``, or
    Windows-reserved name via ``_sanitize_filename`` - the right contract for
    a dataset download, where an unsafe name should abort rather than silently
    land somewhere unexpected.
    """
    raw = _extract_content_disposition_raw(header)
    if raw is None:
        return "data"
    return _sanitize_filename(raw)


def content_disposition_safe_name(header: str | None, *, default: str) -> str:
    """Extract a Content-Disposition filename that is always safe to join under a directory.

    Unlike :func:`parse_content_disposition_filename` (which *rejects* any
    separator/``..``/reserved name by raising - the right contract for
    dataset downloads), this reduces a hostile or malformed filename to its
    bare basename instead of aborting. The basename is stripped of every path
    separator, drive letter, and colon prefix, and reserved device stems fall
    back to ``default``, so the returned name provably joins strictly inside
    ``dest_dir`` on both POSIX and Windows - which is why no ``is_relative_to``
    runtime assertion is needed (it would be an unreachable/uncoverable
    branch given these guarantees).
    """
    raw = _extract_content_disposition_raw(header)
    if raw is None:
        return default
    return safe_download_basename(raw, default=default)


def safe_download_basename(raw: str, *, default: str) -> str:
    """Reduce a possibly-hostile filename to a bare basename safe to join under a dir.

    A download filename may be server-controlled (dataset ``metadata["filename"]``,
    a Content-Disposition header). An absolute path or ``..`` traversal in it would
    escape the destination — ``Path(out) / "/home/u/.bashrc"`` is ``/home/u/.bashrc``,
    and ``Path(out) / "../../x"`` climbs out — enabling an arbitrary-file-write / RCE
    from a compromised server. Reducing to the bare basename removes every path
    separator, drive letter, and NTFS ``name:stream`` prefix: ``PurePosixPath(...).name``
    strips forward- and back-slash components, then ``rsplit(":", 1)[-1]`` drops any
    leading ``<drive>:`` / ``name:`` prefix (colon is path-defining on Windows). The
    result contains no separator, colon, or drive prefix and always joins strictly
    inside the destination on POSIX and Windows alike, so no ``is_relative_to`` runtime
    assertion is needed. A Windows reserved device stem (CON, NUL, COM1, …) or an
    empty/``.``/``..`` reduction falls back to ``default`` so the write can never target
    a device or the directory itself.
    """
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
