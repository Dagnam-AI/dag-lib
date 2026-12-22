"""The download half of the synchronous client: streaming GETs, bounded writers, one redirect.

A download never sends the credential to storage: when the API answers with a redirect to a signed
URL, that one redirect is followed without ``Authorization``, and a second redirect is refused.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re
import sys
from urllib.parse import urljoin

import requests
from tqdm import tqdm

from dagnam._core.config import get_config_value
from dagnam._core.exceptions import APIError, DownloadTooLargeError
from dagnam._core.transfer import is_safe_target, no_netrc
from dagnam._types import ResponseLike

_CHUNK_SIZE = 8192  # 8KB
# A hostile or compromised server (or redirect target) can stream an unbounded
# body and exhaust the client's disk. Every on-disk download funnels through the
# two stream writers below, so a single cap here bounds them all. 100 GiB is far
# above any real dataset/checkpoint; override via the ``max_download_bytes``
# config key.
DEFAULT_MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024 * 1024  # 100 GiB

# For streaming downloads, requests' single-int timeout only applies to the
# initial connect + header phase. Once headers arrive, a stalled body will hang
# forever. We pass a (connect, read) tuple so the per-chunk read timeout fires
# on dead sockets mid-download and the loop can fail fast.
STREAM_CONNECT_TIMEOUT = 30  # seconds
STREAM_READ_TIMEOUT = 60  # seconds — per-chunk read timeout
# SSE streams are long-lived and quiet between events; the server sends a
# heartbeat every ~30s. A read timeout comfortably above that (3x) tolerates a
# missed heartbeat / a slow-to-start stream without a spurious ReadTimeout, while
# still failing a genuinely dead socket so the reconnect loop can recover.
SSE_READ_TIMEOUT = 90  # seconds
ALLOW_REDIRECTS = False
REDIRECT_STATUSES = frozenset({302, 303, 307, 308})
REFUSED_REDIRECT = "Refused to follow a download redirect to a URL that is not https."

# Query-parameter names whose VALUES are secrets (SSE stream tokens, presigned
# object-storage signatures). requests/urllib3 embed the full request URL in
# their exception text, so a raw ``{exc}`` in an error message would leak the
# token into logs, tracebacks, and ``--debug`` output. Scrub the values before
# they reach any user-visible message.
_SENSITIVE_QUERY_PARAMS = re.compile(
    r"(?i)([?&]?[\w.-]*(?:token|signature|credential|sig|key)[\w.-]*=)[^&\s'\"]+"
)


def scrub_secret_params(text: str) -> str:
    """Mask sensitive query-parameter values embedded in error/exception text."""
    return _SENSITIVE_QUERY_PARAMS.sub(r"\1***", text)


def resolve_max_download_bytes() -> int:
    """Configured download ceiling in bytes; a non-int/<=0 value uses the default."""
    configured = get_config_value("max_download_bytes", DEFAULT_MAX_DOWNLOAD_BYTES)
    if isinstance(configured, bool) or not isinstance(configured, int) or configured <= 0:
        return DEFAULT_MAX_DOWNLOAD_BYTES
    return configured


def _progress_disabled(total_bytes: int | None, *, show_progress: bool) -> bool:
    r"""Whether the tqdm download bar should be suppressed.

    Disabled without a known total (nothing to measure against), when the caller
    opts out, or in a non-TTY (CI logs, notebooks, a pipe) where a
    carriage-return progress bar is just ``\r`` spam.
    """
    return total_bytes is None or not show_progress or not sys.stderr.isatty()


def is_redirect_response(response: ResponseLike) -> bool:
    """True for a 302, 303, 307 or 308 that carries a ``Location`` to follow."""
    code = response.status_code
    if code not in REDIRECT_STATUSES:
        return False
    return bool(response.headers.get("Location"))


class DownloadMixin:
    """Streaming GETs and the bounded writers that save them; mixed into the sync client."""

    api_url: str

    def _headers(self) -> dict[str, str]:
        """The headers every API request carries (the client supplies them)."""
        raise NotImplementedError

    @staticmethod
    def _stream_response_to_file(
        resp: requests.Response,
        dest: Path,
        *,
        show_progress: bool = True,
    ) -> Path:
        """Write a streaming response body to ``dest`` with a tqdm progress bar.

        Bounded by ``max_download_bytes``: an oversized ``Content-Length`` is
        rejected up-front, and a body that crosses the ceiling mid-stream aborts
        and deletes the partial file so a hostile server cannot fill the disk.
        """
        max_bytes = resolve_max_download_bytes()
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total is not None else None
        if total_bytes is not None and total_bytes > max_bytes:
            resp.close()
            raise DownloadTooLargeError(
                0, f"Download of {total_bytes} bytes exceeds max_download_bytes={max_bytes}"
            )

        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        try:
            with (
                closing(resp),
                open(dest, "wb") as fh,
                tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    disable=_progress_disabled(total_bytes, show_progress=show_progress),
                ) as bar,
            ):
                for chunk in resp.iter_content(chunk_size=_CHUNK_SIZE):
                    written += len(chunk)
                    if written > max_bytes:
                        raise DownloadTooLargeError(
                            0, f"Download exceeded max_download_bytes={max_bytes}"
                        )
                    fh.write(chunk)
                    bar.update(len(chunk))
        except DownloadTooLargeError:
            dest.unlink(missing_ok=True)
            raise
        return dest

    def _get_stream(self, url: str) -> requests.Response:
        """Issue a streaming GET with the standard auth header + timeouts.

        Uses a ``(connect, read)`` timeout tuple so that streaming downloads
        which stall mid-body — e.g. when a proxy silently drops the
        connection — fail fast on the next chunk read instead of hanging
        forever.
        """
        try:
            return requests.get(
                url,
                headers=self._headers(),
                timeout=(STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT),
                stream=True,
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

    @staticmethod
    def _get_stream_no_auth(url: str) -> requests.Response:
        """Stream a URL with NO auth header (e.g. a presigned object-storage URL).

        Presigned S3/GCS URLs carry their own signature in the query string and
        reject (or are confused by) a forwarded ``Authorization`` header, so the
        redirect follow-up must not send the API key.
        """
        try:
            return requests.get(
                url,
                auth=no_netrc,
                timeout=(STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT),
                stream=True,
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

    @staticmethod
    def _append_stream_to_file(
        resp: requests.Response,
        dest: Path,
        *,
        show_progress: bool = True,
    ) -> None:
        """Append streaming response body to an existing file.

        Bounded by ``max_download_bytes`` over the *resumed total* (already-written
        bytes plus the incoming body), so resuming cannot be used to sidestep the
        cap. A breach aborts and deletes the partial file.
        """
        max_bytes = resolve_max_download_bytes()
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total is not None else None
        written = dest.stat().st_size if dest.exists() else 0
        if total_bytes is not None and written + total_bytes > max_bytes:
            resp.close()
            dest.unlink(missing_ok=True)
            raise DownloadTooLargeError(
                0, f"Resumed download exceeds max_download_bytes={max_bytes}"
            )

        try:
            with (
                closing(resp),
                open(dest, "ab") as fh,
                tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    disable=_progress_disabled(total_bytes, show_progress=show_progress),
                ) as bar,
            ):
                for chunk in resp.iter_content(chunk_size=_CHUNK_SIZE):
                    written += len(chunk)
                    if written > max_bytes:
                        raise DownloadTooLargeError(
                            0, f"Download exceeded max_download_bytes={max_bytes}"
                        )
                    fh.write(chunk)
                    bar.update(len(chunk))
        except DownloadTooLargeError:
            dest.unlink(missing_ok=True)
            raise

    def _follow_one_redirect(self, resp: requests.Response) -> requests.Response:
        """``resp``, or, when it redirects, the answer of the one redirect it names.

        The redirect goes without the credential (the signature is in its URL). A second
        redirect is an ``APIError``: storage never sends a download on a chain.
        """
        if not is_redirect_response(resp):
            return resp
        location = urljoin(resp.url, resp.headers["Location"])
        resp.close()
        if not is_safe_target(location, self.api_url):
            raise APIError(0, REFUSED_REDIRECT)  # the URL carries a signature: never name it
        followed = self._get_stream_no_auth(location)
        if is_redirect_response(followed):
            status = followed.status_code
            followed.close()
            raise APIError(status, "The download redirected more than once; refusing to follow it.")
        return followed
