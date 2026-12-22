"""Send bytes to object storage through the presigned URLs the platform reserves.

A file never goes through the API. The platform reserves an upload and answers with either one
signed ``PUT`` or a number of equal parts; this module sends them, and the caller completes the
upload. The credential is never sent to storage, a redirect from storage is never followed, and a
signed URL is never put into an error message or a ``repr``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import time
from typing import Literal, Protocol, override
from urllib.parse import urlparse

import requests

from dagnam._core.exceptions import ResponseError, UploadError
from dagnam._types import JsonObject

PARTS_PER_REQUEST = 10
"""How many part URLs are asked for at once."""
PUT_ATTEMPTS = 3
"""Sends of one ``PUT`` or part: the first and two retries."""
RETRY_WAIT = (0.5, 1.5)
"""Seconds to wait before the second and the third attempt."""
MAX_PART_BYTES = 1024 * 1024 * 1024
"""The largest part a ticket may ask for: a part is held in memory while it is sent."""
PUT_TIMEOUT = (30, 600)
"""``(connect, read)`` seconds for one ``PUT``."""

type Progress = Callable[[int], None]
type Outcome = Literal["sent", "retry", "refused"]


@dataclass(frozen=True)
class Presigned:
    """A request the client performs itself, signed by the platform."""

    method: str
    url: str
    headers: Mapping[str, str]

    @override
    def __repr__(self) -> str:
        return (
            f"Presigned(method={self.method!r}, url='<redacted>', headers={sorted(self.headers)})"
        )


@dataclass(frozen=True)
class Ticket:
    """Where an upload's bytes go: one signed ``PUT``, or ``part_count`` parts of ``part_size``."""

    upload_id: str
    put: Presigned | None
    part_size: int
    part_count: int


def no_netrc(request: requests.PreparedRequest) -> requests.PreparedRequest:
    """An ``auth`` that adds nothing: it stops ``.netrc`` credentials reaching storage.

    Proxy and CA settings from the environment still apply.
    """
    return request


class Source(Protocol):
    """The bytes to send: a length, and the chunks, which may be iterated again to retry."""

    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[bytes]: ...


def _presigned(found: object) -> Presigned:
    if not isinstance(found, dict):
        raise ResponseError(200, "malformed upload ticket: no signed request")
    method, url, headers = found.get("method"), found.get("url"), found.get("headers")
    if not (isinstance(method, str) and method.upper() == "PUT" and isinstance(url, str) and url):
        raise ResponseError(200, "malformed upload ticket: the signed request is not a PUT")
    if not isinstance(headers, dict) or not all(isinstance(v, str) for v in headers.values()):
        raise ResponseError(200, "malformed upload ticket: the signed headers are not text")
    return Presigned("PUT", url, {str(k): str(v) for k, v in headers.items()})


def _count(found: object) -> int:
    if not isinstance(found, int) or isinstance(found, bool) or found <= 0:
        raise ResponseError(200, "malformed upload ticket: a part size or count is not positive")
    return found


def parse_ticket(body: JsonObject) -> Ticket:
    """Read a reservation answer (``{upload, put?, multipart?}``); exactly one plan is expected."""
    upload = body.get("upload")
    upload_id = upload.get("id") if isinstance(upload, dict) else None
    if not isinstance(upload_id, str) or not upload_id:
        raise ResponseError(200, "malformed upload ticket: no upload id")
    put, multipart = body.get("put"), body.get("multipart")
    if (put is None) == (multipart is None):
        raise ResponseError(200, "malformed upload ticket: need exactly one of a PUT or parts")
    if put is not None:
        return Ticket(upload_id, _presigned(put), 0, 0)
    if not isinstance(multipart, dict):
        raise ResponseError(200, "malformed upload ticket: the parts are not an object")
    size = _count(multipart.get("part_bytes"))
    if size > MAX_PART_BYTES:
        raise ResponseError(200, "malformed upload ticket: a part is too large")
    return Ticket(upload_id, None, size, _count(multipart.get("part_count")))


def is_safe_target(url: str, api_url: str) -> bool:
    """Whether storage may be reached at ``url``: ``https``, or the API's own origin (local development)."""
    target, home = urlparse(url), urlparse(api_url)
    same = (target.scheme.lower(), target.netloc.lower()) == (
        home.scheme.lower(),
        home.netloc.lower(),
    )
    return target.scheme.lower() == "https" or same


def check_target(signed: Presigned, api_url: str) -> None:
    """Refuse a URL that is neither ``https`` nor on the API's own origin, before any byte."""
    if not is_safe_target(signed.url, api_url):
        raise UploadError("refused upload URL: storage must be reached over https")


def put_headers(signed: Presigned, length: int) -> dict[str, str]:
    """The signed headers exactly, plus a ``Content-Length`` when they carry none."""
    headers = dict(signed.headers)
    if not any(name.lower() == "content-length" for name in headers):
        headers["Content-Length"] = str(length)
    return headers


def outcome(status: int) -> Outcome:
    """What a storage answer means: sent (2xx), worth another try (5xx), or refused (the rest)."""
    if 200 <= status < 300:
        return "sent"
    return "retry" if status >= 500 else "refused"


def refusal(status: int) -> UploadError:
    """The error for a refused or exhausted ``PUT``: the status, never the URL."""
    return UploadError(f"storage did not accept the upload (HTTP {status})")


def lost(name: str) -> UploadError:
    """The error for a transport failure: the kind of failure, never its text (it holds the URL)."""
    return UploadError(f"the upload could not reach storage ({name})")


def part_bodies(source: Source, part_size: int) -> Iterator[bytes]:
    """The source cut into parts of ``part_size`` bytes, the last one shorter, one in memory at a time."""
    held = bytearray()
    for chunk in source:
        held += chunk
        while len(held) >= part_size:
            yield bytes(held[:part_size])
            del held[:part_size]
    if held:
        yield bytes(held)


class Counted:
    """A body that reports how many bytes it handed over, and keeps its length for the header."""

    def __init__(self, source: Source, progress: Progress | None) -> None:
        self._source = source
        self._progress = progress
        self._reported = 0

    def __len__(self) -> int:
        return len(self._source)

    def __iter__(self) -> Iterator[bytes]:
        seen = 0
        for chunk in self._source:
            seen += len(chunk)
            # A retried PUT reads the source again: report each byte once.
            if self._progress is not None and seen > self._reported:
                self._progress(seen - self._reported)
                self._reported = seen
            yield chunk


def _put(
    session: requests.Session,
    signed: Presigned,
    body: Source | bytes,
    length: int,
    sleep: Callable[[float], None],
) -> requests.Response:
    """One ``PUT`` with its retries; the response of the one that was accepted."""
    attempt = 0
    while True:
        try:
            resp = session.request(
                "PUT",
                signed.url,
                data=body,
                headers=put_headers(signed, length),
                allow_redirects=False,
                timeout=PUT_TIMEOUT,
            )
        except requests.RequestException as exc:
            failure = lost(type(exc).__name__)
        else:
            verdict = outcome(resp.status_code)
            if verdict == "sent":
                return resp
            failure = refusal(resp.status_code)
            if verdict == "refused":
                raise failure
        attempt += 1
        if attempt == PUT_ATTEMPTS:
            raise failure
        sleep(RETRY_WAIT[attempt - 1])


def send(
    ticket: Ticket,
    source: Source,
    *,
    api_url: str,
    request_parts: Callable[[list[int]], list[tuple[int, Presigned]]],
    progress: Progress | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[JsonObject]:
    """Send ``source`` as ``ticket`` says; ``[]`` for a single ``PUT``, else the ``{part_number, etag}`` rows.

    ``request_parts`` asks the platform to sign the given part numbers (ten at a time).
    """
    with requests.Session() as session:
        session.auth = no_netrc
        if ticket.put is not None:
            check_target(ticket.put, api_url)
            _put(session, ticket.put, Counted(source, progress), len(source), sleep)
            return []
        return _send_parts(session, ticket, source, api_url, request_parts, progress, sleep)


def _send_parts(
    session: requests.Session,
    ticket: Ticket,
    source: Source,
    api_url: str,
    request_parts: Callable[[list[int]], list[tuple[int, Presigned]]],
    progress: Progress | None,
    sleep: Callable[[float], None],
) -> list[JsonObject]:
    bodies = part_bodies(source, ticket.part_size)
    rows: list[JsonObject] = []
    numbers = list(range(1, ticket.part_count + 1))
    for start in range(0, len(numbers), PARTS_PER_REQUEST):
        batch = numbers[start : start + PARTS_PER_REQUEST]
        signed = dict(request_parts(batch))
        for number in batch:
            if number not in signed:
                raise ResponseError(200, "the platform did not sign every part")
            check_target(signed[number], api_url)
        for number in batch:
            body = next(bodies, None)
            if body is None:
                raise UploadError("the file is smaller than the parts reserved for it")
            etag = _put(session, signed[number], body, len(body), sleep).headers.get("ETag")
            if not etag:
                raise UploadError(f"storage returned no ETag for part {number}")
            rows.append({"part_number": number, "etag": etag})
            if progress is not None:
                progress(len(body))
    if next(bodies, None) is not None:
        raise UploadError("the file is larger than the parts reserved for it")
    return rows
