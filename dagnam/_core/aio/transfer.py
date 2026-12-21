"""The async twin of :mod:`dagnam._core.transfer`: send bytes to storage through presigned URLs.

The same rules as the synchronous sender: no credential, no redirect, https or the API's own
origin, a signed URL never in an error. Reading the source is a plain (blocking) iteration: a
chunk is one disk read.
"""

from __future__ import annotations

try:
    import httpx
except ImportError as _exc:
    raise ImportError(
        "dagnam.aio requires httpx. Install with: pip install 'dagnam[aio]'"
    ) from _exc

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable

from dagnam._core.exceptions import ResponseError, UploadError
from dagnam._core.transfer import (
    PARTS_PER_REQUEST,
    PUT_ATTEMPTS,
    PUT_TIMEOUT,
    RETRY_WAIT,
    Counted,
    Presigned,
    Progress,
    Source,
    Ticket,
    check_target,
    lost,
    outcome,
    part_bodies,
    put_headers,
    refusal,
)
from dagnam._types import JsonObject

type RequestParts = Callable[[list[int]], Awaitable[list[tuple[int, Presigned]]]]


async def _chunks(body: Source) -> AsyncIterator[bytes]:
    for chunk in body:
        yield chunk


async def _put(
    client: httpx.AsyncClient,
    signed: Presigned,
    body: Source | bytes,
    length: int,
    sleep: Callable[[float], Awaitable[None]],
) -> httpx.Response:
    """One ``PUT`` with its retries; the response of the one that was accepted."""
    attempt = 0
    while True:
        try:
            resp = await client.request(
                "PUT",
                signed.url,
                content=body if isinstance(body, bytes) else _chunks(body),
                headers=put_headers(signed, length),
                follow_redirects=False,
                timeout=httpx.Timeout(PUT_TIMEOUT[0], read=PUT_TIMEOUT[1]),
            )
        except httpx.TransportError as exc:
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
        await sleep(RETRY_WAIT[attempt - 1])


async def asend(
    ticket: Ticket,
    source: Source,
    *,
    api_url: str,
    request_parts: RequestParts,
    progress: Progress | None = None,
    http: httpx.AsyncClient | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> list[JsonObject]:
    """Send ``source`` as ``ticket`` says; ``[]`` for a single ``PUT``, else the ``{part_number, etag}`` rows."""
    client = http or httpx.AsyncClient()
    try:
        if ticket.put is not None:
            check_target(ticket.put, api_url)
            await _put(client, ticket.put, Counted(source, progress), len(source), sleep)
            return []
        return await _send_parts(client, ticket, source, api_url, request_parts, progress, sleep)
    finally:
        if http is None:
            await client.aclose()


async def _send_parts(
    client: httpx.AsyncClient,
    ticket: Ticket,
    source: Source,
    api_url: str,
    request_parts: RequestParts,
    progress: Progress | None,
    sleep: Callable[[float], Awaitable[None]],
) -> list[JsonObject]:
    bodies = part_bodies(source, ticket.part_size)
    rows: list[JsonObject] = []
    numbers = list(range(1, ticket.part_count + 1))
    for start in range(0, len(numbers), PARTS_PER_REQUEST):
        batch = numbers[start : start + PARTS_PER_REQUEST]
        signed = dict(await request_parts(batch))
        for number in batch:
            if number not in signed:
                raise ResponseError(200, "the platform did not sign every part")
            check_target(signed[number], api_url)
        for number in batch:
            body = next(bodies, None)
            if body is None:
                raise UploadError("the file is smaller than the parts reserved for it")
            sent = await _put(client, signed[number], body, len(body), sleep)
            etag = sent.headers.get("ETag")
            if not etag:
                raise UploadError(f"storage returned no ETag for part {number}")
            rows.append({"part_number": number, "etag": etag})
            if progress is not None:
                progress(len(body))
    if next(bodies, None) is not None:
        raise UploadError("the file is larger than the parts reserved for it")
    return rows
