"""Presigned transfer: bytes go to storage, never the credential, never through a redirect."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import logging
import re
from typing import Any, cast

import pytest
import requests

from dagnam._core import transfer
from dagnam._core.exceptions import ResponseError, UploadError
from dagnam._core.transfer import Presigned, Ticket, parse_ticket, send
from dagnam._types import JsonObject

API = "https://api.test"
STORE = "https://store.test/bucket/object?X-Sig=SECRETSIGNATURE"
SECRET_PARTS = ("SECRETSIGNATURE", "store.test")


class _Source:
    """A re-iterable body, as a file on disk is."""

    def __init__(self, data: bytes, chunk: int = 4) -> None:
        self.data = data
        self.chunk = chunk
        self.passes = 0

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[bytes]:
        self.passes += 1
        for start in range(0, len(self.data), self.chunk):
            yield self.data[start : start + self.chunk]


def _signed(url: str = STORE, **headers: str) -> Presigned:
    return Presigned("PUT", url, {"Content-Type": "application/octet-stream", **headers})


def _scripted(*answers: int | Exception, etag: str | None = None) -> Callable[[Any, Any], str]:
    """A responder that reads the body, then answers each call from ``answers`` in turn."""
    calls = iter(answers)

    def respond(request: Any, context: Any) -> str:
        _body(request)
        answer = next(calls)
        if isinstance(answer, Exception):
            raise answer
        context.status_code = answer
        if etag is not None:
            context.headers["ETag"] = etag
        return ""

    return respond


def _no_wait(_seconds: float) -> None:
    return None


def _body(request: Any) -> bytes:
    body = request.body
    if body is None:
        return b""
    return body if isinstance(body, bytes) else b"".join(cast("Iterable[bytes]", body))


# a single PUT -------------------------------------------------------------------


def test_a_single_put_sends_the_signed_headers_and_no_credential(requests_mock) -> None:
    seen: list[tuple[bytes, dict[str, str]]] = []

    def accept(request, context):
        seen.append((_body(request), dict(request.headers)))
        return ""

    requests_mock.put("https://store.test/bucket/object", text=accept)
    progress: list[int] = []
    ticket = Ticket("u1", _signed(x_amz_meta="m"), 0, 0)
    source = _Source(b"0123456789")

    rows = send(ticket, source, api_url=API, request_parts=lambda _n: [], progress=progress.append)

    assert rows == []
    assert requests_mock.call_count == 1
    body, headers = seen[0]
    assert body == b"0123456789"
    assert headers["Content-Type"] == "application/octet-stream"
    assert headers["x_amz_meta"] == "m"
    assert headers["Content-Length"] == "10"
    assert "Authorization" not in headers
    assert "Transfer-Encoding" not in headers
    assert sum(progress) == 10
    assert requests_mock.last_request.query == "x-sig=secretsignature"


def test_a_signed_content_length_is_not_added_twice(requests_mock) -> None:
    requests_mock.put("https://store.test/bucket/object", text="")
    ticket = Ticket("u1", _signed(**{"content-length": "4"}), 0, 0)
    send(ticket, _Source(b"abcd"), api_url=API, request_parts=lambda _n: [])
    assert requests_mock.last_request.headers["content-length"] == "4"


def test_a_storage_5xx_is_retried_and_a_4xx_is_not(requests_mock) -> None:
    waits: list[float] = []
    requests_mock.put("https://store.test/bucket/object", text=_scripted(503, 500, 200))
    source = _Source(b"abc")
    send(
        Ticket("u1", _signed(), 0, 0),
        source,
        api_url=API,
        request_parts=lambda _n: [],
        sleep=waits.append,
    )
    assert requests_mock.call_count == 3
    assert source.passes == 3
    assert waits == [0.5, 1.5]

    requests_mock.reset_mock()
    requests_mock.put("https://store.test/bucket/object", text=_scripted(403))
    with pytest.raises(UploadError, match="HTTP 403") as caught:
        send(
            Ticket("u1", _signed(), 0, 0),
            _Source(b"abc"),
            api_url=API,
            request_parts=lambda _n: [],
            sleep=waits.append,
        )
    assert requests_mock.call_count == 1
    assert not any(part in str(caught.value) for part in SECRET_PARTS)


def test_a_storage_5xx_that_keeps_failing_ends_after_the_third_try(requests_mock) -> None:
    requests_mock.put("https://store.test/bucket/object", text=_scripted(502, 502, 502))
    source = _Source(b"abc")
    with pytest.raises(UploadError, match="HTTP 502"):
        send(
            Ticket("u1", _signed(), 0, 0),
            source,
            api_url=API,
            request_parts=lambda _n: [],
            sleep=_no_wait,
        )
    assert requests_mock.call_count == 3
    assert source.passes == 3


def test_a_transport_error_never_leaks_the_url(requests_mock) -> None:
    requests_mock.put(
        "https://store.test/bucket/object",
        exc=requests.ConnectionError(
            f"HTTPSConnectionPool: Max retries exceeded with url: {STORE}"
        ),
    )
    with pytest.raises(UploadError) as caught:
        send(
            Ticket("u1", _signed(), 0, 0),
            _Source(b"abc"),
            api_url=API,
            request_parts=lambda _n: [],
            sleep=_no_wait,
        )
    assert requests_mock.call_count == 3
    text = f"{caught.value} {caught.value.__cause__!r} {caught.value.__context__!r}"
    assert "ConnectionError" in text
    assert not any(part in text for part in SECRET_PARTS)


def test_a_transport_error_that_clears_is_retried(requests_mock) -> None:
    requests_mock.put(
        "https://store.test/bucket/object",
        [{"exc": requests.ConnectTimeout("slow")}, {"status_code": 200}],
    )
    send(
        Ticket("u1", _signed(), 0, 0),
        _Source(b"abc"),
        api_url=API,
        request_parts=lambda _n: [],
        sleep=_no_wait,
    )
    assert requests_mock.call_count == 2


def test_an_http_url_on_another_host_is_refused_before_any_byte(requests_mock) -> None:
    ticket = Ticket("u1", _signed("http://store.test/bucket/object?X-Sig=SECRETSIGNATURE"), 0, 0)
    source = _Source(b"abc")
    with pytest.raises(UploadError, match="refused upload URL") as caught:
        send(ticket, source, api_url=API, request_parts=lambda _n: [])
    assert requests_mock.call_count == 0
    assert source.passes == 0
    assert not any(part in str(caught.value) for part in SECRET_PARTS)


def test_an_http_url_on_the_api_origin_is_allowed(requests_mock) -> None:
    requests_mock.put("http://localhost:8000/_dev/objects/o1", text="")
    ticket = Ticket("u1", _signed("http://localhost:8000/_dev/objects/o1"), 0, 0)
    send(ticket, _Source(b"abc"), api_url="http://LOCALHOST:8000", request_parts=lambda _n: [])
    assert requests_mock.call_count == 1


def test_a_redirect_from_storage_is_not_followed(requests_mock) -> None:
    requests_mock.put(
        "https://store.test/bucket/object",
        status_code=307,
        headers={"Location": "https://elsewhere.test/x"},
    )
    requests_mock.put("https://elsewhere.test/x", text="")
    with pytest.raises(UploadError, match="HTTP 307"):
        send(
            Ticket("u1", _signed(), 0, 0), _Source(b"abc"), api_url=API, request_parts=lambda _n: []
        )
    assert [r.hostname for r in requests_mock.request_history] == ["store.test"]


def test_storage_ignores_ambient_auth(requests_mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(requests.sessions, "get_netrc_auth", lambda url: ("user", "password"))
    requests_mock.put("https://store.test/bucket/object", text="")
    send(Ticket("u1", _signed(), 0, 0), _Source(b"abc"), api_url=API, request_parts=lambda _n: [])
    assert requests_mock.call_count == 1
    assert "Authorization" not in requests_mock.last_request.headers


# parts --------------------------------------------------------------------------


def _parts_for(
    requested: list[list[int]], *, host: str = "https://store.test"
) -> Callable[[list[int]], list[tuple[int, Presigned]]]:
    def request_parts(numbers: list[int]) -> list[tuple[int, Presigned]]:
        requested.append(list(numbers))
        return [(n, _signed(f"{host}/bucket/part{n}?X-Sig=SECRETSIGNATURE")) for n in numbers]

    return request_parts


def test_a_multipart_upload_sends_each_part_and_reports_its_etag(requests_mock) -> None:
    bodies: dict[str, bytes] = {}

    def accept(request, context):
        bodies[request.path] = _body(request)
        context.headers["ETag"] = f'"etag-{request.path[-1]}"'
        return ""

    requests_mock.put(requests_mock_any(), text=accept)
    requested: list[list[int]] = []
    progress: list[int] = []
    rows = send(
        Ticket("u1", None, 4, 3),
        _Source(b"aaaabbbbcc"),
        api_url=API,
        request_parts=_parts_for(requested),
        progress=progress.append,
    )
    assert rows == [
        {"part_number": 1, "etag": '"etag-1"'},
        {"part_number": 2, "etag": '"etag-2"'},
        {"part_number": 3, "etag": '"etag-3"'},
    ]
    assert bodies == {"/bucket/part1": b"aaaa", "/bucket/part2": b"bbbb", "/bucket/part3": b"cc"}
    assert progress == [4, 4, 2]
    assert all(
        "authorization" not in {k.lower() for k in r.headers} for r in requests_mock.request_history
    )


def requests_mock_any() -> re.Pattern[str]:
    return re.compile(r"https://store\.test/bucket/part\d")


def test_parts_are_requested_ten_at_a_time(requests_mock) -> None:
    requests_mock.put(requests_mock_any(), text="", headers={"ETag": "e"})
    requested: list[list[int]] = []
    rows = send(
        Ticket("u1", None, 1, 25),
        _Source(b"x" * 25),
        api_url=API,
        request_parts=_parts_for(requested),
    )
    assert [len(batch) for batch in requested] == [10, 10, 5]
    assert requested[2] == [21, 22, 23, 24, 25]
    assert [row["part_number"] for row in rows] == list(range(1, 26))


def test_a_part_without_an_etag_is_an_upload_error(requests_mock) -> None:
    requests_mock.put(requests_mock_any(), text="")
    with pytest.raises(UploadError, match="no ETag for part 1"):
        send(
            Ticket("u1", None, 4, 1),
            _Source(b"aaaa"),
            api_url=API,
            request_parts=_parts_for([]),
        )


def test_a_part_the_platform_did_not_sign_is_an_error() -> None:
    with pytest.raises(ResponseError, match="did not sign every part"):
        send(
            Ticket("u1", None, 4, 2),
            _Source(b"aaaabbbb"),
            api_url=API,
            request_parts=lambda numbers: [(numbers[0], _signed())],
        )


def test_a_part_url_on_another_host_is_refused_before_any_part_is_sent(requests_mock) -> None:
    def request_parts(numbers: list[int]) -> list[tuple[int, Presigned]]:
        return [(1, _signed()), (2, _signed("http://evil.test/p2"))]

    with pytest.raises(UploadError, match="refused upload URL"):
        send(
            Ticket("u1", None, 4, 2), _Source(b"aaaabbbb"), api_url=API, request_parts=request_parts
        )
    assert requests_mock.call_count == 0


def test_a_file_that_does_not_fit_the_reserved_parts_is_an_error(requests_mock) -> None:
    requests_mock.put(requests_mock_any(), text="", headers={"ETag": "e"})
    with pytest.raises(UploadError, match="smaller than the parts"):
        send(
            Ticket("u1", None, 4, 3),
            _Source(b"aaaabbbb"),
            api_url=API,
            request_parts=_parts_for([]),
        )
    with pytest.raises(UploadError, match="larger than the parts"):
        send(
            Ticket("u1", None, 4, 1),
            _Source(b"aaaabbbb"),
            api_url=API,
            request_parts=_parts_for([]),
        )


def test_a_failing_part_is_retried_on_its_own(requests_mock) -> None:
    requests_mock.put("https://store.test/bucket/part1", text=_scripted(500, 200, etag="e1"))
    rows = send(
        Ticket("u1", None, 4, 1),
        _Source(b"aaaa"),
        api_url=API,
        request_parts=_parts_for([]),
        sleep=_no_wait,
    )
    assert rows == [{"part_number": 1, "etag": "e1"}]
    assert requests_mock.call_count == 2


# the ticket ---------------------------------------------------------------------


def _reserved(**members: object) -> dict[str, object]:
    return {"upload": {"id": "u1", "mode": "single"}, **members}


def _ticket(body: dict[str, object]) -> Ticket:
    return parse_ticket(cast("JsonObject", body))


def test_a_ticket_with_one_put() -> None:
    ticket = _ticket(
        _reserved(put={"method": "put", "url": STORE, "headers": {"Content-Type": "x"}})
    )
    assert ticket.upload_id == "u1"
    assert ticket.put == Presigned("PUT", STORE, {"Content-Type": "x"})
    assert (ticket.part_size, ticket.part_count) == (0, 0)


def test_a_ticket_with_parts() -> None:
    ticket = _ticket(_reserved(multipart={"part_bytes": 16, "part_count": 3}))
    assert (ticket.put, ticket.part_size, ticket.part_count) == (None, 16, 3)


@pytest.mark.parametrize(
    "body",
    [
        {"upload": {"id": "u1"}},
        {"upload": {"id": "u1"}, "put": None, "multipart": None},
        {
            "upload": {"id": "u1"},
            "put": {"method": "PUT", "url": "https://x", "headers": {}},
            "multipart": {"part_bytes": 4, "part_count": 1},
        },
        {"upload": {"id": "u1"}, "multipart": {"part_bytes": 0, "part_count": 1}},
        {"upload": {"id": "u1"}, "multipart": {"part_bytes": -4, "part_count": 1}},
        {"upload": {"id": "u1"}, "multipart": {"part_bytes": 4, "part_count": 0}},
        {"upload": {"id": "u1"}, "multipart": {"part_bytes": True, "part_count": 1}},
        {"upload": {"id": "u1"}, "multipart": {"part_bytes": 2**31, "part_count": 1}},
        {"upload": {"id": "u1"}, "multipart": "parts"},
        {"upload": {"id": "u1"}, "put": "https://x"},
        {"upload": {"id": "u1"}, "put": {"method": "DELETE", "url": "https://x", "headers": {}}},
        {"upload": {"id": "u1"}, "put": {"method": "PUT", "url": "", "headers": {}}},
        {"upload": {"id": "u1"}, "put": {"method": "PUT", "url": "https://x", "headers": []}},
        {"upload": {"id": "u1"}, "put": {"method": "PUT", "url": "https://x", "headers": {"a": 1}}},
        {"upload": {"id": ""}, "put": {"method": "PUT", "url": "https://x", "headers": {}}},
        {"upload": "u1", "put": {"method": "PUT", "url": "https://x", "headers": {}}},
        {"put": {"method": "PUT", "url": "https://x", "headers": {}}},
    ],
    ids=[
        "neither",
        "both-null",
        "both",
        "zero-size",
        "negative-size",
        "zero-count",
        "bool-size",
        "oversized-part",
        "parts-not-an-object",
        "put-not-an-object",
        "put-is-a-delete",
        "put-without-url",
        "headers-not-an-object",
        "header-not-text",
        "empty-id",
        "upload-not-an-object",
        "no-upload",
    ],
)
def test_a_ticket_the_library_cannot_use_is_a_response_error(body: dict[str, object]) -> None:
    with pytest.raises(ResponseError, match="malformed upload ticket"):
        _ticket(body)


def test_presigned_repr_redacts_the_url(caplog: pytest.LogCaptureFixture) -> None:
    signed = _signed(Authorization="Bearer sneaky")
    ticket = Ticket("u1", signed, 0, 0)
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("dagnam").debug("ticket %r %s", ticket, signed)
    for text in (repr(signed), repr(ticket), caplog.text):
        assert "SECRETSIGNATURE" not in text
        assert "store.test" not in text
        assert "sneaky" not in text
    assert "'<redacted>'" in repr(signed)


def test_the_constants_say_what_the_plan_says() -> None:
    assert (transfer.PARTS_PER_REQUEST, transfer.PUT_ATTEMPTS) == (10, 3)


def test_storage_uses_the_environments_proxy(
    requests_mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    requests_mock.put(STORE, status_code=200)
    send(Ticket("u", _signed(), 0, 0), [b"a"], api_url=API, request_parts=lambda _n: [])
    assert requests_mock.last_request.proxies["https"] == "http://proxy.test:3128"


def test_a_retried_put_reports_each_byte_once(requests_mock) -> None:
    def read(request: Any, context: Any) -> str:
        _body(request)
        context.status_code = 503 if requests_mock.call_count == 1 else 200
        return ""

    requests_mock.put(STORE, text=read)
    seen: list[int] = []
    send(
        Ticket("u", _signed(), 0, 0),
        _Source(b"abc", chunk=2),
        api_url=API,
        request_parts=lambda _n: [],
        progress=seen.append,
        sleep=_no_wait,
    )
    assert seen == [2, 1]
