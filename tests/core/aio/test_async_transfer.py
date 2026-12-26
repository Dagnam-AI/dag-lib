"""Presigned transfer, async: bytes go to storage, never the credential, never through a redirect."""

from __future__ import annotations

from collections.abc import Iterator
import re

import httpx
import pytest
import respx

from dagnam._core.aio.transfer import asend
from dagnam._core.exceptions import ResponseError, UploadError
from dagnam._core.transfer import Presigned, Ticket

API = "https://api.test"
STORE = "https://store.test/bucket/object?X-Sig=SECRETSIGNATURE"
SECRET_PARTS = ("SECRETSIGNATURE", "store.test")
PART = re.compile(r"https://store\.test/bucket/part\d")

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def store() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        yield router


class _Source:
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


async def _no_parts(_numbers: list[int]) -> list[tuple[int, Presigned]]:
    return []


async def _no_wait(_seconds: float) -> None:
    return None


def _parts_for(requested: list[list[int]], host: str = "https://store.test"):
    async def request_parts(numbers: list[int]) -> list[tuple[int, Presigned]]:
        requested.append(list(numbers))
        return [(n, _signed(f"{host}/bucket/part{n}?X-Sig=SECRETSIGNATURE")) for n in numbers]

    return request_parts


async def test_a_single_put_sends_the_signed_headers_and_no_credential(
    store: respx.MockRouter,
) -> None:
    route = store.put(host="store.test", path="/bucket/object").mock(
        return_value=httpx.Response(200)
    )
    progress: list[int] = []
    rows = await asend(
        Ticket("u1", _signed(x_amz_meta="m"), 0, 0),
        _Source(b"0123456789"),
        api_url=API,
        request_parts=_no_parts,
        progress=progress.append,
    )
    assert rows == []
    sent = route.calls[-1].request
    assert sent.content == b"0123456789"
    assert sent.headers["content-type"] == "application/octet-stream"
    assert sent.headers["x_amz_meta"] == "m"
    assert sent.headers["content-length"] == "10"
    assert "authorization" not in sent.headers
    assert "transfer-encoding" not in sent.headers
    assert sum(progress) == 10


async def test_a_signed_content_length_is_not_added_twice(store: respx.MockRouter) -> None:
    route = store.put(host="store.test").mock(return_value=httpx.Response(200))
    await asend(
        Ticket("u1", _signed(**{"content-length": "4"}), 0, 0),
        _Source(b"abcd"),
        api_url=API,
        request_parts=_no_parts,
    )
    assert route.calls[-1].request.headers.get_list("content-length") == ["4"]


async def test_a_storage_5xx_is_retried_and_a_4xx_is_not(store: respx.MockRouter) -> None:
    waits: list[float] = []

    async def record(seconds: float) -> None:
        waits.append(seconds)

    route = store.put(host="store.test").mock(
        side_effect=[httpx.Response(503), httpx.Response(500), httpx.Response(200)]
    )
    source = _Source(b"abc")
    await asend(
        Ticket("u1", _signed(), 0, 0), source, api_url=API, request_parts=_no_parts, sleep=record
    )
    assert route.call_count == 3
    assert source.passes == 3
    assert waits == [0.5, 1.5]


async def test_a_storage_4xx_is_not_retried(store: respx.MockRouter) -> None:
    async def record(_seconds: float) -> None:
        pytest.fail("a refusal must not wait")

    route = store.put(host="store.test").mock(return_value=httpx.Response(403))
    with pytest.raises(UploadError, match="HTTP 403") as caught:
        await asend(
            Ticket("u1", _signed(), 0, 0),
            _Source(b"abc"),
            api_url=API,
            request_parts=_no_parts,
            sleep=record,
        )
    assert route.call_count == 1
    assert not any(part in str(caught.value) for part in SECRET_PARTS)


async def test_a_storage_5xx_that_keeps_failing_ends_after_the_third_try(
    store: respx.MockRouter,
) -> None:
    route = store.put(host="store.test").mock(return_value=httpx.Response(502))
    with pytest.raises(UploadError, match="HTTP 502"):
        await asend(
            Ticket("u1", _signed(), 0, 0),
            _Source(b"abc"),
            api_url=API,
            request_parts=_no_parts,
            sleep=_no_wait,
        )
    assert route.call_count == 3


async def test_a_transport_error_never_leaks_the_url(store: respx.MockRouter) -> None:
    route = store.put(host="store.test").mock(side_effect=httpx.ConnectError(f"refused {STORE}"))
    with pytest.raises(UploadError) as caught:
        await asend(
            Ticket("u1", _signed(), 0, 0),
            _Source(b"abc"),
            api_url=API,
            request_parts=_no_parts,
            sleep=_no_wait,
        )
    assert route.call_count == 3
    text = f"{caught.value} {caught.value.__cause__!r} {caught.value.__context__!r}"
    assert "ConnectError" in text
    assert not any(part in text for part in SECRET_PARTS)


async def test_a_transport_error_that_clears_is_retried(store: respx.MockRouter) -> None:
    route = store.put(host="store.test").mock(
        side_effect=[httpx.ConnectTimeout("slow"), httpx.Response(200)]
    )
    await asend(
        Ticket("u1", _signed(), 0, 0),
        _Source(b"abc"),
        api_url=API,
        request_parts=_no_parts,
        sleep=_no_wait,
    )
    assert route.call_count == 2


async def test_an_http_url_on_another_host_is_refused_before_any_byte(
    store: respx.MockRouter,
) -> None:
    ticket = Ticket("u1", _signed("http://store.test/bucket/object?X-Sig=SECRETSIGNATURE"), 0, 0)
    source = _Source(b"abc")
    with pytest.raises(UploadError, match="refused upload URL") as caught:
        await asend(ticket, source, api_url=API, request_parts=_no_parts)
    assert store.calls.call_count == 0
    assert source.passes == 0
    assert not any(part in str(caught.value) for part in SECRET_PARTS)


async def test_an_http_url_on_the_api_origin_is_allowed(store: respx.MockRouter) -> None:
    route = store.put("http://localhost:8000/_dev/objects/o1").mock(
        return_value=httpx.Response(200)
    )
    await asend(
        Ticket("u1", _signed("http://localhost:8000/_dev/objects/o1"), 0, 0),
        _Source(b"abc"),
        api_url="http://localhost:8000",
        request_parts=_no_parts,
    )
    assert route.call_count == 1


async def test_a_redirect_from_storage_is_not_followed(store: respx.MockRouter) -> None:
    store.put(host="store.test").mock(
        return_value=httpx.Response(307, headers={"location": "https://elsewhere.test/x"})
    )
    elsewhere = store.put(host="elsewhere.test").mock(return_value=httpx.Response(200))
    with pytest.raises(UploadError, match="HTTP 307"):
        await asend(
            Ticket("u1", _signed(), 0, 0), _Source(b"abc"), api_url=API, request_parts=_no_parts
        )
    assert elsewhere.call_count == 0


async def test_storage_owns_its_client(store: respx.MockRouter) -> None:
    route = store.put(host="store.test").mock(return_value=httpx.Response(200))
    await asend(
        Ticket("u1", _signed(), 0, 0), _Source(b"abc"), api_url=API, request_parts=_no_parts
    )
    assert route.call_count == 1
    assert "Authorization" not in route.calls.last.request.headers


async def test_a_multipart_upload_sends_each_part_and_reports_its_etag(
    store: respx.MockRouter,
) -> None:
    def accept(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"ETag": f'"etag-{request.url.path[-1]}"'})

    route = store.put(PART).mock(side_effect=accept)
    requested: list[list[int]] = []
    progress: list[int] = []
    rows = await asend(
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
    assert [c.request.content for c in route.calls] == [b"aaaa", b"bbbb", b"cc"]
    assert progress == [4, 4, 2]
    assert all("authorization" not in c.request.headers for c in route.calls)


async def test_parts_are_requested_ten_at_a_time(store: respx.MockRouter) -> None:
    store.put(PART).mock(return_value=httpx.Response(200, headers={"ETag": "e"}))
    requested: list[list[int]] = []
    rows = await asend(
        Ticket("u1", None, 1, 25),
        _Source(b"x" * 25),
        api_url=API,
        request_parts=_parts_for(requested),
    )
    assert [len(batch) for batch in requested] == [10, 10, 5]
    assert requested[2] == [21, 22, 23, 24, 25]
    assert [row["part_number"] for row in rows] == list(range(1, 26))


async def test_a_part_without_an_etag_is_an_upload_error(store: respx.MockRouter) -> None:
    store.put(PART).mock(return_value=httpx.Response(200))
    with pytest.raises(UploadError, match="no ETag for part 1"):
        await asend(
            Ticket("u1", None, 4, 1),
            _Source(b"aaaa"),
            api_url=API,
            request_parts=_parts_for([]),
        )


async def test_a_part_the_platform_did_not_sign_is_an_error() -> None:
    async def only_first(numbers: list[int]) -> list[tuple[int, Presigned]]:
        return [(numbers[0], _signed())]

    with pytest.raises(ResponseError, match="did not sign every part"):
        await asend(
            Ticket("u1", None, 4, 2), _Source(b"aaaabbbb"), api_url=API, request_parts=only_first
        )


async def test_a_part_url_on_another_host_is_refused_before_any_part_is_sent(
    store: respx.MockRouter,
) -> None:
    async def request_parts(_numbers: list[int]) -> list[tuple[int, Presigned]]:
        return [(1, _signed()), (2, _signed("http://evil.test/p2"))]

    with pytest.raises(UploadError, match="refused upload URL"):
        await asend(
            Ticket("u1", None, 4, 2),
            _Source(b"aaaabbbb"),
            api_url=API,
            request_parts=request_parts,
        )
    assert store.calls.call_count == 0


async def test_a_file_that_does_not_fit_the_reserved_parts_is_an_error(
    store: respx.MockRouter,
) -> None:
    store.put(PART).mock(return_value=httpx.Response(200, headers={"ETag": "e"}))
    with pytest.raises(UploadError, match="smaller than the parts"):
        await asend(
            Ticket("u1", None, 4, 3),
            _Source(b"aaaabbbb"),
            api_url=API,
            request_parts=_parts_for([]),
        )
    with pytest.raises(UploadError, match="larger than the parts"):
        await asend(
            Ticket("u1", None, 4, 1),
            _Source(b"aaaabbbb"),
            api_url=API,
            request_parts=_parts_for([]),
        )


async def test_a_failing_part_is_retried_on_its_own(store: respx.MockRouter) -> None:
    route = store.put("https://store.test/bucket/part1").mock(
        side_effect=[httpx.Response(500), httpx.Response(200, headers={"ETag": "e1"})]
    )
    rows = await asend(
        Ticket("u1", None, 4, 1),
        _Source(b"aaaa"),
        api_url=API,
        request_parts=_parts_for([]),
        sleep=_no_wait,
    )
    assert rows == [{"part_number": 1, "etag": "e1"}]
    assert route.call_count == 2


async def test_storage_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []

    async def request(self: httpx.AsyncClient, *_args: object, **_kwargs: object) -> httpx.Response:
        seen.append(self.trust_env)
        return httpx.Response(200)

    monkeypatch.setattr(httpx.AsyncClient, "request", request)
    ticket = Ticket("u", Presigned("PUT", "https://store.test/f", {}), 0, 0)
    await asend(ticket, _Source(b"a"), api_url="https://api.test", request_parts=_no_parts)
    assert seen == [True]
