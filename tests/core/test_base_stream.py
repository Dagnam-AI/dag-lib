"""The event-stream opener: the credential rides in a header, never in the URL."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import requests
import requests_mock as rm_module
import respx

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.client import DagnamClient
from dagnam._core.client.common import raise_for_generic
from dagnam._core.exceptions import APIError, AuthError, TrainingJobNotFoundError
from dagnam._core.sse import iter_with_reconnect

API = "https://api.test"
PATH = "/v2/training/jobs/j1/stream"
URL = f"{API}{PATH}"
EVENTS = "event: job\ndata: {}\n\n"
SECRET = "SECRETKEY"

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def rmock() -> Iterator[rm_module.Mocker]:
    with rm_module.Mocker() as m:
        yield m


@pytest.fixture
def client() -> DagnamClient:
    c = DagnamClient(API, SECRET)
    c._sleep = lambda _s: None
    return c


def _last(rmock: rm_module.Mocker) -> Any:
    last = rmock.last_request
    assert last is not None
    return last


def _raise(resp: Any) -> None:
    raise_for_generic(resp, TrainingJobNotFoundError, "j1")


# sync ------------------------------------------------------------------------------


def test_the_credential_is_in_a_header_and_nothing_is_in_the_query(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    rmock.get(URL, text=EVENTS, headers={"Content-Type": "text/event-stream"})
    resp = client._open_sse("GET", PATH, raise_for=_raise)
    assert resp.text == EVENTS
    sent = _last(rmock)
    assert sent.headers["Authorization"] == f"Bearer {SECRET}"
    assert sent.headers["Accept"] == "text/event-stream"
    assert sent.headers["User-Agent"].startswith("dagnam/")
    assert "Last-Event-ID" not in sent.headers
    assert sent.query == ""


def test_an_explicit_key_replaces_the_clients(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    rmock.get(URL, text=EVENTS)
    client._open_sse("GET", PATH, raise_for=_raise, key="other-key")
    assert _last(rmock).headers["Authorization"] == "Bearer other-key"


def test_the_last_event_id_is_sent_for_a_resume(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    rmock.get(URL, text=EVENTS)
    client._open_sse("GET", PATH, raise_for=_raise, last_event_id="42")
    assert _last(rmock).headers["Last-Event-ID"] == "42"


def test_a_post_carries_its_body(client: DagnamClient, rmock: rm_module.Mocker) -> None:
    rmock.post(f"{API}/v2/chat", text=EVENTS)
    client._open_sse("POST", "/v2/chat", raise_for=_raise, json={"prompt": "hi"})
    assert _last(rmock).json() == {"prompt": "hi"}


def test_a_problem_404_goes_through_the_mapper_and_the_response_is_closed(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    rmock.get(
        URL,
        status_code=404,
        json={"type": "about:blank", "title": "Not Found", "status": 404, "code": "not_found"},
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(TrainingJobNotFoundError):
        client._open_sse("GET", PATH, raise_for=_raise)


def test_a_mapper_that_does_not_raise_still_fails_the_open(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    rmock.get(URL, status_code=418, text="teapot")
    with pytest.raises(APIError) as caught:
        client._open_sse("GET", PATH, raise_for=lambda _r: None)
    assert caught.value.status_code == 418


def test_a_redirect_is_not_followed(client: DagnamClient, rmock: rm_module.Mocker) -> None:
    rmock.get(URL, status_code=302, headers={"Location": "https://elsewhere.test/s"})
    rmock.get("https://elsewhere.test/s", text=EVENTS)
    with pytest.raises(APIError) as caught:
        client._open_sse("GET", PATH, raise_for=lambda _r: None)
    assert caught.value.status_code == 302
    assert [r.hostname for r in rmock.request_history] == ["api.test"]


@pytest.mark.parametrize(
    ("raised", "text"),
    [
        (requests.ConnectionError(f"refused {URL}?token=tok123"), "Connection failed"),
        (requests.Timeout(f"slow {URL}?token=tok123"), "Request timed out"),
    ],
)
def test_a_transport_error_is_an_api_error_without_secrets(
    client: DagnamClient, rmock: rm_module.Mocker, raised: Exception, text: str
) -> None:
    rmock.get(URL, exc=raised)
    with pytest.raises(APIError, match=text) as caught:
        client._open_sse("GET", PATH, raise_for=_raise)
    assert caught.value.status_code == 0
    assert "tok123" not in str(caught.value)


def test_too_many_event_streams_is_retried_after_the_wait(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    waits: list[float] = []
    client._sleep = waits.append
    busy = {
        "type": "about:blank",
        "title": "Too Many Requests",
        "status": 429,
        "code": "too_many_event_streams",
    }
    rmock.get(
        URL,
        [
            {"status_code": 429, "json": busy, "headers": {"Retry-After": "2"}},
            {"status_code": 200, "text": EVENTS},
        ],
    )
    resp = client._open_sse("GET", PATH, raise_for=_raise)
    assert resp.text == EVENTS
    assert waits == [2.0]
    assert rmock.call_count == 2


def test_a_401_is_an_auth_error_and_is_not_retried(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    rmock.get(URL, status_code=401, json={"code": "unauthenticated", "status": 401, "title": "x"})
    with pytest.raises(AuthError):
        client._open_sse("GET", PATH, raise_for=_raise)
    assert rmock.call_count == 1


def test_a_reconnect_resumes_after_the_last_event_it_saw(
    client: DagnamClient, rmock: rm_module.Mocker
) -> None:
    rmock.get(
        URL,
        [
            {"text": "id: 1\nevent: metrics\ndata: {}\n\n"},
            {"text": "id: 2\nevent: end\ndata: {}\n\n"},
        ],
    )
    events = list(
        iter_with_reconnect(
            lambda cursor: client._open_sse("GET", PATH, raise_for=_raise, last_event_id=cursor),
            terminal_events=frozenset({"end"}),
            backoff_base=0,
        )
    )
    assert [e.event for e in events] == ["metrics", "end"]
    first, second = rmock.request_history
    assert "Last-Event-ID" not in first.headers
    assert second.headers["Last-Event-ID"] == "1"


# async -----------------------------------------------------------------------------


@pytest.fixture
async def aclient() -> AsyncIterator[AsyncDagnamClient]:
    c = AsyncDagnamClient(API, SECRET)

    async def no_wait(_s: float) -> None:
        return None

    c._async_sleep = no_wait
    try:
        yield c
    finally:
        await c.__aexit__()


@pytest.fixture
def mock() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=API, assert_all_called=False) as r:
        yield r


async def test_async_the_credential_is_in_a_header_and_nothing_is_in_the_query(
    aclient: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    route = mock.get(PATH).mock(return_value=httpx.Response(200, text=EVENTS))
    async with aclient._open_sse("GET", PATH, raise_for=_raise) as resp:
        assert (await resp.aread()).decode() == EVENTS
    sent = route.calls[-1].request
    assert sent.headers["authorization"] == f"Bearer {SECRET}"
    assert sent.headers["accept"] == "text/event-stream"
    assert sent.headers["user-agent"].startswith("dagnam/")
    assert "last-event-id" not in sent.headers
    assert sent.url.query == b""


async def test_async_key_resume_and_body(
    aclient: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    route = mock.post("/v2/chat").mock(return_value=httpx.Response(200, text=EVENTS))
    async with aclient._open_sse(
        "POST", "/v2/chat", raise_for=_raise, json={"a": 1}, last_event_id="7", key="k2"
    ):
        pass
    sent = route.calls[-1].request
    assert sent.headers["authorization"] == "Bearer k2"
    assert sent.headers["last-event-id"] == "7"
    assert sent.content == b'{"a":1}'


async def test_async_a_problem_404_goes_through_the_mapper(
    aclient: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    mock.get(PATH).mock(
        return_value=httpx.Response(
            404,
            json={"type": "about:blank", "title": "Not Found", "status": 404, "code": "not_found"},
            headers={"content-type": "application/problem+json"},
        )
    )
    with pytest.raises(TrainingJobNotFoundError):
        async with aclient._open_sse("GET", PATH, raise_for=_raise):
            pytest.fail("the stream must not open")


async def test_async_a_mapper_that_does_not_raise_still_fails_the_open(
    aclient: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    mock.get(PATH).mock(return_value=httpx.Response(302, headers={"location": "https://x.test/"}))
    with pytest.raises(APIError) as caught:
        async with aclient._open_sse("GET", PATH, raise_for=lambda _r: None):
            pytest.fail("the stream must not open")
    assert caught.value.status_code == 302


@pytest.mark.parametrize(
    ("raised", "text"),
    [
        (httpx.ConnectError(f"refused {URL}?token=tok123"), "Connection failed"),
        (httpx.ConnectTimeout(f"slow {URL}?token=tok123"), "Request timed out"),
    ],
)
async def test_async_a_transport_error_is_an_api_error_without_secrets(
    aclient: AsyncDagnamClient, mock: respx.MockRouter, raised: Exception, text: str
) -> None:
    mock.get(PATH).mock(side_effect=raised)
    with pytest.raises(APIError, match=text) as caught:
        async with aclient._open_sse("GET", PATH, raise_for=_raise):
            pytest.fail("the stream must not open")
    assert "tok123" not in str(caught.value)


async def test_async_too_many_event_streams_is_retried_after_the_wait(
    aclient: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    waits: list[float] = []

    async def record(seconds: float) -> None:
        waits.append(seconds)

    aclient._async_sleep = record
    busy = {
        "type": "about:blank",
        "title": "Too Many Requests",
        "status": 429,
        "code": "too_many_event_streams",
    }
    route = mock.get(PATH).mock(
        side_effect=[
            httpx.Response(429, json=busy, headers={"retry-after": "2"}),
            httpx.Response(200, text=EVENTS),
        ]
    )
    async with aclient._open_sse("GET", PATH, raise_for=_raise) as resp:
        assert (await resp.aread()).decode() == EVENTS
    assert waits == [2.0]
    assert route.call_count == 2
