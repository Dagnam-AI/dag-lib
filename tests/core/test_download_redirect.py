"""A download follows one redirect, without the credential, and refuses a second."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
import requests_mock as rm_module
import respx

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.aio.base import redirect_location, refuse_second_redirect
from dagnam._core.client import DagnamClient
from dagnam._core.client.base_download import REDIRECT_STATUSES, is_redirect_response
from dagnam._core.exceptions import APIError

API = "https://api.test"
FIRST = "https://store.test/first?X-Sig=ONE"
SECOND = "https://store.test/second?X-Sig=TWO"
CHECKPOINT = "/api/v1/training/jobs/j1/checkpoints/c1/download"
ARTIFACT = "/api/v1/model-versions/v1/artifacts/a1/download"
HUB_LINKS = "/api/v1/hub/models/m1/download"
REFUSED = "redirected more than once"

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
    return DagnamClient(API, "k")


@pytest.fixture
async def aclient() -> AsyncIterator[AsyncDagnamClient]:
    c = AsyncDagnamClient(API, "k")
    try:
        yield c
    finally:
        await c.__aexit__()


@pytest.fixture
def mock() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=API, assert_all_called=False) as r:
        yield r


class _Stub:
    text = ""
    content = b""

    def __init__(self, status_code: int, location: str | None = "https://store.test/x") -> None:
        self.status_code = status_code
        self.headers = {} if location is None else {"Location": location}


@pytest.mark.parametrize("status", sorted(REDIRECT_STATUSES))
def test_the_four_redirect_statuses_are_followed(status: int) -> None:
    assert is_redirect_response(_Stub(status))


@pytest.mark.parametrize("status", [300, 301, 304, 305, 399])
def test_other_3xx_answers_are_not_redirects(status: int) -> None:
    assert not is_redirect_response(_Stub(status))


# sync ------------------------------------------------------------------------------


def test_a_302_download_is_followed_once_without_the_credential(
    client: DagnamClient, rmock: rm_module.Mocker, tmp_path: Path
) -> None:
    rmock.get(f"{API}{CHECKPOINT}", status_code=302, headers={"Location": FIRST})
    rmock.get(FIRST, content=b"weights", headers={"X-Checksum-SHA256": "abc"})
    written, checksum = client.download_checkpoint_stream("j1", "c1", tmp_path / "c.bin")
    assert written.read_bytes() == b"weights"
    assert checksum == "abc"
    last = rmock.last_request
    assert last is not None
    assert "Authorization" not in last.headers


def test_a_relative_redirect_is_joined_to_the_url_it_answered(
    client: DagnamClient, rmock: rm_module.Mocker, tmp_path: Path
) -> None:
    rmock.get(f"{API}{CHECKPOINT}", status_code=307, headers={"Location": "/blob/c1"})
    rmock.get(f"{API}/blob/c1", content=b"w")
    written, _ = client.download_checkpoint_stream("j1", "c1", tmp_path / "c.bin")
    assert written.read_bytes() == b"w"


def test_a_second_redirect_is_refused_for_a_checkpoint(
    client: DagnamClient, rmock: rm_module.Mocker, tmp_path: Path
) -> None:
    rmock.get(f"{API}{CHECKPOINT}", status_code=302, headers={"Location": FIRST})
    rmock.get(FIRST, status_code=302, headers={"Location": SECOND})
    rmock.get(SECOND, content=b"never")
    with pytest.raises(APIError, match=REFUSED) as caught:
        client.download_checkpoint_stream("j1", "c1", tmp_path / "c.bin")
    assert caught.value.status_code == 302
    assert [r.url for r in rmock.request_history] == [f"{API}{CHECKPOINT}", FIRST]


def test_a_second_redirect_is_refused_for_a_model_artifact(
    client: DagnamClient, rmock: rm_module.Mocker, tmp_path: Path
) -> None:
    rmock.get(f"{API}{ARTIFACT}", status_code=307, headers={"Location": FIRST})
    rmock.get(FIRST, status_code=308, headers={"Location": SECOND})
    with pytest.raises(APIError, match=REFUSED):
        client.download_model_artifact_stream("v1", "a1", tmp_path / "a.bin")


def test_a_second_redirect_is_refused_for_a_hub_file(
    client: DagnamClient, rmock: rm_module.Mocker, tmp_path: Path
) -> None:
    link = {"files": [{"file_id": "f1", "file_name": "w.bin", "url": FIRST}]}
    rmock.post(f"{API}{HUB_LINKS}", json=link)
    rmock.get(FIRST, status_code=302, headers={"Location": SECOND})
    rmock.get(SECOND, status_code=302, headers={"Location": FIRST})
    with pytest.raises(APIError, match=REFUSED):
        client.download_hub_model_files("m1", tmp_path)


# async -----------------------------------------------------------------------------


def _answer(status: int, location: str | None, url: str = FIRST) -> httpx.Response:
    headers = {} if location is None else {"location": location}
    return httpx.Response(status, headers=headers, request=httpx.Request("GET", url))


@pytest.mark.parametrize("status", sorted(REDIRECT_STATUSES))
def test_async_redirect_location_joins_a_relative_location(status: int) -> None:
    assert redirect_location(_answer(status, "/blob/x")) == "https://store.test/blob/x"
    assert redirect_location(_answer(status, SECOND)) == SECOND


@pytest.mark.parametrize(
    ("status", "location"), [(301, SECOND), (200, SECOND), (302, None), (302, "")]
)
def test_async_redirect_location_ignores_the_rest(status: int, location: str | None) -> None:
    assert redirect_location(_answer(status, location)) is None
    refuse_second_redirect(_answer(status, location))


def test_async_a_second_redirect_is_an_api_error() -> None:
    with pytest.raises(APIError, match=REFUSED) as caught:
        refuse_second_redirect(_answer(307, SECOND))
    assert caught.value.status_code == 307


async def test_async_a_302_checkpoint_is_followed_without_the_credential(
    aclient: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock.get(CHECKPOINT).mock(return_value=httpx.Response(302, headers={"location": FIRST}))
    stored = mock.get(FIRST).mock(return_value=httpx.Response(200, content=b"w"))
    written, _ = await aclient.download_checkpoint("j1", "c1", tmp_path / "c.bin")
    assert written.read_bytes() == b"w"
    assert "authorization" not in stored.calls[-1].request.headers


async def test_async_a_second_redirect_is_refused_for_a_checkpoint(
    aclient: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock.get(CHECKPOINT).mock(return_value=httpx.Response(302, headers={"location": FIRST}))
    mock.get(FIRST).mock(return_value=httpx.Response(302, headers={"location": SECOND}))
    with pytest.raises(APIError, match=REFUSED):
        await aclient.download_checkpoint("j1", "c1", tmp_path / "c.bin")


async def test_async_a_second_redirect_is_refused_for_a_model_artifact(
    aclient: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock.get(ARTIFACT).mock(return_value=httpx.Response(307, headers={"location": FIRST}))
    mock.get(FIRST).mock(return_value=httpx.Response(308, headers={"location": SECOND}))
    with pytest.raises(APIError, match=REFUSED):
        await aclient.download_model_artifact("v1", "a1", tmp_path / "a.bin")


async def test_async_a_second_redirect_is_refused_for_a_hub_file(
    aclient: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    link = {"files": [{"file_id": "f1", "file_name": "w.bin", "url": FIRST}]}
    mock.post(HUB_LINKS).mock(return_value=httpx.Response(200, json=link))
    mock.get(FIRST).mock(return_value=httpx.Response(302, headers={"location": SECOND}))
    mock.get(SECOND).mock(return_value=httpx.Response(302, headers={"location": FIRST}))
    with pytest.raises(APIError, match=REFUSED):
        await aclient.download_hub_model_files("m1", tmp_path)
