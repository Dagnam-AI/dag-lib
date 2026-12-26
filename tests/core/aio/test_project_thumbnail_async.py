"""Wire-level coverage for project thumbnail upload/download (async client)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import APIError, ProjectNotFoundError, UploadError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

THUMB = "/v2/projects/proj-1/thumbnail"
STORE = "https://store.test/signed"
PROBLEM = {"Content-Type": "application/problem+json"}
TICKET = {"upload": {"id": "u1"}, "put": {"method": "PUT", "url": STORE, "headers": {}}}

pytestmark = pytest.mark.anyio


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "thumb.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return path


async def test_thumbnail_upload_is_three_calls(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    reserve = mock.post(f"{THUMB}/uploads").mock(return_value=httpx.Response(201, json=TICKET))
    put = mock.put(STORE).mock(return_value=httpx.Response(200))
    complete = mock.post(f"{THUMB}/uploads/u1/complete").mock(
        return_value=httpx.Response(200, json={"upload": {"id": "u1"}})
    )
    out = await client.upload_project_thumbnail("proj-1", _image(tmp_path))
    assert out == {"upload": {"id": "u1"}}
    assert [reserve.call_count, put.call_count, complete.call_count] == [1, 1, 1]
    assert "authorization" not in put.calls[0].request.headers


async def test_a_refused_image_type_is_an_upload_error(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.post(f"{THUMB}/uploads").mock(
        return_value=httpx.Response(422, json={"code": "validation_failed"}, headers=PROBLEM)
    )
    with pytest.raises(UploadError):
        await client.upload_project_thumbnail("proj-1", _image(tmp_path))


async def test_upload_missing_file_raises(client: AsyncDagnamClient, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await client.upload_project_thumbnail("proj-1", tmp_path / "nope.png")


async def test_a_ticket_in_parts_is_refused(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    ticket = {"upload": {"id": "u1"}, "multipart": {"part_bytes": 4, "part_count": 3}}
    mock.post(f"{THUMB}/uploads").mock(return_value=httpx.Response(201, json=ticket))
    with pytest.raises(UploadError, match="in parts"):
        await client.upload_project_thumbnail("proj-1", _image(tmp_path))


async def test_download_follows_the_redirect_without_the_credential(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(THUMB).mock(return_value=httpx.Response(302, headers={"Location": STORE}))
    stored = mock.get(STORE).mock(return_value=httpx.Response(200, content=b"img-bytes"))
    out = await client.download_project_thumbnail("proj-1", tmp_path)
    assert out.read_bytes() == b"img-bytes"
    assert "authorization" not in stored.calls[0].request.headers


async def test_download_of_no_thumbnail(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(THUMB).mock(
        return_value=httpx.Response(404, json={"code": "not_found"}, headers=PROBLEM)
    )
    with pytest.raises(ProjectNotFoundError):
        await client.download_project_thumbnail("proj-1", tmp_path)


async def test_download_refused_by_storage(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(THUMB).mock(return_value=httpx.Response(302, headers={"Location": STORE}))
    mock.get(STORE).mock(return_value=httpx.Response(403))
    with pytest.raises(APIError, match="Storage did not serve"):
        await client.download_project_thumbnail("proj-1", tmp_path)


@pytest.mark.parametrize(
    ("error", "message"),
    [(httpx.ConnectError("x"), "Connection failed"), (httpx.ConnectTimeout("x"), "timed out")],
    ids=["connect", "timeout"],
)
async def test_download_transport_errors(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    error: Exception,
    message: str,
) -> None:
    mock.get(THUMB).mock(side_effect=error)
    with pytest.raises(APIError, match=message):
        await client.download_project_thumbnail("proj-1", tmp_path)
