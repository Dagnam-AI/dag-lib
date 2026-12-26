"""Wire-level coverage for project thumbnail upload/download (sync client)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, ProjectNotFoundError, UploadError

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
THUMB = f"{API}/v2/projects/proj-1/thumbnail"
STORE = "https://store.test/signed?sig=s"
PROBLEM = {"Content-Type": "application/problem+json"}
TICKET = {"upload": {"id": "u1"}, "put": {"method": "PUT", "url": STORE, "headers": {}}}


def _image(tmp_path: Path, name: str = "thumb.png") -> Path:
    path = tmp_path / name
    path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return path


def test_thumbnail_upload_is_three_calls(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.post(f"{THUMB}/uploads", status_code=201, json=TICKET)
    rmock.put(STORE, status_code=200)
    rmock.post(f"{THUMB}/uploads/u1/complete", json={"upload": {"id": "u1"}})
    out = client.upload_project_thumbnail("proj-1", _image(tmp_path))
    assert out == {"upload": {"id": "u1"}}
    reserve, put, complete = rmock.request_history
    assert reserve.json() == {
        "filename": "thumb.png",
        "size_bytes": 12,
        "content_type": "image/png",
    }
    assert "Authorization" not in put.headers
    assert complete.json() == {"parts": []}


def test_a_refused_image_type_is_an_upload_error(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.post(
        f"{THUMB}/uploads",
        status_code=422,
        json={"code": "validation_failed", "detail": "filename"},
        headers=PROBLEM,
    )
    with pytest.raises(UploadError, match="filename"):
        client.upload_project_thumbnail("proj-1", _image(tmp_path, "thumb.gif"))
    assert rmock.last_request.json()["content_type"] == "application/octet-stream"


def test_upload_to_a_project_that_is_not_yours(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.post(f"{THUMB}/uploads", status_code=404, json={"code": "not_found"}, headers=PROBLEM)
    with pytest.raises(ProjectNotFoundError):
        client.upload_project_thumbnail("proj-1", _image(tmp_path))


def test_upload_thumbnail_missing_file_raises(client: DagnamClient, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        client.upload_project_thumbnail("proj-1", tmp_path / "nope.png")


def test_a_ticket_in_parts_is_refused(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    ticket = {"upload": {"id": "u1"}, "multipart": {"part_bytes": 4, "part_count": 3}}
    rmock.post(f"{THUMB}/uploads", status_code=201, json=ticket)
    with pytest.raises(UploadError, match="in parts"):
        client.upload_project_thumbnail("proj-1", _image(tmp_path))


def test_download_follows_the_redirect_without_the_credential(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(THUMB, status_code=302, headers={"Location": STORE})
    rmock.get(STORE, content=b"img-bytes")
    out = client.download_project_thumbnail("proj-1", tmp_path)
    assert out == tmp_path / "proj-1-thumbnail.png"
    assert out.read_bytes() == b"img-bytes"
    assert "Authorization" not in rmock.last_request.headers


def test_download_traversal_filename_is_confined(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(THUMB, status_code=302, headers={"Location": STORE})
    rmock.get(
        STORE, content=b"x", headers={"Content-Disposition": 'attachment; filename="../../passwd"'}
    )
    assert client.download_project_thumbnail("proj-1", tmp_path) == tmp_path / "passwd"


def test_download_of_no_thumbnail(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(THUMB, status_code=404, json={"code": "not_found"}, headers=PROBLEM)
    with pytest.raises(ProjectNotFoundError):
        client.download_project_thumbnail("proj-1", tmp_path)


def test_download_refused_by_storage(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(THUMB, status_code=302, headers={"Location": STORE})
    rmock.get(STORE, status_code=403)
    with pytest.raises(APIError, match="Storage did not serve"):
        client.download_project_thumbnail("proj-1", tmp_path)
    assert list(tmp_path.iterdir()) == []
