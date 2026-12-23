"""Hub downloads: staging, checksums, names and redirects."""

import hashlib
import io
from pathlib import Path
from typing import override

import pytest
import requests
from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.client.hub import safe_dest
from dagnam._core.exceptions import (
    APIError,
    ChecksumError,
    HubModelNotFoundError,
    ResponseError,
)

ROOT = "https://api.test/v2/hub/models"
URL = "https://store.test/object"


def _one_file(rmock: RequestsMocker, checksum: str | None = None) -> None:
    item = {"id": "f", "file_name": "config.json", "checksum": checksum}
    rmock.get(ROOT + "/m/files", status_code=200, json={"items": [item]})
    rmock.get(ROOT + "/m/files/f/content", status_code=302, headers={"Location": URL})


def test_a_download_with_the_listed_checksum_replaces_the_file(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    _one_file(rmock, hashlib.sha256(b"new").hexdigest())
    rmock.get(URL, content=b"new")
    (tmp_path / "config.json").write_bytes(b"old")
    assert client.download_hub_model_files("m", tmp_path)[0].read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_a_wrong_checksum_leaves_no_file(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    _one_file(rmock, hashlib.sha256(b"other").hexdigest())
    rmock.get(URL, content=b"new")
    with pytest.raises(ChecksumError):
        client.download_hub_model_files("m", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_an_interrupted_download_keeps_the_existing_file(
    client: DagnamClient,
    rmock: RequestsMocker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(_resp: object, dest: Path, **_kwargs: object) -> Path:
        dest.write_bytes(b"ha")
        raise requests.ConnectionError("dropped")

    monkeypatch.setattr(client, "_stream_response_to_file", broken)
    _one_file(rmock)
    rmock.get(URL, content=b"new")
    (tmp_path / "config.json").write_bytes(b"old")
    with pytest.raises(APIError, match="interrupted"):
        client.download_hub_model_files("m", tmp_path)
    assert [(p.name, p.read_bytes()) for p in tmp_path.iterdir()] == [("config.json", b"old")]


class _CountingBody(io.BytesIO):
    """A response body that counts the bytes the client actually pulled from it."""

    def __init__(self, size: int) -> None:
        super().__init__(b"x" * size)
        self.served = 0

    @override
    def read(self, size: int | None = -1) -> bytes:
        chunk = super().read(size)
        self.served += len(chunk)
        return chunk


def test_a_refused_contents_error_body_is_read_for_a_bounded_prefix(
    client: DagnamClient,
    rmock: RequestsMocker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client, "_sleep", lambda _seconds: None)
    body = _CountingBody(8 * 1024 * 1024)
    rmock.get(ROOT + "/m/files", json={"items": [{"id": "f", "file_name": "w.onnx"}]})
    rmock.get(ROOT + "/m/files/f/content", status_code=502, body=body)
    with pytest.raises(APIError):
        client.download_hub_model_files("m", tmp_path)
    assert body.served <= 80 * 1024
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    ["", ".", "..", "/etc/x", "a/b", "a\\b", "C:x", "a\x00", "CON", "NUL.onnx", "a.", "a "],
)
def test_a_name_that_is_not_one_plain_file_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ResponseError):
        safe_dest(tmp_path, name)


def test_a_symlink_at_the_destination_is_refused(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    (tmp_path / "config.json").symlink_to(tmp_path / "elsewhere")
    _one_file(rmock)
    rmock.get(URL, content=b"new")
    with pytest.raises(ResponseError):
        client.download_hub_model_files("m", tmp_path)
    assert not (tmp_path / "elsewhere").exists()


def test_a_link_named_like_a_partial_file_is_never_written_through(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    (tmp_path / "config.json.part").symlink_to(tmp_path / "elsewhere")
    _one_file(rmock)
    rmock.get(URL, content=b"new")
    assert client.download_hub_model_files("m", tmp_path)[0].read_bytes() == b"new"
    assert not (tmp_path / "elsewhere").exists()


def test_names_that_differ_only_by_case_are_not_both_saved(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    items = [{"id": "a", "file_name": "w.onnx"}, {"id": "b", "file_name": "W.onnx"}]
    rmock.get(ROOT + "/m/files", json={"items": items})
    with pytest.raises(ResponseError, match="duplicate"):
        client.download_hub_model_files("m", tmp_path)


def test_an_unknown_file_id_and_search_filter_are_refused(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(ROOT + "/m/files?version_id=v", json={"items": []})
    with pytest.raises(ValueError, match="No such file"):
        client.download_hub_model_files("m", tmp_path, "f", "v")
    with pytest.raises(ValueError, match="filter"):
        client.list_hub_models(nonsense=1)
    with pytest.raises(ValueError, match="checkpoint_id"):
        client.add_file_from_training("m", "j", artifact="checkpoint")
    assert rmock.call_count == 1


@pytest.mark.parametrize(
    ("headers", "status"),
    [({}, 302), ({"Location": "/_dev/o", "Content-Type": "application/problem+json"}, 404)],
    ids=["no_location", "404"],
)
def test_a_content_request_that_gives_no_file_raises(
    client: DagnamClient,
    rmock: RequestsMocker,
    tmp_path: Path,
    headers: dict[str, str],
    status: int,
) -> None:
    rmock.get(ROOT + "/m/files", json={"items": [{"id": "f", "file_name": "w.onnx"}]})
    rmock.get(ROOT + "/m/files/f/content", status_code=status, headers=headers)
    with pytest.raises((ResponseError, HubModelNotFoundError)):
        client.download_hub_model_files("m", tmp_path)


def test_a_relative_location_is_joined_to_the_content_url(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(ROOT + "/m/files", json={"items": [{"id": "f", "file_name": "w.onnx"}]})
    rmock.get(ROOT + "/m/files/f/content", status_code=302, headers={"Location": "/_dev/o"})
    rmock.get("https://api.test/_dev/o", content=b"w")
    assert client.download_hub_model_files("m", tmp_path)[0].read_bytes() == b"w"
