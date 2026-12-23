"""Tests for ``dagnam.resources.model_artifacts.push``."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, ChecksumError, ModelError, UploadError
from dagnam.resources import models
from dagnam.resources.model_artifacts import (
    _infer_artifact_type,  # pyright: ignore[reportPrivateUsage]  # the naming table under test
)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("adapter_model.safetensors", "adapter"),
        ("adapter_config.json", "adapter"),
        ("tokenizer.json", "tokenizer"),
        ("tokenizer_config.json", "tokenizer"),
        ("special_tokens_map.json", "tokenizer"),
        ("config.json", "architecture_config"),
        ("README.md", "readme"),
        ("model.safetensors", "weights"),
    ],
)
def test_the_artifact_type_comes_from_the_name(name: str, kind: str) -> None:
    assert _infer_artifact_type(Path(name)) == kind


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _client(*statuses: str) -> MagicMock:
    client = MagicMock(spec=DagnamClient)
    client.create_model_entry.return_value = {"id": "entry-1"}
    client.create_model_version.return_value = {"id": "version-1"}
    client.list_model_version_artifacts.side_effect = [
        {"items": [{"logical_key": "weights/w.onnx", "verification_status": s}]} for s in statuses
    ]
    client.finalize_model_version.return_value = {"id": "version-1", "status": "ready"}
    return client


def _push(client: MagicMock, files: list[Path], clock: _Clock) -> object:
    return models.push(
        name="m",
        slug="m",
        description="d",
        files=[str(f) for f in files],
        inspection_timeout=10,
        poll_seconds=5,
        sleep=clock.sleep,
        now=clock,
        client=client,
    )


def _file(folder: Path, name: str) -> Path:
    path = folder / name
    path.write_bytes(b"w")
    return path


def test_push_uploads_then_waits_for_verification(tmp_path: Path) -> None:
    client, clock = _client("pending", "verified"), _Clock()
    files = [_file(tmp_path, "w.onnx"), _file(tmp_path, "config.json")]
    assert _push(client, files, clock) == {"id": "version-1", "status": "ready"}
    assert [c.kwargs for c in client.upload_model_artifact.call_args_list] == [
        {"artifact_type": "weights", "logical_key": "weights/w.onnx"},
        {"artifact_type": "architecture_config", "logical_key": "architecture_config/config.json"},
    ]
    assert clock.now == 5
    client.finalize_model_version.assert_called_once_with("version-1")


def test_a_failed_verification_is_a_checksum_error(tmp_path: Path) -> None:
    client = _client("failed")
    with pytest.raises(ChecksumError, match=r"weights/w\.onnx"):
        _push(client, [_file(tmp_path, "w.onnx")], _Clock())
    client.finalize_model_version.assert_not_called()


def test_push_gives_up_after_the_inspection_timeout(tmp_path: Path) -> None:
    client, clock = _client("pending", "pending", "pending"), _Clock()
    with pytest.raises(ModelError, match="still being verified"):
        _push(client, [_file(tmp_path, "w.onnx")], clock)
    assert clock.now == 10


@pytest.mark.parametrize(
    ("names", "error"),
    [
        (["w.onnx", "missing"], FileNotFoundError),
        (["w.onnx", "w.pt"], ValueError),
        (["w.onnx", "w.onnx"], ModelError),
    ],
)
def test_a_bad_file_list_creates_nothing(
    tmp_path: Path, names: list[str], error: type[Exception]
) -> None:
    _file(tmp_path, "w.onnx")
    client = _client()
    with pytest.raises(error):
        _push(client, [tmp_path / name for name in names], _Clock())
    client.create_model_entry.assert_not_called()


@pytest.mark.parametrize(("name", "data"), [("my weights.onnx", b"w"), ("w.onnx", b"")])
def test_a_name_or_file_the_platform_refuses_creates_nothing(
    tmp_path: Path, name: str, data: bytes
) -> None:
    (tmp_path / name).write_bytes(data)
    client = _client()
    with pytest.raises(ValueError, match=r"empty|use only"):
        _push(client, [tmp_path / name], _Clock())
    client.create_model_entry.assert_not_called()


@pytest.mark.parametrize("status", [0, 502])
def test_a_lost_finalize_answer_reads_the_version(tmp_path: Path, status: int) -> None:
    client = _client("verified")
    client.finalize_model_version.side_effect = APIError(status, "lost")
    client.get_model_version.return_value = {"id": "version-1", "status": "ready"}
    files = [_file(tmp_path, "w.onnx")]
    assert _push(client, files, _Clock()) == {"id": "version-1", "status": "ready"}


@pytest.mark.parametrize(("status", "found"), [(0, "draft"), (422, "ready")])
def test_a_failed_finalize_is_raised(tmp_path: Path, status: int, found: str) -> None:
    client = _client("verified")
    client.finalize_model_version.side_effect = APIError(status, "no")
    client.get_model_version.return_value = {"id": "version-1", "status": found}
    with pytest.raises(APIError):
        _push(client, [_file(tmp_path, "w.onnx")], _Clock())


def test_a_failed_upload_names_the_draft_and_how_to_continue_it(tmp_path: Path) -> None:
    client = _client()
    client.upload_model_artifact.side_effect = UploadError("storage said no")
    with pytest.raises(UploadError) as raised:
        _push(client, [_file(tmp_path, "w.onnx")], _Clock())
    (note,) = raised.value.__notes__
    assert "version-1" in note
    assert "continue_push" in note


def _draft(*rows: tuple[str, str, str]) -> MagicMock:
    """A client whose draft holds ``(logical_key, status, sha256)`` rows, then verifies all."""
    client = _client()
    client.get_model_version.return_value = {"id": "version-1", "status": "draft"}
    held = [{"logical_key": k, "verification_status": s, "sha256": d} for k, s, d in rows]
    client.list_model_version_artifacts.side_effect = [{"items": held}, {"items": []}]
    return client


def test_continue_push_sends_only_what_the_draft_does_not_hold(tmp_path: Path) -> None:
    held = _file(tmp_path, "w.onnx")
    missing = _file(tmp_path, "config.json")
    failed = _file(tmp_path, "README.md")
    client = _draft(
        ("weights/w.onnx", "verified", hashlib.sha256(b"w").hexdigest()),
        ("readme/README.md", "failed", hashlib.sha256(b"w").hexdigest()),
    )
    assert models.continue_push(
        "version-1", files=[str(held), str(missing), str(failed)], client=client
    ) == {"id": "version-1", "status": "ready"}
    assert [c.kwargs["logical_key"] for c in client.upload_model_artifact.call_args_list] == [
        "architecture_config/config.json",
        "readme/README.md",
    ]
    client.create_model_entry.assert_not_called()
    client.finalize_model_version.assert_called_once_with("version-1")


def test_continue_push_refuses_to_publish_older_bytes_than_the_file(tmp_path: Path) -> None:
    client = _draft(("weights/w.onnx", "verified", "0" * 64))
    with pytest.raises(ModelError, match="different content"):
        models.continue_push("version-1", files=[str(_file(tmp_path, "w.onnx"))], client=client)
    client.upload_model_artifact.assert_not_called()
    client.finalize_model_version.assert_not_called()


def test_continue_push_sends_an_unverified_file_again(tmp_path: Path) -> None:
    """A reservation whose bytes never arrived reads pending too, and only a resend ends it."""
    client = _draft(("weights/w.onnx", "pending", hashlib.sha256(b"w").hexdigest()))
    models.continue_push("version-1", files=[str(_file(tmp_path, "w.onnx"))], client=client)
    client.upload_model_artifact.assert_called_once()
    client.finalize_model_version.assert_called_once_with("version-1")


def test_continue_push_refuses_a_draft_holding_a_file_that_was_not_named(tmp_path: Path) -> None:
    client = _draft(("weights/old.onnx", "verified", "0" * 64))
    with pytest.raises(ModelError, match=r"also holds weights/old\.onnx"):
        models.continue_push("version-1", files=[str(_file(tmp_path, "new.onnx"))], client=client)
    client.upload_model_artifact.assert_not_called()
    client.finalize_model_version.assert_not_called()


@pytest.mark.parametrize("extra", [(), ("weights/more.onnx",)], ids=["same files", "more held"])
def test_continue_push_returns_a_version_already_published(
    tmp_path: Path, extra: tuple[str, ...]
) -> None:
    digest = hashlib.sha256(b"w").hexdigest()
    client = _draft(*((k, "verified", digest) for k in ("weights/w.onnx", *extra)))
    client.get_model_version.return_value = {"id": "version-1", "status": "ready"}
    assert models.continue_push(
        "version-1", files=[str(_file(tmp_path, "w.onnx"))], client=client
    ) == {"id": "version-1", "status": "ready"}
    client.upload_model_artifact.assert_not_called()
    client.finalize_model_version.assert_not_called()


def test_continue_push_cannot_add_to_a_published_version(tmp_path: Path) -> None:
    client = _draft()
    client.get_model_version.return_value = {"id": "version-1", "status": "ready"}
    with pytest.raises(ModelError, match=r"published without w\.onnx"):
        models.continue_push("version-1", files=[str(_file(tmp_path, "w.onnx"))], client=client)
    client.upload_model_artifact.assert_not_called()
