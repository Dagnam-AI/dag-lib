"""Paths that are not a checkpoint to send, and files that change while they are sent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import requests
from tests.core.test_checkpoint_push import _file, _Log, _saved, platform_run
from tests.typing_helpers import RequestsMocker

from dagnam._core.checkpoint_push import push_checkpoint

__all__ = ["platform_run"]  # an autouse fixture: every test here is a platform run too


@pytest.fixture
def rmock(requests_mock: RequestsMocker) -> RequestsMocker:
    return requests_mock


@pytest.fixture
def log() -> _Log:
    return _Log()


# ------------------------------------------------- what is not a checkpoint to send


def test_a_pipe_is_refused_without_blocking(
    tmp_path: Path, rmock: RequestsMocker, log: _Log
) -> None:
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    assert push_checkpoint(pipe, epoch=1, step=1, log=log) is None
    assert rmock.call_count == 0
    assert "OSError" in log.text


def test_a_device_is_refused(tmp_path: Path, rmock: RequestsMocker, log: _Log) -> None:
    assert push_checkpoint("/dev/zero", epoch=1, step=1, log=log) is None
    assert rmock.call_count == 0
    assert "OSError" in log.text


def test_an_empty_file_is_skipped_not_sent_chunked(
    tmp_path: Path, rmock: RequestsMocker, log: _Log
) -> None:
    assert push_checkpoint(_file(tmp_path, data=b""), epoch=1, step=1, log=log) is None
    assert rmock.call_count == 0
    assert log.lines == []


def test_a_directory_with_no_files_is_skipped(
    tmp_path: Path, rmock: RequestsMocker, log: _Log
) -> None:
    empty = tmp_path / "ckpt"
    empty.mkdir()
    (empty / "link").symlink_to(tmp_path)
    assert push_checkpoint(empty, epoch=1, step=1, log=log) is None
    assert rmock.call_count == 0
    assert log.lines == []


def test_a_symlinked_checkpoint_path_is_the_users_choice_and_is_followed(
    tmp_path: Path, rmock: RequestsMocker, log: _Log
) -> None:
    real = _file(tmp_path, "checkpoint_epoch_9.pth")
    (tmp_path / "latest.pth").symlink_to(real)
    _saved(rmock)
    assert push_checkpoint(tmp_path / "latest.pth", epoch=9, step=1, log=log) == "ck-1"
    assert rmock.request_history[0].json()["name"] == "latest.pth"


def test_a_file_that_changes_while_it_is_sent_is_a_logged_failure_not_a_checkpoint(
    tmp_path: Path, rmock: RequestsMocker, log: _Log
) -> None:
    victim = _file(tmp_path, data=b"S" * 3000)
    seen: list[bytes] = []

    def reply(request: Any, context: Any) -> dict[str, object]:
        victim.write_bytes(b"S" * 10)
        try:
            seen.append(b"".join(request.body))
        except OSError as exc:
            # What urllib3 does with an error raised by a body: a connection error.
            raise requests.ConnectionError("Connection aborted.") from exc
        context.status_code = 201
        return {"checkpoint_id": "ck-x"}

    _saved(rmock)
    rmock.put("https://store.test/checkpoint", json=reply)

    assert push_checkpoint(victim, epoch=1, step=1, log=log) is None

    assert seen == []
    assert "changed while it was being sent" in log.text
    assert "network error" not in log.text


def test_a_file_that_vanishes_while_it_is_sent_says_so_and_not_network_error(
    tmp_path: Path, rmock: RequestsMocker, log: _Log
) -> None:
    victim = _file(tmp_path)

    def reply(request: Any, context: Any) -> dict[str, object]:
        victim.unlink()
        try:
            b"".join(request.body)
        except OSError as exc:
            raise requests.ConnectionError("Connection aborted.") from exc
        return {}

    _saved(rmock)
    rmock.put("https://store.test/checkpoint", json=reply)

    assert push_checkpoint(victim, epoch=1, step=1, log=log) is None

    assert "FileNotFoundError" in log.text
    assert "network error" not in log.text
