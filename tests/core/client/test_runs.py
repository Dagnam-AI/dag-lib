"""Run authentication and transfer protocol."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import AuthError, TrainingStateError
from dagnam._core.tar_stream import DirectoryTar, FileStream
from dagnam._types import ensure_json_array

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker
JOB = "https://api.test/v2/training/jobs/j"
RUN = JOB + "/run"
PUSH = RUN + "/checkpoints"
URL = "https://store.test/object"
PUT = {"method": "PUT", "headers": {}, "url": URL}


def test_reports_use_the_run_token_not_the_account_credential(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    with pytest.raises(AuthError):
        client.end_run("j", status="completed")
    rmock.post(JOB + "/run-token", json={"token": "run"})
    client.mint_run_token("j")
    rmock.get(RUN + "/inputs", json={"datasets": []})
    rmock.post(RUN + "/evaluation-results", json={"stored": 1})
    rmock.post(RUN + "/end", json={"status": "failed"})
    assert client.get_run_inputs("j") == {"datasets": []}
    assert client.post_evaluation_results("j", [{"value": 1}]) == {"stored": 1}
    client.end_run("j", status="failed", error="aborted", exit_code=137)
    assert rmock.last_request.json() == {
        "status": "failed",
        "exit_code": 137,
        "phase": "train",
        "output_tail": "aborted",
    }
    assert all(r.headers["Authorization"] == "Bearer run" for r in rmock.request_history[1:])
    with pytest.raises(AuthError):
        client.get_run_inputs("other")


def test_dropped_metrics_are_counted_not_raised(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j", "run")
    rmock.post(RUN + "/events", json={"accepted": 1, "dropped_metrics": 2})
    reply = client.upload_training_events("j", [{"type": "heartbeat"}] * 101)
    assert reply["dropped_metrics"] == 4
    assert len(rmock.request_history) == 2


def test_push_checkpoint_reserves_puts_completes_and_returns_the_old_shape(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    client.bind_run_token("j", "run")
    file = tmp_path / "w.pt"
    file.write_bytes(b"abc")
    rmock.post(PUSH, json={"upload": {"id": "u"}, "put": PUT})

    def stored(request: Any, context: Any) -> str:
        b"".join(request.body)  # storage reads the body; the digest is of what it consumed
        return ""

    rmock.put(URL, text=stored)
    rmock.post(PUSH + "/u/complete", json={"id": "c", "epoch": 2, "step": 3, "size_bytes": 3})
    result = client.push_checkpoint("j", FileStream(file), epoch=2, step=3, name=file.name)
    assert result == {
        "checkpoint_id": "c",
        "epoch": 2,
        "step": 3,
        "size_bytes": 3,
        "sha256": hashlib.sha256(b"abc").hexdigest(),
    }
    assert "Authorization" not in rmock.request_history[1].headers
    assert rmock.last_request.json() == {"parts": []}


def test_a_directory_checkpoint_is_one_tar_sent_in_parts(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    client.bind_run_token("j", "run")
    (tmp_path / "weights").write_bytes(b"abc")
    tar = DirectoryTar(tmp_path)
    rmock.post(
        PUSH,
        json={"upload": {"id": "u"}, "multipart": {"part_count": 2, "part_bytes": len(tar) // 2}},
    )
    rmock.post(PUSH + "/u/parts", json={"parts": [{"part_number": i, "put": PUT} for i in (1, 2)]})
    rmock.put(URL, headers={"ETag": "tag"})
    rmock.post(PUSH + "/u/complete", json={"id": "c"})
    client.push_checkpoint("j", tar, epoch=2, step=3, name="weights.tar")
    assert b"".join(
        cast("bytes", r.body) for r in rmock.request_history if r.method == "PUT"
    ) == b"".join(tar)
    assert len(ensure_json_array(rmock.last_request.json()["parts"])) == 2


def test_a_409_not_accepting_checkpoints_is_a_training_state_error(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    client.bind_run_token("j", "run")
    path = tmp_path / "w.pt"
    path.write_bytes(b"a")
    rmock.post(PUSH, status_code=409, json={"code": "not_accepting_checkpoints"})
    with pytest.raises(TrainingStateError):
        client.push_checkpoint("j", FileStream(path), epoch=0, step=1, name=path.name)


def test_an_artifact_is_reserved_by_type_with_its_digest_then_completed(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    client.bind_run_token("j", "run")
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"abc")
    base = RUN + "/artifacts"
    rmock.post(base, json={"upload": {"id": "u"}, "put": PUT})
    rmock.put(URL, status_code=200)
    rmock.post(base + "/u/complete", json={"id": "a"})
    assert client.upload_run_artifact("j", path, name="weights", sha256="d") == {"id": "a"}
    assert rmock.request_history[0].json() == {"name": "weights", "size_bytes": 3, "sha256": "d"}
    assert "Authorization" not in rmock.request_history[1].headers
