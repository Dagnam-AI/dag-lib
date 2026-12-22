"""Tests for ``dagnam.models.push_run_artifacts`` — a run pushing its own output.

Unlike ``push``, the caller names nothing: it declares its filenames and sizes
and the server derives the registry entry, version, artifact type and storage
key from the job the run token is scoped to.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, ModelError, TrainingStateError
from dagnam.resources import model_artifacts, models

if TYPE_CHECKING:
    from pathlib import Path

    from tests.typing_helpers import PytestMonkeyPatch


def _client() -> MagicMock:
    client = MagicMock(spec=DagnamClient)
    client.finalize_run_artifacts.return_value = {"version_id": "v1"}
    return client


def test_uploads_every_file_and_finalizes(tmp_path: Path) -> None:
    first = tmp_path / "weights.safetensors"
    second = tmp_path / "config.json"
    first.write_bytes(b"w")
    second.write_bytes(b"{}")
    client = _client()
    assert models.push_run_artifacts(
        job_id="j", files=[str(first), str(second)], client=client
    ) == {"version_id": "v1"}
    assert [
        (call.args, call.kwargs["name"]) for call in client.upload_run_artifact.call_args_list
    ] == [(("j", first), "weights"), (("j", second), "architecture_config")]
    assert (
        client.upload_run_artifact.call_args_list[0].kwargs["sha256"]
        == hashlib.sha256(b"w").hexdigest()
    )
    client.finalize_run_artifacts.assert_called_once_with("j")


def test_missing_file_raises_before_any_network_call(tmp_path: Path) -> None:
    client = _client()
    with pytest.raises(FileNotFoundError):
        models.push_run_artifacts(job_id="j", files=[str(tmp_path / "none")], client=client)
    client.upload_run_artifact.assert_not_called()


def test_failure_prevents_publication(tmp_path: Path) -> None:
    client = _client()
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"x")
    client.upload_run_artifact.side_effect = APIError(409, "busy")
    with pytest.raises(APIError):
        models.push_run_artifacts(job_id="j", files=[str(path)], client=client)
    client.finalize_run_artifacts.assert_not_called()


def test_the_job_id_defaults_to_the_run_environment(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    client = _client()
    monkeypatch.setenv("DAGNAM_JOB_ID", "j-from-env")

    models.push_run_artifacts(files=[str(weights)], client=client)

    assert client.upload_run_artifact.call_args.args[0] == "j-from-env"
    client.finalize_run_artifacts.assert_called_once_with("j-from-env")


def test_without_a_job_id_it_raises_before_any_network_call(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    client = _client()
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)

    with pytest.raises(ModelError, match="DAGNAM_JOB_ID"):
        models.push_run_artifacts(files=[str(weights)], client=client)

    client.upload_run_artifact.assert_not_called()


def test_two_files_of_one_type_are_refused_before_any_network_call(tmp_path: Path) -> None:
    for name in ("a.safetensors", "b.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    client = _client()
    with pytest.raises(ModelError, match="same artifact type"):
        models.push_run_artifacts(
            job_id="j", files=[str(p) for p in tmp_path.iterdir()], client=client
        )
    client.upload_run_artifact.assert_not_called()


def test_a_verified_file_is_skipped_and_publishing_waits_for_the_checks(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"x")
    client = _client()
    client.upload_run_artifact.side_effect = TrainingStateError("dup", reason="duplicate_artifact")
    client.finalize_run_artifacts.side_effect = [APIError(422, "unverified"), {"version_id": "v1"}]
    waits: list[float] = []
    monkeypatch.setattr(model_artifacts.time, "sleep", waits.append)
    assert models.push_run_artifacts(job_id="j", files=[str(path)], client=client) == {
        "version_id": "v1"
    }
    assert waits == [5]


@pytest.mark.parametrize(("job_env", "minted"), [("j", False), (None, True)])
def test_the_run_token_is_the_jobs_own_key_or_a_minted_one(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, job_env: str | None, minted: bool
) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"x")
    client = _client()
    client.api_key = "key"
    monkeypatch.setattr(model_artifacts, "resolve_client", lambda *_args: client)
    if job_env:
        monkeypatch.setenv("DAGNAM_JOB_ID", job_env)
    else:
        monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    models.push_run_artifacts(job_id="j", files=[str(path)])
    assert client.mint_run_token.called is minted
    assert client.bind_run_token.called is not minted


def test_a_pickle_is_refused_before_any_network_call(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(b"x")
    client = _client()
    with pytest.raises(ValueError, match="convert-to-safetensors"):
        models.push_run_artifacts(job_id="j", files=[str(path)], client=client)
    client.upload_run_artifact.assert_not_called()


def test_a_file_that_was_never_pushed_is_not_waited_for(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(b"{}")
    client = _client()
    client.finalize_run_artifacts.side_effect = APIError(422, "artifacts")
    waits: list[float] = []
    monkeypatch.setattr(model_artifacts.time, "sleep", waits.append)
    with pytest.raises(ModelError, match="never pushed"):
        models.push_run_artifacts(job_id="j", files=[str(path)], client=client)
    assert waits == []
