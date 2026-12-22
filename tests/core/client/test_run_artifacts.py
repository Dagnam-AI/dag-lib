"""Wire-level coverage for the sync run-scoped artifact-push client methods.

The four routes a training run calls to hand its own output to the model
registry with nothing but a run token: initiate, upload, complete, finalize.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, AuthError, TrainingJobNotFoundError

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

API = "https://api.test"


# ----------------------------------------------------------------- initiate


def test_initiate_run_artifacts_posts_the_declared_file_set(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/artifacts",
        json={"version_id": "v1", "status": "draft", "artifacts": []},
    )
    result = client.initiate_run_artifacts(
        "j1", {"files": [{"filename": "model.safetensors", "size_bytes": 7}]}
    )
    assert result["version_id"] == "v1"
    assert rmock.last_request.json() == {
        "files": [{"filename": "model.safetensors", "size_bytes": 7}]
    }
    assert rmock.last_request.headers["Authorization"] == "Bearer run"


def test_initiate_run_artifacts_quotes_the_job_id(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    client.bind_run_token("a/b", "run")
    rmock.post(f"{API}/v2/training/jobs/a%2Fb/run/artifacts", json={"version_id": "v1"})
    assert client.initiate_run_artifacts("a/b", {"files": []})["version_id"] == "v1"


def test_initiate_run_artifacts_maps_404_to_job_not_found(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/artifacts",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(TrainingJobNotFoundError):
        client.initiate_run_artifacts("j1", {"files": []})


def test_initiate_run_artifacts_surfaces_a_conflict(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/artifacts",
        status_code=409,
        json={"detail": "a concurrent push for this run is already in progress; retry"},
    )
    with pytest.raises(APIError, match="concurrent push") as excinfo:
        client.initiate_run_artifacts("j1", {"files": []})
    assert excinfo.value.status_code == 409


def test_initiate_run_artifacts_maps_401_to_auth_error(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(f"{API}/v2/training/jobs/j1/run/artifacts", status_code=401)
    with pytest.raises(AuthError):
        client.initiate_run_artifacts("j1", {"files": []})


# ------------------------------------------------------------------- upload


def test_complete_run_artifact_posts_the_parts(client: DagnamClient, rmock: RequestsMocker) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/artifacts/a1/complete",
        json={"id": "a1", "verification_status": "verified"},
    )
    result = client.complete_run_artifact("j1", "a1", {"parts": []})
    assert result["verification_status"] == "verified"
    assert rmock.last_request.json() == {"parts": []}


def test_complete_run_artifact_maps_404_to_job_not_found(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/artifacts/a1/complete",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(TrainingJobNotFoundError):
        client.complete_run_artifact("j1", "a1", {"parts": []})


def test_finalize_run_artifacts_commits_the_version(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/artifacts:finalize",
        json={"version_id": "v1", "status": "ready", "artifacts": []},
    )
    assert client.finalize_run_artifacts("j1") == {
        "version_id": "v1",
        "status": "ready",
        "artifacts": [],
    }


def test_finalize_run_artifacts_surfaces_an_incomplete_version(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/artifacts:finalize",
        status_code=422,
        json={"detail": "cannot finalize a version with an artifact that is not verified"},
    )
    with pytest.raises(APIError, match="not verified"):
        client.finalize_run_artifacts("j1")
