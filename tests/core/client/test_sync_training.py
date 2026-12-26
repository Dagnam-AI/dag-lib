"""Wire-level coverage for the sync training client mixin."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    APIError,
    CheckpointNotFoundError,
    LROTimeoutError,
    ResponseError,
    TrainingJobNotFoundError,
    TrainingStateError,
)

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

API = "https://api.test"


# ---------------------------------------------------------------- _training_request


def test_create_training_job_posts_payload(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs", json={"id": "j1"})
    assert client.create_training_job({"project_id": "p1"}) == {"id": "j1"}
    assert rmock.last_request.json() == {"project_id": "p1"}


def test_training_request_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    # create is a POST → issued once, mapped centrally to APIError(0, "Request failed").
    rmock.post(f"{API}/v2/training/jobs", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.create_training_job({"project_id": "p1"})


def test_training_request_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.create_training_job({"project_id": "p1"})


def test_training_get_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/training/jobs/j1",
        [{"status_code": 503}, {"status_code": 200, "json": {"id": "j1"}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.get_training_job("j1") == {"id": "j1"}
    assert rmock.call_count == 2


def test_training_get_404_not_retried(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/training/jobs/j1",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    client._sleep = lambda _s: None
    with pytest.raises(TrainingJobNotFoundError):
        client.get_training_job("j1")
    assert rmock.call_count == 1


def test_training_request_collection_404_is_generic_apierror(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    # No job_id supplied -> 404 maps to APIError, not TrainingJobNotFoundError.
    rmock.post(
        f"{API}/v2/training/jobs",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
        text="missing",
    )
    with pytest.raises(APIError):
        client.create_training_job({"project_id": "p1"})


def test_training_request_job_404_maps_to_not_found(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(
        f"{API}/v2/training/jobs/j1",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(TrainingJobNotFoundError):
        client.get_training_job("j1")


def test_training_request_empty_body_raises_response_error(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    # 200 with no content -> _expect_object sees None and raises ResponseError.
    rmock.post(f"{API}/v2/training/jobs", content=b"")
    with pytest.raises(ResponseError):
        client.create_training_job({"project_id": "p1"})


def test_training_request_non_json_body_falls_back_to_text(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    # Non-JSON body -> response_json_value raises ResponseError -> returns text,
    # which _expect_object then rejects (string, not object).
    rmock.post(
        f"{API}/v2/training/jobs",
        content=b"plain text",
        headers={"Content-Type": "text/plain"},
    )
    with pytest.raises(ResponseError):
        client.create_training_job({"project_id": "p1"})


# ---------------------------------------------------------------- register_local_run


def test_register_local_run_without_max_duration(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{API}/v2/training/jobs", json={"id": "run-1"})
    result = client.register_local_run(project_id="p1", framework="pytorch", config={"epochs": 1})
    assert result == {"id": "run-1"}
    body = rmock.last_request.json()
    assert body["execution_mode"] == "local"
    assert "max_duration_seconds" not in body


def test_register_local_run_with_max_duration(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs", json={"id": "run-1"})
    client.register_local_run(
        project_id="p1", framework="pytorch", config={}, max_duration_seconds=300
    )
    assert rmock.last_request.json()["max_duration_seconds"] == 300


# ---------------------------------------------------------------- other endpoints


def test_mint_run_token(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs/j1/run-token", json={"token": "t"})
    assert client.mint_run_token("j1") == {"token": "t"}


def test_list_training_jobs_passes_filters(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs", json={"items": []})
    client.list_training_jobs(status="running", cursor="2")
    assert rmock.last_request.qs == {"status": ["running"], "cursor": ["2"]}


def test_cancel_training_job(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs/j1/cancel", json={"message": "ok"})
    assert client.cancel_training_job("j1") == {"message": "ok"}


def test_bulk_delete_training_jobs(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs/delete", json={"deleted": 2})
    assert client.bulk_delete_training_jobs(["j1", "j2"]) == {"deleted": 2}
    assert rmock.last_request.json() == {"job_ids": ["j1", "j2"]}


def test_get_training_logs(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/j1/logs", json={"items": []})
    client.get_training_logs("j1", limit=5)
    assert rmock.last_request.qs == {"limit": ["5"]}


def test_get_training_metrics(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/j1/metrics", json={"items": []})
    client.get_training_metrics("j1", metric_type="train_loss")
    assert rmock.last_request.qs == {"metric_type": ["train_loss"]}


def test_get_training_metrics_summary(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/j1/metrics/summary", json={"best_epoch": 2})
    assert client.get_training_metrics_summary("j1") == {"best_epoch": 2}


# ---------------------------------------------------------------- upload_training_events


def test_upload_training_events_empty_short_circuits(client: DagnamClient) -> None:
    client.bind_run_token("j1", "run")
    # No HTTP mock needed: empty list returns immediately.
    assert client.upload_training_events("j1", []) == {"accepted": 0, "duplicates": 0}


def test_upload_training_events_posts_default_source(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/events",
        json={"accepted": 1, "duplicates": 0},
    )
    result = client.upload_training_events("j1", [{"type": "metric"}])
    assert result == {"accepted": 1, "duplicates": 0}
    source = rmock.last_request.json()["source"]
    assert isinstance(source, dict)
    assert source["kind"] == "local_attach"


def test_upload_training_events_custom_source(client: DagnamClient, rmock: RequestsMocker) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/events",
        json={"accepted": 1, "duplicates": 0},
    )
    client.upload_training_events("j1", [{"type": "metric"}], source={"kind": "local_stream"})
    assert rmock.last_request.json()["source"] == {"kind": "local_stream"}


def test_upload_training_events_unknown_sdk_version(
    client: DagnamClient, rmock: RequestsMocker, monkeypatch: PytestMonkeyPatch
) -> None:
    client.bind_run_token("j1", "run")
    from importlib import metadata

    def _missing(_name: str) -> str:
        raise metadata.PackageNotFoundError("dagnam")

    monkeypatch.setattr(metadata, "version", _missing)
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/events",
        json={"accepted": 1, "duplicates": 0},
    )
    client.upload_training_events("j1", [{"type": "metric"}])
    source = rmock.last_request.json()["source"]
    assert isinstance(source, dict)
    assert source["sdk_version"] == "0+unknown"


def test_upload_training_events_connectionerror(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    # upload is a POST → issued once, mapped centrally to APIError(0, "Request failed").
    rmock.post(f"{API}/v2/training/jobs/j1/run/events", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.upload_training_events("j1", [{"type": "metric"}])


def test_upload_training_events_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(f"{API}/v2/training/jobs/j1/run/events", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.upload_training_events("j1", [{"type": "metric"}])


def test_upload_training_events_404_raises_job_not_found(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client.bind_run_token("j1", "run")
    rmock.post(
        f"{API}/v2/training/jobs/j1/run/events",
        headers={"Content-Type": "application/problem+json"},
        status_code=404,
    )
    with pytest.raises(TrainingJobNotFoundError):
        client.upload_training_events("j1", [{"type": "metric"}])


# ---------------------------------------------------------------- open_training_stream


def test_the_stream_opens_with_the_credential_in_the_header(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{API}/v2/training/jobs/j1/events", text="ok")
    client.open_training_stream("j1", "4").close()
    assert rmock.last_request.headers["Authorization"] == "Bearer k"
    assert rmock.last_request.headers["Last-Event-ID"] == "4"
    assert not rmock.last_request.qs
    assert len(rmock.request_history) == 1


def test_pause_is_accepted(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs/j/pause", status_code=202, json={"id": "j"})
    assert client.pause_training_job("j") == {"id": "j"}


def test_resume_returns_a_new_job(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(
        f"{API}/v2/training/jobs/j/resume",
        status_code=201,
        json={"id": "new", "resumed_from_job_id": "j"},
    )
    assert client.resume_training_job("j")["id"] == "new"
    assert rmock.last_request.json() == {}


def test_restore_of_a_gone_checkpoint_is_checkpoint_not_found(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{API}/v2/training/jobs/j/checkpoints/c/restore", status_code=410)
    with pytest.raises(CheckpointNotFoundError):
        client.restore_from_checkpoint("j", "c")


def test_cancel_on_an_ended_job_is_a_state_error_with_the_code(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(
        f"{API}/v2/training/jobs/j/cancel", status_code=409, json={"code": "job_not_cancellable"}
    )
    with pytest.raises(TrainingStateError) as caught:
        client.cancel_training_job("j")
    assert caught.value.reason == "job_not_cancellable"


def test_bulk_delete_reports_per_job_codes(client: DagnamClient, rmock: RequestsMocker) -> None:
    result = {"failed": [{"id": "j", "code": "job_running"}]}
    rmock.post(f"{API}/v2/training/jobs/delete", json=result)
    assert client.bulk_delete_training_jobs(["j"]) == result


def test_create_job_sends_idempotency_key(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs", json={"id": "j1"})
    client.create_training_job({"project_id": "p1"})
    assert rmock.last_request.headers.get("Idempotency-Key")


def test_create_job_retries_with_same_key(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(
        f"{API}/v2/training/jobs",
        [{"status_code": 503}, {"status_code": 201, "json": {"id": "j1"}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    client.create_training_job({"project_id": "p1"})
    keys = {req.headers.get("Idempotency-Key") for req in rmock.request_history}
    assert len(keys) == 1  # same key on both attempts
    assert next(iter(keys))
    assert rmock.call_count == 2


def test_create_job_409_retries_into_replay(client: DagnamClient, rmock: RequestsMocker) -> None:
    """A 409 from the server-side idempotency middleware means a copy is in
    flight — the client-side conflict-retry resolves it into the replayed 201."""
    rmock.post(
        f"{API}/v2/training/jobs",
        [
            {
                "status_code": 409,
                "json": {"detail": "A request with this Idempotency-Key is in progress"},
            },
            {"status_code": 201, "json": {"id": "j1"}},
        ],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    client.create_training_job({"project_id": "p1"})
    assert rmock.call_count == 2


# ---------------------------------------------------------------- save_model


def test_save_model_repeats_the_post_until_ready(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(
        f"{API}/v2/training/jobs/j1/model",
        [
            {"json": {"version_id": "v1", "status": "verifying"}},
            {"json": {"version_id": "v1", "status": "ready"}},
        ],
    )
    client._sleep = lambda _s: None
    assert client.save_model("j1") == {"version_id": "v1", "status": "ready"}
    assert rmock.call_count == 2


def test_save_model_without_waiting_posts_once(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs/j1/model", json={"version_id": "v1", "status": "verifying"})
    assert client.save_model("j1", wait=False)["status"] == "verifying"
    assert rmock.call_count == 1


def test_save_model_times_out_while_verifying(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/training/jobs/j1/model", json={"version_id": "v1", "status": "verifying"})
    with pytest.raises(LROTimeoutError):
        client.save_model("j1", timeout=0)


def test_save_model_refusal_names_its_reason(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(
        f"{API}/v2/training/jobs/j1/model", status_code=409, json={"error": "run_not_completed"}
    )
    with pytest.raises(TrainingStateError):
        client.save_model("j1")


def test_save_model_gone_final_model_is_a_refusal_with_a_reason(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(
        f"{API}/v2/training/jobs/j1/model", status_code=410, json={"code": "checkpoint_gone"}
    )
    with pytest.raises(TrainingStateError) as excinfo:
        client.save_model("j1")
    assert excinfo.value.reason == "checkpoint_gone"
