"""The teardown's reading of the platform's answers, through the real client over HTTP.

Every body here is the platform's problem document in shape. A test that hands the walk a
hand-built exception proves nothing about what the client turns a response into.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

from dagnam_contracts.audit import DELETED_SCHEMA
import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, ModelError, ResponseError, VersionKeptError
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.claims import ClaimError, claim_recorded
from dagnam.audit.cleanup import (
    Answer,
    ask_platform,
    delete_unpublished,
    receipt_rows,
    wait_receipt,
)
from dagnam.audit.cleanup_local import unanswered
from dagnam.audit.receipt_rows import exit_status
from dagnam.audit.state import DELETE_WAITING_STATE, AuditState, StepState, load_state, save_state

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
VERSION = f"{API}/v2/registry/versions/mv-1"
AUDITS = f"{API}/v2/audits"
PROBLEM = {"Content-Type": "application/problem+json"}
SERVED = {
    "code": "weights_served",
    "detail": "A deployment or the model catalogue uses this version",
}
"""The 409 of ``DELETE /v2/registry/versions/{id}`` for a version a live deployment serves."""


def _state(audit_dir: Path) -> AuditState:
    state = AuditState(project_id="proj-1")
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: StepState(model_version_id="mv-1")}
    save_state(audit_dir, state)
    return state


def _client() -> DagnamClient:
    client = DagnamClient(API, "dk-test-key-0000")
    client._sleep = lambda _s: None
    return client


def test_the_real_client_reads_weights_served_as_a_kept_row(requests_mock: RequestsMocker) -> None:
    requests_mock.delete(VERSION, json=SERVED, status_code=409, headers=PROBLEM)

    with pytest.raises(VersionKeptError) as exc:
        _client().purge_model_version("mv-1")

    assert (exc.value.row["status"], exc.value.row["code"]) == ("kept", "weights_served")
    assert "uses this version" in str(exc.value)


def test_a_version_a_live_endpoint_serves_is_kept_and_the_unpublished_delete_waits(
    audit_dir: Path, requests_mock: RequestsMocker
) -> None:
    state = _state(audit_dir)
    requests_mock.delete(VERSION, json=SERVED, status_code=409, headers=PROBLEM)

    receipt = delete_unpublished(audit_dir, _client(), state)

    rows = {(r["kind"], r["id"]): r for r in receipt_rows(receipt)}
    kept = rows[("model_version", "mv-1")]
    assert (kept["status"], kept["code"]) == ("kept", "weights_served")
    assert "uses this version" in kept["reason"]
    assert rows[("project", "proj-1")]["code"] == "project_held"
    assert exit_status(receipt_rows(receipt), receipt.get("audit_status"), verb="delete") == 0
    assert load_state(audit_dir).halted == DELETE_WAITING_STATE
    assert [r.method for r in requests_mock.request_history] == ["DELETE"]  # nothing else was asked


@pytest.mark.parametrize(
    "answer",
    [
        {"json": {"code": "conflict", "detail": "no"}, "headers": PROBLEM},
        {"json": ["not", "an", "object"]},
        {"text": "not json at all"},
    ],
    ids=["other code", "not an object", "not json"],
)
def test_any_other_409_leaves_the_version_and_every_local_file_in_place(
    audit_dir: Path, requests_mock: RequestsMocker, answer: dict[str, Any]
) -> None:
    state = _state(audit_dir)
    requests_mock.delete(VERSION, status_code=409, **answer)
    requests_mock.get(VERSION, json={"id": "mv-1", "status": "ready"})  # it still reads back

    receipt = delete_unpublished(audit_dir, _client(), state)

    # A readable version proves nothing (it may be public), so the walk answers as not-answered.
    (row,) = receipt_rows(receipt)
    assert (row["status"], row["code"]) == ("blocked", "not_answered")
    assert exit_status(receipt_rows(receipt), receipt.get("audit_status"), verb="delete") == 1
    assert load_state(audit_dir).halted is None
    assert load_state(audit_dir).workloads["w1"][CandidateKind.HEAD_TUNE].model_version_id == "mv-1"
    with pytest.raises(ModelError) as exc:
        _client().purge_model_version("mv-1")
    assert not isinstance(exc.value, VersionKeptError)


BUSY = {"code": "teardown_in_progress", "detail": "A delete of this audit is already running."}
ACCEPTED = {"audit_id": "a1", "audit_status": "halted", "job_id": "j1"}
DONE = {"schema": DELETED_SCHEMA, "deleted_at": "2026-10-07T14:03:11Z", "entries": []}
NOT_YET = {"status_code": 404, "json": {"code": "not_found"}, "headers": PROBLEM}


def _delete(slept: list[float]) -> Answer:
    client = _client()
    return ask_platform(
        client.delete_audit, "a1", client=client, schema=DELETED_SCHEMA, sleep=slept.append
    )


def test_delete_waits_for_the_receipt_and_returns_it(requests_mock: RequestsMocker) -> None:
    requests_mock.get(f"{AUDITS}/a1/receipt", [NOT_YET, NOT_YET, {"json": DONE}])
    requests_mock.delete(f"{AUDITS}/a1", json=ACCEPTED, status_code=202)
    slept: list[float] = []

    assert _delete(slept).receipt == DONE
    assert slept == [5.0]


def test_a_receipt_held_before_the_request_is_not_taken_for_the_new_one(
    requests_mock: RequestsMocker,
) -> None:
    old = {**DONE, "deleted_at": "2026-10-06T00:00:00Z"}
    requests_mock.get(f"{AUDITS}/a1/receipt", [{"json": old}, {"json": old}, {"json": DONE}])
    requests_mock.delete(f"{AUDITS}/a1", json=ACCEPTED, status_code=202)

    assert _delete([]).receipt == DONE


def test_a_teardown_in_progress_joins_the_running_one(requests_mock: RequestsMocker) -> None:
    requests_mock.get(f"{AUDITS}/a1/receipt", [NOT_YET, NOT_YET, {"json": DONE}])
    requests_mock.delete(
        f"{AUDITS}/a1",
        [
            {"json": BUSY, "status_code": 409, "headers": {**PROBLEM, "Retry-After": "7"}},
            {"json": ACCEPTED, "status_code": 202},
        ],
    )
    slept: list[float] = []

    assert _delete(slept).receipt == DONE
    assert slept[0] == 7.0


def test_delete_times_out_with_a_clear_message_and_no_receipt(
    requests_mock: RequestsMocker,
) -> None:
    requests_mock.get(f"{AUDITS}/a1/receipt", **NOT_YET)
    requests_mock.delete(f"{AUDITS}/a1", json=ACCEPTED, status_code=202)

    answer = _delete([])

    assert answer.receipt is None
    assert "no receipt after 600s" in str(answer.failure)


def test_an_unknown_receipt_code_is_kept_verbatim(requests_mock: RequestsMocker) -> None:
    row = {"kind": "dataset", "id": "ds-1", "status": "kept", "code": "brand_new", "reason": "r"}
    requests_mock.get(f"{AUDITS}/a1/receipt", [NOT_YET, {"json": {**DONE, "entries": [row]}}])
    requests_mock.delete(f"{AUDITS}/a1", json=ACCEPTED, status_code=202)

    receipt = _delete([]).receipt

    assert receipt is not None
    assert receipt_rows(receipt) == [row]


def test_the_wait_honours_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    refused = APIError(429, "slow down", retry_after_header="9")
    monkeypatch.setattr(client, "get_audit_receipt", Mock(side_effect=[refused, DONE]))
    slept: list[float] = []

    assert wait_receipt(client, "a1", schema=DELETED_SCHEMA, sleep=slept.append) == DONE
    assert slept == [9]


@pytest.mark.parametrize("status", [404, 500])
def test_an_accepted_delete_with_no_receipt_does_not_say_nothing_was_touched(
    requests_mock: RequestsMocker, status: int
) -> None:
    """404 runs out the ten minutes; 500 is a read that fails."""
    requests_mock.get(
        f"{AUDITS}/a1/receipt",
        [{"status_code": 404, "json": {}}, {"status_code": status, "json": {}}],
    )
    requests_mock.delete(f"{AUDITS}/a1", status_code=202, json={"job_id": "j1"})
    client = _client()

    answer = ask_platform(
        client.delete_audit, "a1", client=client, schema=DELETED_SCHEMA, sleep=lambda _s: None
    )
    row = unanswered("a1", "delete", answer.failure or "", answer.unknown)["entries"][0]

    assert answer.unknown is True
    assert "outcome is not known" in row["reason"]
    assert "nothing was touched" not in row["reason"]


@pytest.mark.parametrize(
    ("reply", "unknown"),
    [
        ({"exc": requests.ConnectTimeout}, True),
        ({"status_code": 502, "json": {}}, True),
        ({"status_code": 403, "json": {}}, False),
    ],
)
def test_a_delete_with_no_answer_is_not_called_untouched(
    requests_mock: RequestsMocker, reply: dict[str, Any], unknown: bool
) -> None:
    requests_mock.get(f"{AUDITS}/a1/receipt", status_code=404, json={})
    requests_mock.delete(f"{AUDITS}/a1", **reply)
    client = _client()

    answer = ask_platform(client.delete_audit, "a1", client=client, schema=DELETED_SCHEMA)

    assert answer.receipt is None
    assert answer.unknown is unknown


def test_the_platforms_idempotency_in_progress_409_is_waited_out_by_a_create(
    requests_mock: RequestsMocker,
) -> None:
    requests_mock.post(
        AUDITS,
        [
            {"json": {"code": "idempotency_in_progress"}, "status_code": 409, "headers": PROBLEM},
            {"json": {"id": "a1"}, "status_code": 201},
        ],
    )
    client = _client()
    client.resume_creates = True

    assert client.create_audit({"project_id": "p1"})["id"] == "a1"
    assert len(requests_mock.request_history) == 2


def test_a_claim_refused_as_in_use_elsewhere_is_kept_through_the_real_client(
    audit_dir: Path, requests_mock: RequestsMocker
) -> None:
    state = AuditState(project_id="proj-1", audit_id="a1", claim_pending=True)
    state.workloads["w1"] = {
        CandidateKind.HEAD_TUNE: StepState(dataset_id="ds-1", training_job_id="job-1")
    }
    requests_mock.post(
        f"{AUDITS}/a1/claims",
        json={
            "results": [
                {"kind": "dataset", "id": "ds-1", "result": "refused", "code": "in_use_elsewhere"},
                {
                    "kind": "training_job",
                    "id": "job-1",
                    "result": "refused",
                    "code": "not_claimable",
                },
                {"kind": "project", "id": "proj-1", "result": "claimed", "code": "claimed"},
            ]
        },
    )

    claim_recorded(_client(), state)

    assert state.kept_ids == ["ds-1"]
    assert state.unclaimed_ids == ["job-1"]
    assert state.claim_pending is False


def test_a_claim_that_fails_whole_through_the_real_client_is_a_claim_error(
    requests_mock: RequestsMocker,
) -> None:
    state = AuditState(project_id="proj-1", audit_id="a1", claim_pending=True)
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: StepState(dataset_id="ds-1")}
    requests_mock.post(f"{AUDITS}/a1/claims", json={"detail": "boom"}, status_code=500)

    with pytest.raises(ClaimError):
        claim_recorded(_client(), state)
    assert state.claim_pending is True


def test_the_client_identity_is_a_digest_of_host_and_key_and_never_either() -> None:
    a, b = DagnamClient(API, "dk-a"), DagnamClient(API, "dk-b")
    assert a.identity == DagnamClient(API + "/", "dk-a").identity
    assert a.identity != b.identity != DagnamClient("https://other", "dk-b").identity
    assert "dk-a" not in a.identity
    assert "api.test" not in a.identity


@pytest.mark.parametrize(
    "answer", [{"text": "<html>proxy</html>"}, {"json": ["not", "a", "project"]}]
)
def test_a_project_read_answered_with_a_non_project_raises_the_error_the_adoption_names(
    requests_mock: RequestsMocker, answer: dict[str, Any]
) -> None:
    """The real client's own reaction to a 200 that is not a project, which the adoption catches."""
    requests_mock.get(f"{API}/v2/projects/proj-1", **answer)
    with pytest.raises(ResponseError):
        _client().get_project("proj-1")
