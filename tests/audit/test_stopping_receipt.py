"""The stop path and what was walked before it: the stored receipt, and a halt that is no cancel."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import APIError, DagnamError, DeploymentNotFoundError
from dagnam._types import JsonObject
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.publish import CANCELLED, Publisher
from dagnam.audit.state import AuditState, StepState, load_state
from dagnam.audit.stopping import guarded, stop_cancelled


def _state(
    *,
    training_job_id: str | None = None,
    deployment_id: str | None = None,
    deploy_status: str | None = None,
) -> AuditState:
    state = AuditState(audit_id="audit-1")
    state.workloads["w1"] = {
        CandidateKind.HEAD_TUNE: StepState(
            training_job_id=training_job_id,
            deployment_id=deployment_id,
            deploy_status=deploy_status,
        )
    }
    return state


def _stop(audit_dir: Path, state: AuditState, platform: FakePlatform) -> str:
    """Stop as a run whose audit held no receipt when it started."""
    stop_cancelled(audit_dir, state, CANCELLED, platform, lambda _s: None, before={})
    return str(state.halted)


def _endpoint(audit_dir: Path) -> StepState:
    return load_state(audit_dir).workloads["w1"][CandidateKind.HEAD_TUNE]


def _walk_rows(
    *rows: JsonObject, schema: str = "dagnam.audit.cancelled/1"
) -> Callable[[str], JsonObject]:
    def read(_audit_id: str) -> JsonObject:
        return {"schema": schema, "entries": [*rows]}

    return read


def test_a_stored_delete_receipt_does_not_answer_for_a_cancel(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = _walk_rows(schema="dagnam.audit.deleted/1")
    real = platform.get_audit_receipt
    monkeypatch.setattr(
        platform,
        "get_audit_receipt",
        lambda a: stored(a) if platform.receipt is None else real(a),
    )

    _stop(audit_dir, _state(), platform)

    assert "cancel_audit" in platform.call_log


def test_an_endpoint_resumed_by_hand_is_not_paused_by_a_second_cancel(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: JsonObject = {"kind": "deployment", "id": "dep-1", "status": "stopped"}
    monkeypatch.setattr(platform, "get_audit_receipt", _walk_rows(row))

    state = _state(deployment_id="dep-1", deploy_status="running")

    said = _stop(audit_dir, state, platform)

    assert "cancel_audit" not in platform.call_log
    assert platform.paused == []
    assert (_endpoint(audit_dir).deploy_status, _endpoint(audit_dir).error) == ("running", None)
    assert "does not read paused yet, and it may be billing" in said
    assert "dagnam deployments delete dep-1" in said


def test_the_cancel_is_asked_again_for_what_the_stored_receipt_has_no_row_for(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: list[str] = []
    real = platform.get_audit_receipt
    stale: list[JsonObject] = [{"schema": "dagnam.audit.cancelled/1", "entries": []}]
    monkeypatch.setattr(
        platform, "get_audit_receipt", lambda a: stale[0] if platform.receipt is None else real(a)
    )
    state = _state(training_job_id="job-1")

    stop_cancelled(
        audit_dir, state, CANCELLED, platform, lambda _s: None, notice=said.append, before={}
    )

    assert "cancel_audit" in platform.call_log
    assert "waiting for the platform's receipt" in said[0]


def test_an_unscored_endpoint_the_first_walk_paused_is_marked_paused(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: JsonObject = {
        "kind": "deployment",
        "id": "dep-1",
        "status": "stopped",
        "code": "already_stopped",
    }
    monkeypatch.setattr(platform, "get_audit_receipt", _walk_rows(row))
    platform.paused.append("dep-1")  # by the first walk
    state = _state(deployment_id="dep-1", deploy_status="running")

    _stop(audit_dir, state, platform)

    step = _endpoint(audit_dir)
    assert "cancel_audit" not in platform.call_log
    assert step.deploy_status == "paused"
    assert step.error is not None
    assert step.error.startswith("cancelled")


@pytest.mark.parametrize("fails", [False, True])
def test_a_publish_refused_by_a_halt_that_is_no_cancel_stops_nothing(
    audit_dir: Path, platform: FakePlatform, fails: bool
) -> None:
    platform.audit_halted = True
    platform.halts.append(("audit-1", "budget"))  # halted by another copy of this run
    state = _state(training_job_id="job-1")
    publisher = Publisher(platform, state)
    publisher.stopped = CANCELLED
    said: list[str] = []
    boom = pytest.raises(RuntimeError) if fails else nullcontext()

    with boom, guarded(audit_dir, state, platform, publisher, said.append, lambda _s: None):
        if fails:
            raise RuntimeError("boom")

    assert platform.cancelled_jobs == []
    assert "dagnam training cancel job-1" in said[0]
    if not fails:
        assert state.halted is not None
        assert state.halted["reason"] == "error"


def test_a_cancel_the_halt_found_already_held_ends_as_cancelled(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It landed between the last read and the halt, which leaves it and says nothing."""
    state = _state(training_job_id="job-1")
    publisher = Publisher(platform, state)

    def landed(_reason: str) -> None:
        platform.audit_halted = True

    monkeypatch.setattr(publisher, "halt", landed)

    with guarded(audit_dir, state, platform, publisher, print, lambda _s: None):
        state.halted = {"reason": "error"}

    assert state.halted is not None
    assert state.halted["reason"] == CANCELLED


@pytest.mark.parametrize(
    "row",
    [
        {"kind": "training_job", "id": "job-1", "status": "blocked", "code": "failed"},
        {"kind": "training_job", "id": "job-1", "status": "a_status_from_the_future"},
    ],
)
def test_a_row_that_did_not_stop_it_is_no_answer_and_the_cancel_is_asked_again(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch, row: JsonObject
) -> None:
    stored = _walk_rows(row)
    real = platform.get_audit_receipt
    monkeypatch.setattr(
        platform,
        "get_audit_receipt",
        lambda a: stored(a) if platform.receipt is None else real(a),
    )

    _stop(audit_dir, _state(training_job_id="job-1"), platform)

    assert "cancel_audit" in platform.call_log


@pytest.mark.parametrize("error", [None, APIError(500, "boom"), DagnamError("offline")])
def test_an_endpoint_that_cannot_be_read_is_not_recorded_paused(
    audit_dir: Path,
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception | None,
) -> None:
    row: JsonObject = {"kind": "deployment", "id": "dep-1", "status": "stopped"}
    monkeypatch.setattr(platform, "get_audit_receipt", _walk_rows(row))
    status = Mock(side_effect=error, return_value={"status": "deploying"})
    monkeypatch.setattr(platform, "get_deployment", status)

    said = _stop(audit_dir, _state(deployment_id="dep-1", deploy_status="running"), platform)

    assert _endpoint(audit_dir).deploy_status == "running"
    assert "dagnam deployments delete dep-1" in said


def test_an_endpoint_deleted_since_the_walk_is_not_called_running(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: JsonObject = {"kind": "deployment", "id": "dep-1", "status": "stopped"}
    job: JsonObject = {"kind": "training_job", "id": "job-1", "status": "stopped"}
    monkeypatch.setattr(platform, "get_audit_receipt", _walk_rows(job, row))
    monkeypatch.setattr(
        platform, "get_deployment", Mock(side_effect=DeploymentNotFoundError("dep-1"))
    )

    state = _state(training_job_id="job-1", deployment_id="dep-1", deploy_status="running")

    said = _stop(audit_dir, state, platform)

    assert "may be billing" not in said
    assert _endpoint(audit_dir).deploy_status == "deleted"


def _run_that_meets_a_cancel(
    audit_dir: Path, platform: FakePlatform, *, applied: bool = True
) -> None:
    state = _state(deployment_id="dep-1", deploy_status="running")
    publisher = Publisher(platform, state)
    with guarded(audit_dir, state, platform, publisher, print, lambda _s: None) as resumed:
        resumed(applied)
        platform.audit_halted = True  # Cancel pressed while the run works


def test_an_earlier_cancels_receipt_is_not_taken_for_a_later_one(
    audit_dir: Path, platform: FakePlatform
) -> None:
    platform.receipt = {
        "schema": "dagnam.audit.cancelled/1",
        "entries": [{"kind": "deployment", "id": "dep-1", "status": "stopped"}],
        "walk": 0,
    }

    _run_that_meets_a_cancel(audit_dir, platform)

    assert "cancel_audit" in platform.call_log
    assert platform.paused == ["dep-1"]


@pytest.mark.parametrize("error", [APIError(503, "busy"), DagnamError("offline")])
def test_no_stored_receipt_is_trusted_when_the_first_read_fails(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    row: JsonObject = {"kind": "deployment", "id": "dep-1", "status": "stopped"}
    reads = Mock(side_effect=[error, *[_walk_rows(row)("audit-1")] * 3])
    monkeypatch.setattr(platform, "get_audit_receipt", reads)
    monkeypatch.setattr(platform, "cancel_audit", _walk_rows(row))
    asked = Mock(wraps=platform.cancel_audit)
    monkeypatch.setattr(platform, "cancel_audit", asked)

    _run_that_meets_a_cancel(audit_dir, platform)

    asked.assert_called_once()


def test_the_receipt_the_walk_writes_during_the_run_is_taken(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: JsonObject = {"kind": "deployment", "id": "dep-1", "status": "stopped"}
    reads = Mock(side_effect=[APIError(404, "none yet"), _walk_rows(row)("audit-1")])
    monkeypatch.setattr(platform, "get_audit_receipt", reads)

    _run_that_meets_a_cancel(audit_dir, platform)

    assert "cancel_audit" not in platform.call_log


def test_an_endpoint_still_pausing_is_recorded_paused_once_it_reads_so(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: JsonObject = {"kind": "deployment", "id": "dep-1", "status": "stopped"}
    monkeypatch.setattr(platform, "get_audit_receipt", _walk_rows(row))
    reads = Mock(side_effect=[{"status": "running"}, {"status": "paused"}])
    monkeypatch.setattr(platform, "get_deployment", reads)

    said = _stop(audit_dir, _state(deployment_id="dep-1", deploy_status="running"), platform)

    assert _endpoint(audit_dir).deploy_status == "paused"
    assert "may be billing" not in said


def test_no_stored_receipt_is_trusted_when_the_resume_was_not_applied(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A walk was still running: its receipt can land after anything read now."""
    row: JsonObject = {"kind": "deployment", "id": "dep-1", "status": "stopped"}
    reads = Mock(side_effect=[APIError(404, "none yet"), *[_walk_rows(row)("audit-1")] * 3])
    monkeypatch.setattr(platform, "get_audit_receipt", reads)
    asked = Mock(wraps=platform.cancel_audit)
    monkeypatch.setattr(platform, "cancel_audit", asked)

    _run_that_meets_a_cancel(audit_dir, platform, applied=False)

    asked.assert_called_once()


def test_an_interrupt_while_the_stored_receipt_is_read_still_names_what_is_live(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platform, "get_audit_receipt", Mock(side_effect=KeyboardInterrupt))
    state = _state(training_job_id="job-1")
    said: list[str] = []

    with (
        pytest.raises(KeyboardInterrupt),
        guarded(
            audit_dir, state, platform, Publisher(platform, state), said.append, lambda _s: None
        ) as resumed,
    ):
        resumed(True)

    assert "dagnam training cancel job-1" in said[0]
