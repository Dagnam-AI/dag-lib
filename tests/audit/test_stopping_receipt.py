"""The stop path and what was walked before it: the stored receipt, and a halt that is no cancel."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import pytest
from tests.audit._platform import FakePlatform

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


def _stop(audit_dir: Path, state: AuditState, platform: FakePlatform) -> None:
    stop_cancelled(audit_dir, state, CANCELLED, platform, lambda _s: None)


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

    _stop(audit_dir, _state(deployment_id="dep-1", deploy_status="running"), platform)

    assert "cancel_audit" not in platform.call_log
    assert platform.paused == []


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

    stop_cancelled(audit_dir, state, CANCELLED, platform, lambda _s: None, notice=said.append)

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
    state = _state(deployment_id="dep-1", deploy_status="running")

    _stop(audit_dir, state, platform)

    step = load_state(audit_dir).workloads["w1"][CandidateKind.HEAD_TUNE]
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
