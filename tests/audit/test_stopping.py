"""The one way out of a run: what is stopped, what is left, and what is named."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import (
    APIError,
    DeploymentNotFoundError,
    TrainingJobNotFoundError,
    TrainingStateError,
)
from dagnam._types import JsonObject
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.publish import CANCELLED, DELETED, Publisher
from dagnam.audit.state import AuditState, StepState, load_state
from dagnam.audit.stopping import (
    NOT_FOUND_HALT,
    account_ended,
    guarded,
    still_live,
    stop_cancelled,
)


def _state(
    *,
    training_job_id: str | None = None,
    deployment_id: str | None = None,
    deploy_status: str | None = None,
    audit_id: str | None = "audit-1",
) -> AuditState:
    state = AuditState(audit_id=audit_id)
    step = StepState(
        training_job_id=training_job_id,
        deployment_id=deployment_id,
        deploy_status=deploy_status,
    )
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: step}
    return state


def _step(state: AuditState) -> StepState:
    return state.workloads["w1"][CandidateKind.HEAD_TUNE]


def _refusing(error: BaseException) -> object:
    def call(*_args: object) -> None:
        raise error

    return call


def _stored(rows: list[JsonObject]) -> object:
    def read(_audit_id: str) -> JsonObject:
        return {"schema": "dagnam.audit.deleted/1", "entries": [*rows]}

    return read


def _stop(
    audit_dir: Path, state: AuditState, platform: FakePlatform, reason: str = CANCELLED
) -> str:
    stop_cancelled(audit_dir, state, reason, platform, lambda _s: None)
    return str(load_state(audit_dir).halted)


def test_what_the_cancel_has_no_row_for_is_stopped_here(
    audit_dir: Path, platform: FakePlatform
) -> None:
    state = _state(training_job_id="job-1", deployment_id="dep-1")

    said = _stop(audit_dir, state, platform)

    assert (platform.cancelled_jobs, platform.paused) == (["job-1"], ["dep-1"])
    assert (_step(state).run_status, _step(state).deploy_status) == ("cancelled", "paused")
    assert "job-1" in said
    assert "dep-1" in said


@pytest.mark.parametrize("first_rollout", [False, True])
def test_an_endpoint_the_owner_keeps_is_left_alone(
    audit_dir: Path, platform: FakePlatform, first_rollout: bool
) -> None:
    if first_rollout:
        platform.made.add("dep-1")
    platform.kept.add("dep-1")
    platform.claims.append(("audit-1", [{"kind": "deployment", "id": "dep-1"}]))
    state = _state(deployment_id="dep-1")

    _stop(audit_dir, state, platform)

    assert (platform.paused, platform.deleted) == ([], [])
    assert state.kept_ids == ["dep-1"]


def test_without_a_receipt_a_claimed_id_is_named_and_not_touched(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platform, "cancel_audit", _refusing(APIError(503, "down")))

    said = _stop(audit_dir, _state(deployment_id="dep-1"), platform)

    assert platform.paused == []
    assert "dagnam deployments delete dep-1" in said


def test_a_deleted_audit_stops_what_it_never_claimed(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform.made.add("dep-1")
    state = _state(deployment_id="dep-1")
    state.claim_pending = True
    monkeypatch.setattr(platform, "get_audit_receipt", _stored([]))

    said = _stop(audit_dir, state, platform, DELETED)

    assert NOT_FOUND_HALT in said
    assert platform.deleted == ["dep-1"]


def test_an_endpoint_that_has_served_is_never_deleted(
    audit_dir: Path, platform: FakePlatform
) -> None:
    platform.made.add("dep-1")
    state = _state(deployment_id="dep-1", deploy_status="running")

    said = _stop(audit_dir, state, platform)

    assert platform.deleted == []
    assert "dagnam deployments delete dep-1" in said


@pytest.mark.parametrize(
    ("method", "error", "named"),
    [
        ("get_deployment", APIError(500, "boom"), True),
        ("get_deployment", DeploymentNotFoundError("dep-1"), False),
        ("cancel_training_job", APIError(500, "boom"), True),
        ("cancel_training_job", TrainingStateError("ended", reason="job_not_cancellable"), False),
        ("cancel_training_job", TrainingJobNotFoundError("job-1"), False),
    ],
)
def test_what_cannot_be_stopped_is_named_with_its_command(
    audit_dir: Path,
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    error: Exception,
    named: bool,
) -> None:
    monkeypatch.setattr(platform, method, _refusing(error))
    state = (
        _state(deployment_id="dep-1")
        if method == "get_deployment"
        else _state(training_job_id="job-1")
    )

    said = _stop(audit_dir, state, platform)

    command = "deployments delete dep-1" if method == "get_deployment" else "training cancel job-1"
    assert (command in said) is named


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_an_error_or_interrupt_stops_nothing_and_names_what_is_live(
    audit_dir: Path, platform: FakePlatform, error: BaseException
) -> None:
    state = _state(training_job_id="job-1")
    said: list[str] = []

    with pytest.raises(type(error)):
        with guarded(audit_dir, state, platform, None, said.append, lambda _s: None):
            raise error

    assert platform.cancelled_jobs == []
    assert "dagnam training cancel job-1" in said[0]


def test_an_error_under_a_cancelled_audit_ends_as_cancelled(
    audit_dir: Path, platform: FakePlatform
) -> None:
    platform.audit_halted = True
    state = _state(training_job_id="job-1")
    publisher = Publisher(platform, state)

    with guarded(audit_dir, state, platform, publisher, print, lambda _s: None):
        raise RuntimeError("the create's answer was lost")

    assert state.halted is not None
    assert state.halted["reason"] == CANCELLED


def test_only_the_owners_cancel_counts_as_ended(
    platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def halted_on_budget(_audit_id: str) -> JsonObject:
        return {"status": "halted", "halted_reason": "budget"}

    monkeypatch.setattr(platform, "get_audit", halted_on_budget)

    assert account_ended(platform, "audit-1") is None
    assert account_ended(platform, None) is None


def _kept_and_pending() -> AuditState:
    """A kept, claimed endpoint, and a later one whose claim never got through."""
    state = _state(deployment_id="dep-1", deploy_status="running")
    state.workloads["w1"][CandidateKind.SFT_SMALL] = StepState(deployment_id="dep-2")
    state.claim_pending = True
    return state


def test_a_kept_endpoint_of_a_deleted_audit_is_left_while_an_unclaimed_one_is_stopped(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept: JsonObject = {
        "kind": "deployment",
        "id": "dep-1",
        "status": "kept",
        "code": "deployment_adopted",
    }
    platform.made.add("dep-2")
    monkeypatch.setattr(platform, "get_audit_receipt", _stored([kept]))

    _stop(audit_dir, _kept_and_pending(), platform, DELETED)

    assert (platform.paused, platform.deleted) == ([], ["dep-2"])


def test_a_cancel_with_no_answer_touches_nothing_while_a_claim_is_pending(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platform, "cancel_audit", _refusing(APIError(503, "down")))

    said = _stop(audit_dir, _kept_and_pending(), platform)

    assert (platform.paused, platform.deleted) == ([], [])
    assert "deployments delete dep-1" in said
    assert "deployments delete dep-2" in said


def test_a_not_created_here_row_of_a_claimed_id_is_left(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: JsonObject = {
        "kind": "deployment",
        "id": "dep-1",
        "status": "blocked",
        "code": "not_created_here",
    }
    monkeypatch.setattr(platform, "cancel_audit", _stored([row]))

    _stop(audit_dir, _state(deployment_id="dep-1"), platform)

    assert (platform.paused, platform.deleted) == ([], [])


def test_a_key_that_sees_nothing_marks_nothing_gone(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    for route in ("get_audit_receipt", "cancel_training_job", "get_deployment"):
        monkeypatch.setattr(platform, route, _refusing(APIError(404, "Not Found")))
    state = _state(training_job_id="job-1", deployment_id="dep-1")
    state.claim_pending = True

    said = _stop(audit_dir, state, platform, DELETED)

    step = _step(load_state(audit_dir))
    assert (step.run_status, step.deploy_status, step.error) == (None, None, None)
    assert "training cancel job-1" in said
    assert "deployments delete dep-1" in said


def test_the_halt_keeps_the_error_the_cancelled_run_raised(
    audit_dir: Path, platform: FakePlatform
) -> None:
    platform.audit_halted = True
    state = _state()

    with guarded(audit_dir, state, platform, Publisher(platform, state), print, lambda _s: None):
        raise RuntimeError("the create's answer was lost")

    assert "the run also failed: the create's answer was lost" in str(state.halted)


@pytest.mark.parametrize(
    ("row", "named"),
    [
        ({"kind": "deployment", "id": "d", "status": "blocked"}, "dagnam deployments delete d"),
        ({"kind": "training_job", "id": "j", "status": "new"}, "dagnam training cancel j"),
    ],
)
def test_a_row_the_platform_did_not_stop_is_named_with_its_command(
    audit_dir: Path,
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    row: JsonObject,
    named: str,
) -> None:
    monkeypatch.setattr(platform, "get_audit_receipt", _stored([row]))

    assert named in _stop(audit_dir, _state(), platform, DELETED)


@pytest.mark.parametrize("fails", [False, True])
def test_a_cancel_first_met_while_publishing_the_halt_ends_as_cancelled(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    state = _state(training_job_id="job-1")
    publisher = Publisher(platform, state)

    def refused(_reason: str) -> None:
        platform.audit_halted, publisher.stopped = True, CANCELLED

    monkeypatch.setattr(publisher, "halt", refused)

    with guarded(audit_dir, state, platform, publisher, print, lambda _s: None):
        if fails:
            raise RuntimeError("boom")
        state.halted = {"reason": "error"}

    assert state.halted is not None
    assert state.halted["reason"] == CANCELLED


def test_an_endpoint_asked_for_but_never_answered_is_named(
    audit_dir: Path, platform: FakePlatform
) -> None:
    state = AuditState(audit_id="audit-1")
    state.workloads["w1"] = {
        CandidateKind.HEAD_TUNE: StepState(
            deploy_status="requested", workload_id="w1", kind=CandidateKind.HEAD_TUNE
        )
    }

    said = _stop(audit_dir, state, platform)

    assert "audit-w1-head_tune" in said
    assert "dagnam deployments list" in said
    assert "audit-w1-head_tune" in still_live(state)[0]


def test_audit_cancel_is_not_said_to_stop_an_endpoint_it_holds_no_id_for(
    audit_dir: Path, platform: FakePlatform
) -> None:
    state = _state(training_job_id="job-1")
    state.workloads["w2"] = {
        CandidateKind.HEAD_TUNE: StepState(
            deploy_status="requested", workload_id="w2", kind=CandidateKind.HEAD_TUNE
        )
    }
    said: list[str] = []

    with (
        pytest.raises(KeyboardInterrupt),
        guarded(audit_dir, state, platform, None, said.append, lambda _s: None),
    ):
        raise KeyboardInterrupt

    stops, by_hand = said[0].split("stops them")
    assert "job-1" in stops
    assert "audit-w2-head_tune" not in stops
    assert "to stop by hand: endpoint audit-w2-head_tune" in by_hand


def test_a_pause_still_running_is_not_recorded_as_paused(
    audit_dir: Path, platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def accepted_only(deployment_id: str) -> dict[str, str]:
        return {"id": deployment_id}

    monkeypatch.setattr(platform, "pause_deployment", accepted_only)
    state = _state(deployment_id="dep-1")

    said = _stop(audit_dir, state, platform)

    assert _step(state).deploy_status != "paused"
    assert "may be billing" in said
    assert "dagnam deployments delete dep-1" in said


@pytest.mark.parametrize("reason", [CANCELLED, DELETED])
def test_a_run_whose_create_got_no_answer_is_named_by_the_live_runs_stop(
    audit_dir: Path, platform: FakePlatform, reason: str
) -> None:
    state = _state()
    _step(state).run_status = "requested"

    assert "create got no answer" in _stop(audit_dir, state, platform, reason)
