"""What a run does with what it started itself when a cancel or delete catches it."""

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
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.publish import CANCELLED, DELETED
from dagnam.audit.state import AuditState, StepState, load_state
from dagnam.audit.stopping import NOT_FOUND_HALT, made_ids, stop_run


def _state(
    *,
    training_job_id: str | None = None,
    deployment_id: str | None = None,
    deploy_status: str | None = None,
) -> AuditState:
    state = AuditState()
    step = StepState(
        training_job_id=training_job_id,
        deployment_id=deployment_id,
        deploy_status=deploy_status,
    )
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: step}
    return state


def _step(state: AuditState) -> StepState:
    return state.workloads["w1"][CandidateKind.HEAD_TUNE]


def _refusing(error: Exception) -> object:
    def call(_id: str) -> None:
        raise error

    return call


def test_a_running_endpoint_and_run_it_made_are_stopped_and_named(
    audit_dir: Path, platform: FakePlatform
) -> None:
    state = _state(training_job_id="job-1", deployment_id="dep-1")

    stop_run(audit_dir, state, CANCELLED, platform, set())

    assert (platform.cancelled_jobs, platform.paused) == (["job-1"], ["dep-1"])
    assert (_step(state).run_status, _step(state).deploy_status) == ("cancelled", "paused")
    halted = load_state(audit_dir).halted
    assert halted is not None
    assert halted["reason"] == CANCELLED
    assert "job-1" in str(halted["detail"])
    assert "dep-1" in str(halted["detail"])


def test_what_was_there_before_the_run_is_left_to_the_platform(
    audit_dir: Path, platform: FakePlatform
) -> None:
    state = _state(training_job_id="job-1", deployment_id="dep-1")

    stop_run(audit_dir, state, CANCELLED, platform, made_ids(state))

    assert platform.call_log == []
    assert state.halted == {"reason": CANCELLED}


def test_a_first_rollout_is_deleted_not_paused(audit_dir: Path, platform: FakePlatform) -> None:
    platform.made.add("dep-1")
    state = _state(deployment_id="dep-1")

    stop_run(audit_dir, state, CANCELLED, platform, set())

    assert (platform.deleted, platform.paused) == (["dep-1"], [])
    assert _step(state).deploy_status == "deleted"


def test_an_endpoint_that_has_served_is_never_deleted(
    audit_dir: Path, platform: FakePlatform
) -> None:
    platform.made.add("dep-1")
    state = _state(deployment_id="dep-1", deploy_status="running")

    stop_run(audit_dir, state, CANCELLED, platform, set())

    assert platform.deleted == []
    assert "deployments delete dep-1" in str((state.halted or {})["detail"])


@pytest.mark.parametrize(
    ("error", "named"),
    [(APIError(500, "boom"), True), (DeploymentNotFoundError("dep-1"), False)],
)
def test_an_endpoint_that_cannot_be_read_is_named_unless_it_is_gone(
    audit_dir: Path,
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    named: bool,
) -> None:
    monkeypatch.setattr(platform, "get_deployment", _refusing(error))

    state = stop_run(audit_dir, _state(deployment_id="dep-1"), DELETED, platform, set())

    assert state.halted is not None
    assert state.halted["reason"] == NOT_FOUND_HALT
    assert ("deployments delete dep-1" in str(state.halted["detail"])) is named


@pytest.mark.parametrize(
    ("error", "named"),
    [
        (APIError(500, "boom"), True),
        (TrainingStateError("ended", reason="job_not_cancellable"), False),
        (TrainingJobNotFoundError("job-1"), False),
    ],
)
def test_a_run_that_cannot_be_cancelled_is_named_unless_it_is_over(
    audit_dir: Path,
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    named: bool,
) -> None:
    monkeypatch.setattr(platform, "cancel_training_job", _refusing(error))

    state = stop_run(audit_dir, _state(training_job_id="job-1"), CANCELLED, platform, set())

    assert ("training cancel job-1" in str(state.halted)) is named
