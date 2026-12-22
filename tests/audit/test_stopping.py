"""What a run does with the endpoint it just made when a cancel or delete catches it."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import APIError, DeploymentNotFoundError
from dagnam.audit.publish import CANCELLED, DELETED
from dagnam.audit.state import AuditState, StepState, load_state
from dagnam.audit.stopping import NOT_FOUND_HALT, stop_run


def test_the_endpoint_just_made_is_paused_and_named(
    audit_dir: Path, platform: FakePlatform
) -> None:
    made = StepState(deployment_id="dep-1")

    stop_run(audit_dir, AuditState(), CANCELLED, platform, made)

    assert platform.paused == ["dep-1"]
    assert made.deploy_status == "paused"
    halted = load_state(audit_dir).halted
    assert halted is not None
    assert halted["reason"] == CANCELLED
    assert "dep-1" in str(halted["detail"])


def test_without_a_new_endpoint_only_the_reason_is_recorded(
    audit_dir: Path, platform: FakePlatform
) -> None:
    assert stop_run(audit_dir, AuditState(), CANCELLED, platform).halted == {"reason": CANCELLED}
    assert platform.paused == []


@pytest.mark.parametrize(
    ("error", "named"),
    [(APIError(409, "not running"), True), (DeploymentNotFoundError("dep-1"), False)],
)
def test_a_pause_that_fails_names_the_endpoint_unless_it_is_gone(
    audit_dir: Path,
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    named: bool,
) -> None:
    def refuse(_deployment_id: str) -> None:
        raise error

    monkeypatch.setattr(platform, "pause_deployment", refuse)

    state = stop_run(audit_dir, AuditState(), DELETED, platform, StepState(deployment_id="dep-1"))

    assert state.halted is not None
    assert state.halted["reason"] == NOT_FOUND_HALT
    assert ("deployments delete dep-1" in str(state.halted["detail"])) is named
