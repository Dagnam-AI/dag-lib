"""A rerun over a create that got no answer: found by name, and no refusal forgets it."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import APIError, DagnamError, QuotaExceededError
from dagnam._types import JsonObject
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.state import AuditState, StepState, load_state
from dagnam.audit.steps import StepContext
from dagnam.audit.steps_serve import create_deployment

NAME = "audit-w1-head_tune"


def _state(deploy_status: str | None = "requested") -> AuditState:
    state = AuditState(project_id="proj-1")
    state.workloads["w1"] = {
        CandidateKind.HEAD_TUNE: StepState(
            training_job_id="job-1",
            run_status="completed",
            model_version_id="mv-1",
            deploy_status=deploy_status,
        )
    }
    return state


def _row(deployment_id: str = "dep-lost", **changed: str) -> JsonObject:
    row: JsonObject = {
        "id": deployment_id,
        "name": NAME,
        "project_id": "proj-1",
        "model_version_id": "mv-1",
    }
    row.update(changed)
    return row


def _refusing(platform: FakePlatform, monkeypatch: pytest.MonkeyPatch, error: DagnamError) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(platform, "deploy_model_version", refuse)


def test_the_endpoint_an_unanswered_create_made_is_taken_and_nothing_is_created(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.listed = [_row()]
    ctx = make_ctx()

    state = create_deployment(_state(), ctx)

    step = ctx.step(state)
    assert (step.deployment_id, step.deploy_status, step.key_ref) == ("dep-lost", None, ctx.label)
    assert platform.deployments == []
    assert "rotate_deployment_key" in platform.call_log
    assert load_state(ctx.audit_dir).workloads["w1"][CandidateKind.HEAD_TUNE] == step


@pytest.mark.parametrize(
    "row",
    [
        _row(model_version_id="mv-retired"),  # a forced rescan's lost create has the same name
        _row(name=f"{NAME}-copy"),
        _row(project_id="proj-other"),
    ],
)
def test_an_endpoint_that_is_not_the_one_asked_for_is_not_taken(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, row: JsonObject
) -> None:
    platform.listed = [row]
    ctx = make_ctx()

    state = create_deployment(_state(), ctx)

    assert ctx.step(state).deployment_id == "dep-1"
    assert len(platform.deployments) == 1


def test_two_endpoints_of_one_create_stop_the_run_with_the_marker_kept(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.listed = [_row("dep-a"), _row("dep-b")]
    ctx = make_ctx()
    state = _state()

    with pytest.raises(DagnamError, match="dep-a, dep-b"):
        create_deployment(state, ctx)

    assert ctx.step(state).deploy_status == "requested"
    assert platform.deployments == []


@pytest.mark.parametrize(
    "error", [APIError(403, "forbidden"), QuotaExceededError("deployments.count")]
)
def test_a_refused_rerun_keeps_the_marker_of_the_unanswered_create(
    make_ctx: Callable[..., StepContext],
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    error: DagnamError,
) -> None:
    _refusing(platform, monkeypatch, error)
    ctx = make_ctx()
    state = _state()

    with pytest.raises(type(error)):
        create_deployment(state, ctx)

    assert ctx.step(state).deploy_status == "requested"


def test_a_listing_that_fails_keeps_the_marker_and_creates_nothing(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(**_kwargs: object) -> None:
        raise APIError(503, "down")

    monkeypatch.setattr(platform, "list_deployments", down)
    ctx = make_ctx()
    state = _state()

    with pytest.raises(APIError):
        create_deployment(state, ctx)

    assert ctx.step(state).deploy_status == "requested"
    assert platform.deployments == []


def test_a_listing_with_no_items_is_not_read_as_nothing_there(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platform, "list_deployments", lambda **_kwargs: {})
    ctx = make_ctx()

    with pytest.raises(DagnamError, match="list"):
        create_deployment(_state(), ctx)

    assert platform.deployments == []


@pytest.mark.parametrize(
    "error", [APIError(422, "refused"), QuotaExceededError("deployments.count")]
)
def test_a_refusal_after_an_unanswered_send_of_the_same_call_keeps_the_marker(
    make_ctx: Callable[..., StepContext],
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    error: DagnamError,
) -> None:
    error.after_unanswered = True
    _refusing(platform, monkeypatch, error)
    ctx = make_ctx()
    state = _state(deploy_status=None)

    with pytest.raises(type(error)):
        create_deployment(state, ctx)

    assert ctx.step(state).deploy_status == "requested"
