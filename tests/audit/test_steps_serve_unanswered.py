"""A rerun over a create that got no answer: found by name, and no refusal forgets it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from tests.audit._platform import FakePlatform
from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    APIError,
    AuthError,
    DagnamError,
    DeploymentNotFoundError,
    QuotaExceededError,
)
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
    # The found id is on disk before the key is rotated; the run loop saves the rest.
    saved = load_state(ctx.audit_dir).workloads["w1"][CandidateKind.HEAD_TUNE]
    assert (saved.deployment_id, saved.deploy_status) == ("dep-lost", None)


@pytest.mark.parametrize(
    "row",
    [
        _row(model_version_id="mv-retired"),  # a forced rescan's lost create has the same name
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


def test_a_renamed_endpoint_of_the_version_stops_the_run_and_nothing_is_created(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.listed = [_row(name="my-classifier")]
    ctx = make_ctx()
    state = _state()

    with pytest.raises(DagnamError, match="already served by dep-lost"):
        create_deployment(state, ctx)

    assert ctx.step(state).deploy_status == "requested"
    assert ctx.step(state).deployment_id is None
    assert platform.deployments == []
    assert "rotate_deployment_key" not in platform.call_log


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


# The tests above set the flag by hand on a fake's error, which passed while the real client
# dropped it. These go through the real client, over a stubbed transport.

API = "https://api.test"
CREATE = f"{API}/v2/deployments/from-model-version"


def _real_ctx(make_ctx: Callable[..., StepContext]) -> StepContext:
    client = DagnamClient(API, "dk_test")
    client._sleep = lambda _seconds: None
    return make_ctx(client=client)


def _marker_after(ctx: StepContext, raised: type[DagnamError]) -> tuple[str | None, DagnamError]:
    """The marker on disk once a first run's create ended in ``raised``."""
    with pytest.raises(raised) as caught:
        create_deployment(_state(deploy_status=None), ctx)
    saved = load_state(ctx.audit_dir).workloads["w1"][CandidateKind.HEAD_TUNE]
    return saved.deploy_status, caught.value


@pytest.mark.parametrize(
    "refused",
    [
        {"status_code": 429, "json": {"detail": "slow down"}},
        {"status_code": 403, "json": {"code": "email_not_verified"}},
    ],
    ids=["429", "403"],
)
def test_a_refused_retry_of_an_unanswered_send_keeps_the_marker_through_the_real_client(
    make_ctx: Callable[..., StepContext],
    requests_mock: RequestsMocker,
    refused: dict[str, Any],
) -> None:
    # The first send made the endpoint and answered 503; every retry is refused.
    requests_mock.post(CREATE, [{"status_code": 503}, refused])

    marker, error = _marker_after(_real_ctx(make_ctx), APIError)

    assert marker == "requested"
    assert "may have been created" in str(error)


@pytest.mark.parametrize(("refusal", "raised"), [(401, AuthError), (404, DeploymentNotFoundError)])
def test_a_refused_read_of_a_replayed_create_keeps_the_marker(
    make_ctx: Callable[..., StepContext],
    requests_mock: RequestsMocker,
    refusal: int,
    raised: type[DagnamError],
) -> None:
    replayed: dict[str, Any] = {
        "Idempotency-Replayed": "true",
        "Location": "/v2/deployments/dep-1",
    }
    requests_mock.post(CREATE, status_code=201, headers=replayed, json={})
    requests_mock.get(
        f"{API}/v2/deployments/dep-1",
        status_code=refusal,
        headers={"Content-Type": "application/problem+json"},
        json={"detail": "no"},
    )

    marker, _error = _marker_after(_real_ctx(make_ctx), raised)

    assert marker == "requested"
