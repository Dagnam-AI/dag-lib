"""Serving steps: the proven deployment shape, the key in the secret store, the replay and score."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

from dagnam_contracts.prompts import parse_chat_prompt, render_chat_prompt
import pytest
from tests.audit._chat import Clock
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import APIError, DeploymentNotFoundError
from dagnam._core.exceptions_platform import DeploymentKeyError
from dagnam.audit.candidates import SFT_SMALL, CandidateKind
from dagnam.audit.claims import ClaimError
from dagnam.audit.cleanup_walk import unclaimed
from dagnam.audit.secrets import SECRETS_FILE
from dagnam.audit.state import AuditState, StepState, load_state
from dagnam.audit.steps import StepContext
from dagnam.audit.steps_serve import (
    _revision_status,
    create_deployment,
    create_revision,
    holdout,
    wait_active,
)


def _trained(kind: CandidateKind = CandidateKind.HEAD_TUNE) -> AuditState:
    state = AuditState(project_id="proj-1")
    state.workloads["w1" if kind is CandidateKind.HEAD_TUNE else "w2"] = {
        kind: StepState(training_job_id="job-1", run_status="completed", model_version_id="mv-1")
    }
    return state


def _served(state: AuditState, ctx: StepContext) -> AuditState:
    for step in (create_deployment, create_revision, wait_active):
        state = step(state, ctx)
    return state


def test_parse_chat_prompt_inverts_the_contract_rendering() -> None:
    turns = [{"role": "user", "content": "hi\nthere\n"}, {"role": "tool", "content": "42"}]
    rendered = render_chat_prompt(turns, system="Be terse")
    parsed = parse_chat_prompt(rendered)
    assert parsed == [{"role": "system", "content": "Be terse"}, *turns]
    assert render_chat_prompt(parsed[1:], system=parsed[0]["content"]) == rendered
    assert parse_chat_prompt("") == []
    assert parse_chat_prompt("tail of a cut turn\n<|user|>\nnext\n") == [
        {"role": "user", "content": "tail of a cut turn"},
        {"role": "user", "content": "next"},
    ]
    assert parse_chat_prompt("no markers at all") == [
        {"role": "user", "content": "no markers at all"}
    ]


def test_holdout_rows_for_both_formats(make_ctx: Callable[..., StepContext]) -> None:
    labels = holdout(make_ctx())
    assert len(labels) == 4
    assert labels[0] == (
        [
            {"role": "system", "content": "Classify the ticket"},
            {"role": "user", "content": "ticket 16"},
        ],
        "b",
    )
    chats = holdout(make_ctx(workload_id="w2", spec=SFT_SMALL))
    assert chats[1][0] == [
        {"role": "system", "content": "Extract"},
        {"role": "user", "content": "order 17"},
    ]
    assert json.loads(chats[1][1]) == {"order_id": "17", "product": "x"}


def test_create_deployment_deploys_the_pushed_version_once_and_stores_the_key(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, audit_dir: Path
) -> None:
    ctx = make_ctx()
    state = create_deployment(_trained(), ctx)
    step = ctx.step(state)
    assert platform.deployments == [
        {
            "model_version_id": "mv-1",
            "name": "audit-w1-head_tune",
            "project_id": "proj-1",
            "key": "audit-proj-1-w1/head_tune-mv-1",
        }
    ]
    assert (step.deployment_id, step.key_ref) == ("dep-1", "w1/head_tune")
    assert json.loads((audit_dir / SECRETS_FILE).read_text()) == {"w1/head_tune": "dk-secret"}
    assert "dk-secret" not in json.dumps(state.to_json())
    create_deployment(state, ctx)
    assert platform.call_log == ["deploy_model_version"]


def test_a_published_audits_endpoint_is_claimed_right_after_the_create(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    ctx = make_ctx()
    state = _trained()
    state.audit_id = "audit-1"
    create_deployment(state, ctx)
    assert platform.call_log == ["deploy_model_version", "claim_audit_resources"]
    assert {"kind": "deployment", "id": "dep-1"} in platform.claims[-1][1]
    assert state.claim_pending is False


def test_a_claim_that_fails_stays_pending_with_the_deployment_recorded(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.publish_errors["claim_audit_resources"] = [APIError(500, "boom")]
    ctx = make_ctx()
    state = _trained()
    state.audit_id = "audit-1"
    with pytest.raises(ClaimError):
        create_deployment(state, ctx)
    assert (ctx.step(state).deployment_id, state.claim_pending) == ("dep-1", True)


def test_an_endpoint_whose_key_could_not_be_reissued_is_still_claimed(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lost_key(*_args: object, **_kwargs: object) -> None:
        raise DeploymentKeyError("dep-9", APIError(503, "busy"))

    monkeypatch.setattr(platform, "deploy_model_version", lost_key)
    state = _trained()
    state.audit_id = "audit-1"
    with pytest.raises(DeploymentKeyError):
        create_deployment(state, make_ctx())
    assert {"kind": "deployment", "id": "dep-9"} in platform.claims[-1][1]
    ctx = make_ctx()
    assert ctx.step(load_state(ctx.audit_dir)).deployment_id == "dep-9"


def test_a_lost_key_is_rotated_on_the_endpoint_that_exists_never_created_again(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    ctx = make_ctx()
    state = _trained()
    ctx.step(state).deployment_id = "dep-9"

    create_deployment(state, ctx)

    assert platform.call_log == ["rotate_deployment_key"]
    assert (ctx.step(state).deployment_id, ctx.step(state).key_ref) == ("dep-9", "w1/head_tune")


def test_a_lost_key_of_an_endpoint_that_is_gone_ends_the_candidate(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(_deployment_id: str) -> None:
        raise DeploymentNotFoundError("dep-9")

    monkeypatch.setattr(platform, "rotate_deployment_key", gone)
    ctx = make_ctx()
    state = _trained()
    ctx.step(state).deployment_id = "dep-9"

    create_deployment(state, ctx)

    assert str(ctx.step(state).error).startswith("deploy_failed:")
    assert platform.deployments == []


def test_an_interrupted_claim_leaves_the_endpoint_on_disk(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(*_args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(platform, "claim_audit_resources", interrupt)
    ctx = make_ctx()
    state = _trained()
    state.audit_id = "audit-1"

    with pytest.raises(KeyboardInterrupt):
        create_deployment(state, ctx)

    saved = load_state(ctx.audit_dir)
    assert (ctx.step(saved).deployment_id, saved.claim_pending) == ("dep-1", True)


def test_create_deployment_without_a_key_leaves_no_key_ref(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.deployment_key = None
    ctx = make_ctx()
    assert ctx.step(create_deployment(_trained(), ctx)).key_ref is None


def test_create_revision_only_marks_the_deployments_own_revision_as_rolling_out(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    ctx = make_ctx()
    state = create_revision(create_deployment(_trained(), ctx), ctx)
    assert ctx.step(state).deploy_status == "deploying"
    create_revision(state, ctx)
    assert platform.call_log == ["deploy_model_version"]


def test_revision_status_reads_the_newest_revision(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx()
    listings = iter(
        [
            {"items": []},
            {"items": ["junk"]},
            {"items": [{"id": "r"}]},
            {"items": [{"id": "r", "status": "failed", "failure_reason": "no gpu"}]},
            {"items": [{"id": "r", "is_active": True}]},
        ]
    )
    monkeypatch.setattr(platform, "get_deployment_revisions", lambda deployment_id: next(listings))
    assert _revision_status(ctx, "d") == {"status": "deploying"}
    assert _revision_status(ctx, "d") == {"status": "deploying"}
    assert _revision_status(ctx, "d") == {"status": "deploying", "error_message": None}
    assert _revision_status(ctx, "d") == {"status": "failed", "error_message": "no gpu"}
    assert _revision_status(ctx, "d") == {"status": "running"}


def test_wait_active_reaches_running_and_then_skips(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.revision_polls = 3
    ctx = make_ctx()
    state = _served(_trained(), ctx)
    assert ctx.step(state).deploy_status == "running"
    assert platform.call_log.count("get_deployment_revisions") == 3
    wait_active(state, ctx)
    assert platform.call_log.count("get_deployment_revisions") == 3


def test_wait_active_records_a_failed_revision(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.revision_final = "failed"
    ctx = make_ctx()
    step = ctx.step(_served(_trained(), ctx))
    assert (step.deploy_status, step.error) == ("failed", "deploy_failed: no gpu")
    assert platform.paused == []


def test_wait_active_timeout_deletes_an_endpoint_that_never_served(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, clock: Clock
) -> None:
    platform.revision_final = "stuck"
    ctx = make_ctx(deploy_timeout=5.0)
    step = ctx.step(_served(_trained(), ctx))
    assert (step.deploy_status, step.error) == (
        "deleted",
        "deploy_timeout: not active after 5s; it never served and was deleted",
    )
    assert (platform.paused, platform.deleted) == ([], ["dep-1"])
    assert clock.t >= 5.0


def test_wait_active_timeout_of_a_published_audit_pauses_nothing_the_audits_cancel_does(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    """Only the platform's own cancel pauses a published audit's endpoint."""
    platform.revision_final = "stuck"
    ctx = make_ctx(deploy_timeout=5.0)
    state = _trained()
    state.audit_id = "audit-1"

    step = ctx.step(_served(state, ctx))

    assert step.deploy_status == "timeout"
    assert step.error == "deploy_timeout: not active after 5s; `dagnam audit cancel` stops it"
    assert platform.paused == []
    assert "pause_deployment" not in platform.call_log


def test_wait_active_timeout_says_an_endpoint_it_could_not_shut_may_be_billing(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_deployment_id: str) -> None:
        raise APIError(503, "down")

    platform.revision_final = "stuck"
    monkeypatch.setattr(platform, "delete_deployment", fail)
    ctx = make_ctx(deploy_timeout=5.0)
    step = ctx.step(_served(_trained(), ctx))
    assert "it may be billing" in str(step.error)


def test_an_endpoint_deleted_while_it_was_being_paused_is_recorded_deleted(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def accepted(_deployment_id: str) -> None:
        return None

    def gone(deployment_id: str) -> None:
        raise DeploymentNotFoundError(deployment_id)

    platform.revision_final = "stuck"
    monkeypatch.setattr(platform, "pause_deployment", accepted)
    monkeypatch.setattr(platform, "get_deployment", gone)
    ctx = make_ctx(deploy_timeout=5.0)

    step = ctx.step(_served(_trained(), ctx))

    assert step.deploy_status == "deleted"
    assert str(step.error).endswith("it was deleted while it was being paused")


def test_an_interrupt_at_the_keychain_leaves_the_endpoint_owed_a_claim(
    make_ctx: Callable[..., StepContext], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel then treats it as this directory's own and stops it."""
    ctx = make_ctx()
    state = _trained()
    state.audit_id = "audit-1"

    def interrupt(*_args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ctx.secrets, "store", interrupt)

    with pytest.raises(KeyboardInterrupt):
        create_deployment(state, ctx)

    saved = load_state(ctx.audit_dir)
    assert saved.claim_pending is True
    assert "dep-1" in unclaimed(saved)


def test_a_timeout_that_cannot_shut_the_endpoint_says_it_may_bill_whatever_the_refusal(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(_deployment_id: str) -> None:
        raise APIError(503, "down")

    platform.revision_final = "stuck"
    monkeypatch.setattr(platform, "pause_deployment", down)
    monkeypatch.setattr(platform, "get_deployment", down)
    ctx = make_ctx(deploy_timeout=5.0)

    step = ctx.step(_served(_trained(), ctx))

    assert str(step.error).startswith("deploy_timeout:")
    assert "may be billing: run `dagnam audit cancel" in str(step.error)


@pytest.mark.parametrize(
    ("error", "left"),
    [
        (KeyboardInterrupt(), "requested"),
        (APIError(0, "no answer"), "requested"),
        (APIError(502, "bad gateway"), "requested"),
        (APIError(422, "refused"), None),
        (APIError(409, "busy", code="idempotency_in_progress"), "requested"),
        (APIError(409, "used", code="idempotency_mismatch"), "requested"),
        (APIError(409, "taken", code="name_taken"), None),
    ],
)
def test_a_create_with_no_answer_stays_marked_as_asked_for(
    make_ctx: Callable[..., StepContext],
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    left: str | None,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(platform, "deploy_model_version", fail)
    ctx = make_ctx()
    state = _trained()

    with pytest.raises(type(error)):
        create_deployment(state, ctx)

    assert ctx.step(state).deploy_status == left


def test_a_refused_claim_of_the_new_endpoint_is_said(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.claim_answer = {"results": [{"id": "dep-1", "result": "refused", "code": "x"}]}
    said: list[str] = []
    state = _trained()
    state.audit_id = "audit-1"
    create_deployment(state, make_ctx(notice=said.append))
    assert any("could not be handed to this audit" in line for line in said)
    assert "dep-1" in state.unclaimed_ids


def test_a_timeout_whose_pause_does_not_finish_says_it_may_bill(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def accepted_only(deployment_id: str) -> dict[str, str]:
        return {"id": deployment_id}

    platform.revision_final = "stuck"
    monkeypatch.setattr(platform, "pause_deployment", accepted_only)
    ctx = make_ctx(deploy_timeout=5.0)

    step = ctx.step(_served(_trained(), ctx))

    assert "may be billing: run `dagnam audit cancel" in str(step.error)
