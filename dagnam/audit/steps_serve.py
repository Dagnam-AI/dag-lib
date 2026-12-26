"""Serving steps: deploy the pushed version, wait for it, replay the holdout, score.

The pushed version is deployed from the registry in one call; the platform
chooses the serving shape from the version's task contract, so a head-tuned
classifier and a chat adapter take the same path. The replay sends the
holdout's turns and lets the served bridge render them, so what the endpoint
scores is what a customer's client would get -- and the reading back is
``dagnam_contracts.prompts.parse_chat_prompt``, the inverse of the rendering
this module re-exports it beside, so a replay can never send text the
classifier was not trained on.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
import json
from pathlib import Path
from typing import Any

from dagnam_contracts.audit.verdict import UNRELIABLE_ERROR_SHARE
from dagnam_contracts.prompts import parse_chat_prompt

from dagnam._core.client.deployment_notes import create_may_stand
from dagnam._core.exceptions import (
    APIError,
    DagnamError,
    DeploymentNotFoundError,
    InsufficientCreditsError,
    LROFailedError,
    LROTimeoutError,
)
from dagnam._core.exceptions_platform import DeploymentKeyError
from dagnam._types import JsonObject
from dagnam.audit.claims import ClaimError, claim_created
from dagnam.audit.cleanup_local import DEPLOY_DELETED, DEPLOY_REQUESTED
from dagnam.audit.frontier import (
    Endpoint,
    EndpointNotStartedError,
    latency_of,
    replay_holdout,
)
from dagnam.audit.never_served import (
    asked_endpoints,
    delete_never_served,
    pause_unconfirmed,
    version_endpoints,
)
from dagnam.audit.scoring import Agreement, modal_keys, score_json, score_labels
from dagnam.audit.state import AuditState, StepState, save_state
from dagnam.audit.steps import (
    StepContext,
    answer_field,
    read_replay,
    replay_file,
    required,
    string_field,
    wait_for,
)
from dagnam.audit.steps_train import over_budget, projected_replay
from dagnam.audit.structure import StructureClass
from dagnam.audit.workspace import open_append, read_regular, write_atomic

DEPLOY_RUNNING = "running"
"""``StepState.deploy_status`` once ``wait_active`` saw the revision go live."""

type HoldoutRow = tuple[list[dict[str, str]], str]

_HOLDOUT: dict[str, Callable[[dict[str, Any]], HoldoutRow]] = {
    "labeled-example": lambda row: (parse_chat_prompt(str(row["input"])), str(row["label"])),
    "chat-messages": lambda row: (
        list(row["messages"][:-1]),
        str(row["messages"][-1]["content"]),
    ),
}
"""Row format -> (the request's messages, the teacher's answer)."""

_SCORERS: dict[StructureClass, Callable[[Sequence[str], Sequence[str]], Agreement]] = {
    StructureClass.ENUM_LABEL: score_labels,
    StructureClass.SHORT_SPAN: score_labels,
    StructureClass.JSON_OBJECT: lambda pred, truth: score_json(pred, truth, modal_keys(truth)),
}
"""Structure class -> scorer; free text has no candidates and so no scorer."""


def holdout(ctx: StepContext) -> list[HoldoutRow]:
    """The ``eval_holdout`` rows of ``dataset.jsonl`` as (messages, truth) pairs."""
    lines = read_regular(ctx.workload_dir / "dataset.jsonl").splitlines()
    rows = [json.loads(line) for line in lines]
    membership = json.loads(read_regular(ctx.workload_dir / "split.json"))
    build = _HOLDOUT[str(ctx.meta()["stats"]["format_key"])]
    return [build(rows[int(i)]) for i in membership["member_row_indices"]["eval_holdout"]]


def create_deployment(state: AuditState, ctx: StepContext) -> AuditState:
    """Deploy the pushed version and put the one-time key in the secret store.

    Done once ``deployment_id`` is set with its key, or the rollout has a status. An id alone is
    an endpoint whose key never reached this machine: its key is rotated, and nothing is created
    (the create's idempotency key is kept for a day only). The idempotency key names the project,
    candidate and version, so a run that lost the answer replays it instead of
    deploying twice; a deployment deleted since is not replayed, so the run deploys again. The
    route takes no audit id, so a published audit claims the
    deployment right away (:func:`~dagnam.audit.claims.claim_created`).

    A create that got no answer leaves its mark, and a rerun first looks for what it made
    (:func:`_made_earlier`): the platform forgets the key after a day. While the mark stands,
    no refusal removes it.
    """
    step = ctx.step(state)
    if step.deployment_id is not None:
        if step.key_ref is None and step.deploy_status is None:
            _reissue_key(state, ctx, step.deployment_id)
        return state
    version_id = required(step.model_version_id, "model_version_id")
    project_id = required(state.project_id, "project_id")
    name = f"audit-{ctx.workload_id}-{ctx.spec.kind.value}"
    unanswered = step.deploy_status == DEPLOY_REQUESTED  # an earlier run's create
    if unanswered and (found := _made_earlier(ctx, name, project_id, version_id)) is not None:
        _record(state, ctx, found)
        _reissue_key(state, ctx, found)
        return state
    step.deploy_status = DEPLOY_REQUESTED
    save_state(ctx.audit_dir, state)
    try:
        created = ctx.client.deploy_model_version(
            version_id,
            name=name,
            project_id=project_id,
            idempotency_key=f"audit-{project_id}-{ctx.label}-{version_id}",
        )
    except DeploymentKeyError as exc:
        # The endpoint exists though this run has no key for it: record it and hand it to the
        # audit now, so cancel and delete find it even if no rerun ever does.
        step.deployment_id = exc.deployment_id
        step.deploy_status = None
        with suppress(ClaimError):
            claim_created(ctx.client, state, ctx.audit_dir, ctx.sleep, ctx.notice)
        raise
    except DagnamError as exc:
        # A refusal says that this send made nothing, so it clears the mark only when no
        # earlier one is open. No answer, a server error, a request still in progress and a
        # key another body already used clear nothing.
        if not (
            unanswered
            or exc.after_unanswered
            or (
                isinstance(exc, APIError)
                and (create_may_stand(exc) or exc.code == "idempotency_mismatch")
            )
        ):
            step.deploy_status = None
        raise
    _record(state, ctx, answer_field(created, "id", "the deployment create"))
    _keep_key(state, ctx, created)
    return state


def _record(state: AuditState, ctx: StepContext, deployment_id: str) -> None:
    """The endpoint's id on disk, and owed a claim, before the keychain, which may stop to ask."""
    step = ctx.step(state)
    step.deployment_id = deployment_id
    step.deploy_status = None
    state.claim_pending = state.claim_pending or state.audit_id is not None
    save_state(ctx.audit_dir, state)


def _made_earlier(ctx: StepContext, name: str, project_id: str, version_id: str) -> str | None:
    """The id of the endpoint an unanswered create made, found by everything it was asked with.

    Nothing under that name while an endpoint of the project serves the version: it may be that
    one, renamed, so the run stops instead of making a second. It is not taken: it may be the
    user's own.
    """
    found = asked_endpoints(ctx.client, name, project_id, version_id)
    if len(found) > 1:
        raise DagnamError(
            f"{len(found)} endpoints named {name} serve this version ({', '.join(found)}): delete"
            " all but one with `dagnam deployments delete <id>`, then run `dagnam audit run` again"
        )
    if found:
        return found[0]
    if others := version_endpoints(ctx.client, project_id, version_id):
        raise DagnamError(
            f"no endpoint is named {name}, but this version is already served by"
            f" {', '.join(others)}, so no other is made: delete it with `dagnam deployments delete"
            f" <id>`, or if it is the one this audit made, name it {name} again, then run"
            " `dagnam audit run` again"
        )
    return None


def _reissue_key(state: AuditState, ctx: StepContext, deployment_id: str) -> None:
    """A new key for an endpoint whose first one was lost; an endpoint that is gone ends the candidate."""
    try:
        issued = ctx.client.rotate_deployment_key(deployment_id)
    except DeploymentNotFoundError:
        ctx.step(state).error = f"deploy_failed: endpoint {deployment_id} no longer exists"
        return
    _keep_key(state, ctx, issued)


def _keep_key(state: AuditState, ctx: StepContext, answer: JsonObject) -> None:
    """Store the one-time key, then hand the endpoint to a published audit."""
    key = string_field(answer, "api_key")
    if key is not None:
        ctx.secrets.store(ctx.label, key)
        ctx.step(state).key_ref = ctx.label
    claim_created(ctx.client, state, ctx.audit_dir, ctx.sleep, ctx.notice)


def create_revision(state: AuditState, ctx: StepContext) -> AuditState:
    """Mark the revision the deployment was created with as rolling out."""
    step = ctx.step(state)
    if step.deploy_status is None:
        step.deploy_status = "deploying"
    return state


def _revision_status(ctx: StepContext, deployment_id: str) -> JsonObject:
    """The newest revision (the one this audit created) as a pollable payload."""
    revisions = ctx.client.get_deployment_revisions(deployment_id).get("items")
    newest = revisions[0] if isinstance(revisions, list) and revisions else None
    if not isinstance(newest, dict):
        return {"status": "deploying"}
    if newest.get("is_active"):
        return {"status": DEPLOY_RUNNING}
    status = string_field(newest, "status") or "deploying"
    return {"status": status, "error_message": string_field(newest, "failure_reason")}


def wait_active(state: AuditState, ctx: StepContext) -> AuditState:
    """Wait for the revision to go active; a failure or timeout is recorded (an unpublished audit's endpoint is paused or deleted).

    A candidate that already scored waits for nothing: it was deployed,
    replayed and scored on an earlier run, and ``dagnam audit cancel`` may
    since have paused that endpoint. This is the one step whose "already done"
    guard is not implied by its own key -- a paused deployment is not
    ``running`` -- so without this a resumed run would wake a live endpoint
    back up to re-reach a number the state already holds.
    """
    step = ctx.step(state)
    if step.deploy_status == DEPLOY_RUNNING or step.scored:
        return state
    deployment_id = required(step.deployment_id, "deployment_id")
    try:
        wait_for(
            ctx,
            lambda: _revision_status(ctx, deployment_id),
            success={DEPLOY_RUNNING},
            failure={"failed"},
            timeout=ctx.deploy_timeout,
            name=f"deployment {deployment_id}",
        )
    except LROFailedError as exc:
        step.deploy_status = "failed"
        step.error = f"deploy_failed: {exc.detail or 'no reason given'}"
        return state
    except LROTimeoutError:
        step.deploy_status = "timeout"
        waited = f"deploy_timeout: not active after {ctx.deploy_timeout:.0f}s"
        if state.audit_id is not None:
            # A published audit's endpoint is paused by the audit's own cancel and nothing else.
            step.error = f"{waited}; `dagnam audit cancel` stops it"
            return state
        # The timeout is recorded either way, and says what became of the endpoint.
        step.error = f"{waited}; {_shut(ctx, step, deployment_id)}"
        return state
    step.deploy_status = DEPLOY_RUNNING
    return state


def _shut(ctx: StepContext, step: StepState, deployment_id: str) -> str:
    """Pause the endpoint, or delete one that never served; the words for the candidate's error."""
    why = "it was promoted as it was being stopped"
    for _ in range(2):  # promoted between the two reads: the pause is taken the second time
        try:
            ctx.client.pause_deployment(deployment_id)
        except DagnamError as exc:
            why = str(exc)
        else:
            try:
                unconfirmed = pause_unconfirmed(ctx.client, deployment_id, ctx.sleep)
            except DeploymentNotFoundError:
                step.deploy_status = DEPLOY_DELETED
                return "it was deleted while it was being paused"
            if unconfirmed is None:
                return "paused"
            return f"{unconfirmed}: run `dagnam audit cancel {ctx.audit_dir}`"
        try:
            if delete_never_served(ctx.client, deployment_id):
                step.deploy_status = DEPLOY_DELETED
                return "it never served and was deleted"
        except DagnamError as exc:
            why = str(exc)
    return (
        f"it could not be paused or deleted ({why}): it may be billing: run `dagnam audit cancel"
        f" {ctx.audit_dir}`"
    )


def _balance(ctx: StepContext) -> int | None:
    """The account's credit balance, or ``None`` when the read fails.

    A balance the platform will not report must never turn a completed replay
    into an unscored candidate, so the cost is left unknown instead.
    """
    try:
        return ctx.client.get_credit_balance()
    except APIError:
        return None


def _replay_file(ctx: StepContext) -> Path:
    """This candidate's answers file (:func:`~dagnam.audit.steps.replay_file`)."""
    return replay_file(ctx.audit_dir, ctx.workload_id, ctx.spec.kind)


def _forget_balance(path: Path) -> None:
    """Rewrite the answers file's head with an unknown opening balance; every answer line stays."""
    head, _, answers = read_regular(path).partition("\n")
    write_atomic(path, json.dumps({**json.loads(head), "balance_before": None}) + "\n" + answers)


def replay_and_score(state: AuditState, ctx: StepContext) -> AuditState:
    """Replay the holdout, record agreement, latency and the replay's credit cost; done once ``scored``.

    Every served prediction is metered, so the replay -- not the training --
    is most of what an audit spends. It is refused outright when its
    projected cost could take the credits spent past the ceiling,
    and its cost is measured from the account balance either side of it
    rather than assumed from a rate card.

    Each answer is written to :func:`_replay_file` as it lands, beside the
    balance read before the first attempt, so an interrupted replay resumes
    with only the rows it never heard back from -- and its cost still counts
    what the interrupted attempt burned.

    A 402 mid-replay (the account ran out of credits) halts the audit on
    ``budget`` with nothing scored and no error recorded on the candidate.
    """
    step = ctx.step(state)
    if step.scored:
        return state
    key = ctx.secrets.load(step.key_ref) if step.key_ref is not None else None
    if key is None:
        step.error = "no_key: the deployment key is in neither the keyring nor the secrets file"
        return state
    rows = holdout(ctx)
    deployment_id = required(step.deployment_id, "deployment_id")
    path = _replay_file(ctx)
    earlier = read_replay(path, deployment_id)
    before, answers = (None, {}) if earlier is None else earlier
    # A row an earlier attempt never heard back from is sent again -- and so is
    # one that failed: an outage a Ctrl+C cut short must not freeze into
    # `unreliable`. What was answered is already counted as spent.
    todo = [index for index in range(len(rows)) if answers.get(index, (None, 0.0))[0] is None]
    if over_budget(state, ctx, projected_replay(len(todo)), f"{ctx.label} replay"):
        return state
    if earlier is None:
        # A file this replay cannot trust (a crash cut its head, or another
        # endpoint's) spent what nobody can say: the cost stays unknown, and
        # the budget counts it at its projection.
        before = None if path.exists() else _balance(ctx)
        head = {"deployment_id": deployment_id, "balance_before": before}
        write_atomic(path, json.dumps(head) + "\n")
    try:
        with open_append(path) as sink:
            # A crash left the last line short: the first answer goes on a line of its
            # own, or it merges with the fragment and neither parses back.
            lead = "" if read_regular(path).endswith("\n") else "\n"

            def landed(position: int, answer: str | None, ms: float) -> None:
                nonlocal lead
                index = todo[position]
                answers[index] = (answer, ms)
                sink.write(lead + json.dumps({"row": index, "answer": answer, "ms": ms}) + "\n")
                sink.flush()
                lead = ""

            replay_holdout(
                Endpoint(ctx.client.api_url, deployment_id, key),
                [{"messages": rows[index][0]} for index in todo],
                on_result=landed,
            )
    except EndpointNotStartedError:
        # Says nothing about the candidate's answers: what landed is in the file, and a
        # rerun sends the rest.
        state.halted = {
            "reason": "error",
            "detail": (
                f"the {ctx.label} endpoint did not start, so its replay stopped; run "
                "`dagnam audit run` again later to resume where it stopped"
            ),
            "next": f"{ctx.label} replay",
        }
        return state
    except InsufficientCreditsError:
        # The account ran dry, which says nothing about the candidate: the refused row and
        # the unsent ones are not in the file, so a rerun sends exactly them. The user
        # tops up before that rerun, so the opening balance no longer brackets the replay:
        # it is forgotten, the cost stays unknown and the budget counts it at its projection.
        _forget_balance(path)
        state.halted = {
            "reason": "budget",
            "detail": (
                f"the account ran out of credits during the {ctx.label} replay; nothing was "
                "lost: add credits, then run `dagnam audit run` again to resume where it stopped"
            ),
            "next": f"{ctx.label} replay",
        }
        return state
    after = _balance(ctx)
    if before is not None and after is not None:
        # Clamped: a grant landing mid-replay would otherwise read as a refund.
        step.replay_cost_credits = max(0.0, float(before - after))
    results = [answers[index] for index in range(len(rows))]
    scored = [(a, t) for (a, _), (_, t) in zip(results, rows, strict=True) if a is not None]
    agreement = _SCORERS[ctx.structure_class]([a for a, _ in scored], [t for _, t in scored])
    step.agreement = {
        **agreement.to_json(),
        "floor": ctx.floor,
        "passes_floor": agreement.ci95[0] >= ctx.floor,
    }
    latency = latency_of(results)
    step.latency = latency.to_json()
    step.scored = True
    if latency.calls == 0 or latency.errors / latency.calls > UNRELIABLE_ERROR_SHARE:
        step.error = f"unreliable: {latency.errors} of {latency.calls} replay calls failed"
    return state


__all__ = [
    "DEPLOY_REQUESTED",
    "DEPLOY_RUNNING",
    "UNRELIABLE_ERROR_SHARE",
    "HoldoutRow",
    "create_deployment",
    "create_revision",
    "holdout",
    "parse_chat_prompt",
    "replay_and_score",
    "wait_active",
]
