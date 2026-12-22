"""Where the account's cancel or delete caught a run: what the halt says, and what it stops.

The platform's walk cannot see what was not yet the audit's when it ran: an endpoint claimed
afterwards, or a training run submitted while it finished (the platform admits one into a halted
audit). The run stops what it started itself and names it in the halt. An endpoint is paused when
it is running; one still deploying for the first time cannot be paused and is deleted, as the
platform's own cancel does.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from dagnam._core.exceptions import (
    DagnamError,
    DeploymentNotFoundError,
    TrainingJobNotFoundError,
    TrainingStateError,
)
from dagnam.audit.cleanup_kinds import JOB_ENDED, PAUSED_STATUSES
from dagnam.audit.cleanup_local import live, mark_cancelled
from dagnam.audit.never_served import FIRST_ROLLOUT_STATUSES, delete_never_served
from dagnam.audit.publish import DELETED
from dagnam.audit.state import AuditState, StepState, save_state
from dagnam.audit.steps import PlatformClient

NOT_FOUND_HALT = "audit_not_found"
"""``halted`` when the platform answers 404 for the audit: this key cannot see it. NOT the deleted
state, which only the platform's own completed delete writes."""
_OFF = (*PAUSED_STATUSES, "failed")

type Outcome = tuple[str | None, str | None]
"""``("stopped" | "gone" | None, the sentence for the halt | None)``."""


def made_ids(state: AuditState) -> set[str]:
    """Every run and endpoint id the state records."""
    steps = state.all_steps()
    return {i for s in steps for i in (s.training_job_id, s.deployment_id) if i is not None}


def _stop_job(client: PlatformClient, job_id: str) -> Outcome:
    try:
        client.cancel_training_job(job_id)
    except TrainingJobNotFoundError:
        return "gone", None
    except DagnamError as exc:
        if isinstance(exc, TrainingStateError) and exc.reason == JOB_ENDED:
            return None, None
        return None, (
            f"training run {job_id}, started by this run, could not be cancelled ({exc}): it may"
            f" be charging, so run `dagnam training cancel {job_id}`"
        )
    return "stopped", f"training run {job_id}, started by this run, was cancelled"


def _stop_endpoint(client: PlatformClient, deployment_id: str, step: StepState) -> Outcome:
    named = f"endpoint {deployment_id}, made by this run,"
    by_hand = f"check it and run `dagnam deployments delete {deployment_id}`"
    try:
        status = client.get_deployment(deployment_id).get("status")
        if status in _OFF:
            return "stopped", None
        if status not in FIRST_ROLLOUT_STATUSES:
            client.pause_deployment(deployment_id)
            return "stopped", f"{named} was asked to pause"
        # One that has served is the owner's to delete.
        if step.deploy_status == "running" or not delete_never_served(client, deployment_id):
            return None, f"{named} is redeploying and was left: {by_hand}"
    except DeploymentNotFoundError:
        return "gone", None
    except DagnamError as exc:
        return None, f"{named} could not be stopped ({exc}): it may be billing, so {by_hand}"
    return "gone", f"{named} never served and was deleted"


def stop_run(
    audit_dir: Path,
    state: AuditState,
    reason: str,
    client: PlatformClient,
    had: Collection[str],
) -> AuditState:
    """Stop what this run started and record the halt: nothing more is run or published.

    ``had`` is :func:`made_ids` as the run found the state: those are the platform's walk's.
    """
    stopped: set[str] = set()
    gone: set[str] = set()
    said: list[str] = []
    if reason == DELETED:
        reason = NOT_FOUND_HALT
        said.append(
            "the platform has no audit with this id for this key: deleted in your account, or the"
            " key belongs to another account"
        )
    for step in state.all_steps():
        for kind, made in live(step):
            if made in had or made in state.kept_ids:
                continue
            if kind == "training_job":
                outcome, sentence = _stop_job(client, made)
            else:
                outcome, sentence = _stop_endpoint(client, made, step)
            if outcome is not None:
                (stopped if outcome == "stopped" else gone).add(made)
            if sentence is not None:
                said.append(sentence)
    if stopped or gone:
        mark_cancelled(state, stopped, gone)
    state.halted = {"reason": reason, **({"detail": "; ".join(said)} if said else {})}
    save_state(audit_dir, state)
    return state


__all__ = ["NOT_FOUND_HALT", "made_ids", "stop_run"]
