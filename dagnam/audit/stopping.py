"""Where the account's cancel or delete caught a run: what the halt says, and what it stops.

A cancel or delete can finish while the run is still inside a deployment create. The platform's
walk cannot see an endpoint that is not yet claimed, so the run pauses the one it just made and
names it in the halt: an endpoint left serving is billed.
"""

from __future__ import annotations

from pathlib import Path

from dagnam._core.exceptions import DagnamError, DeploymentNotFoundError
from dagnam.audit.cleanup_local import DEPLOY_PAUSED
from dagnam.audit.publish import DELETED
from dagnam.audit.state import AuditState, StepState, save_state
from dagnam.audit.steps import PlatformClient

NOT_FOUND_HALT = "audit_not_found"
"""``halted`` when the platform answers 404 for the audit: this key cannot see it. NOT the deleted
state, which only the platform's own completed delete writes."""


def _pause_made(client: PlatformClient, step: StepState) -> str | None:
    """Pause the endpoint ``step`` just made; the sentence for the halt, or ``None`` if it is gone."""
    deployment_id = step.deployment_id
    try:
        client.pause_deployment(str(deployment_id))
    except DeploymentNotFoundError:
        return None
    except DagnamError as exc:
        return (
            f"endpoint {deployment_id}, made by this run, could not be paused ({exc}): it may be"
            f" billing, so check it and run `dagnam deployments delete {deployment_id}`"
        )
    step.deploy_status = DEPLOY_PAUSED
    return f"endpoint {deployment_id}, made by this run, was asked to pause"


def stop_run(
    audit_dir: Path,
    state: AuditState,
    reason: str,
    client: PlatformClient,
    made: StepState | None = None,
) -> AuditState:
    """Record the halt: nothing more is run or published.

    ``made`` is the candidate whose endpoint was created in the step the cancel or delete caught.
    """
    halted = {"reason": reason}
    if reason == DELETED:
        halted = {
            "reason": NOT_FOUND_HALT,
            "detail": "the platform has no audit with this id for this key: deleted in your "
            "account, or the key belongs to another account",
        }
    if made is not None and made.deployment_id is not None:
        said = _pause_made(client, made)
        if said is not None:
            halted["detail"] = "; ".join(filter(None, [halted.get("detail"), said]))
    state.halted = dict(halted)
    save_state(audit_dir, state)
    return state


__all__ = ["NOT_FOUND_HALT", "stop_run"]
