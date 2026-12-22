"""The one way out of an audit run: every return, raise and interrupt passes :func:`guarded`.

A run the account cancelled, or whose audit is gone, stops what the platform's own cancel did not
cover: it asks that cancel again (for a gone audit, reads the stored receipt) and acts only on ids
the receipt has no row for, or says ``not_created_here`` of an id the audit never claimed. With no
receipt it touches and marks nothing. Whatever may be left running is named, with the command that
stops it. A run that ends any other way stops nothing (it can be resumed) and names what is live.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dagnam_contracts.audit import CANCELLED_SCHEMA

from dagnam._core.exceptions import (
    APIError,
    DagnamError,
    DeploymentNotFoundError,
    TrainingJobNotFoundError,
    TrainingStateError,
)
from dagnam.audit.cleanup import ask_platform
from dagnam.audit.cleanup_kinds import JOB_ENDED, PAUSED_STATUSES
from dagnam.audit.cleanup_local import (
    TERMINAL_RUN,
    live,
    mark_cancelled,
    receipt_rows,
    settle_cancel,
)
from dagnam.audit.cleanup_walk import unclaimed
from dagnam.audit.never_served import FIRST_ROLLOUT_STATUSES, delete_never_served
from dagnam.audit.publish import CANCELLED, DELETED, Publisher
from dagnam.audit.receipt_rows import NOT_CREATED_HERE, Verdict, decide
from dagnam.audit.state import AuditState, StepState, save_state
from dagnam.audit.steps import PlatformClient

NOT_FOUND_HALT = "audit_not_found"
"""``halted`` when the platform answers 404 for the audit: this key cannot see it. NOT the deleted
state, which only the platform's own completed delete writes."""
_OFF = (*PAUSED_STATUSES, "failed")

type Outcome = tuple[str | None, str | None]
"""``("stopped" | "gone" | None, the sentence for the halt | None)``."""


def account_ended(client: PlatformClient, audit_id: str | None) -> str | None:
    """``cancelled``/``deleted`` if the account ended the audit, read now; ``None`` if not, or unreadable."""
    if audit_id is None:
        return None
    try:
        audit = client.get_audit(audit_id)
    except APIError as exc:
        return DELETED if exc.status_code == 404 else None
    except DagnamError:
        return None
    halted = audit.get("status") == "halted" and audit.get("halted_reason") == CANCELLED
    return CANCELLED if halted else None


def _command(kind: str, made: str) -> str:
    if kind == "training_job":
        return f"training run {made} (`dagnam training cancel {made}`)"
    return f"endpoint {made} (`dagnam deployments delete {made}`)"


def still_live(state: AuditState) -> list[str]:
    """What may still be billing, each with the command that stops it."""
    found = [
        _command(kind, made)
        for step in state.all_steps()
        for kind, made in live(step)
        if made not in state.kept_ids
    ]
    # A run whose create named no job cannot be cancelled by id: it is named by its run.
    found += [
        f"training run {step.run_id} (cancel it in the web app)"
        for step in state.all_steps()
        if step.run_id and step.training_job_id is None and step.run_status not in TERMINAL_RUN
    ]
    return found


def _stop_job(client: PlatformClient, job_id: str) -> Outcome:
    try:
        client.cancel_training_job(job_id)
    except TrainingJobNotFoundError:
        return "gone", None
    except DagnamError as exc:
        if isinstance(exc, TrainingStateError) and exc.reason == JOB_ENDED:
            return None, None
        return None, f"could not cancel {_command('training_job', job_id)}: {exc}"
    return "stopped", f"training run {job_id} was cancelled"


def _stop_endpoint(client: PlatformClient, deployment_id: str, step: StepState) -> Outcome:
    by_hand = _command("deployment", deployment_id)
    try:
        status = client.get_deployment(deployment_id).get("status")
        if status in _OFF:
            return "stopped", None
        if status not in FIRST_ROLLOUT_STATUSES:
            client.pause_deployment(deployment_id)
            return "stopped", f"endpoint {deployment_id} was asked to pause"
        # One that has served is the owner's to delete.
        if step.deploy_status == "running" or not delete_never_served(client, deployment_id):
            return None, f"left, and it may be billing: {by_hand}"
    except DeploymentNotFoundError:
        return "gone", None
    except DagnamError as exc:
        return None, f"could not stop, and it may be billing: {by_hand}: {exc}"
    return "gone", f"endpoint {deployment_id} never served and was deleted"


def stop_cancelled(
    audit_dir: Path,
    state: AuditState,
    reason: str,
    client: PlatformClient,
    sleep: Callable[[float], None],
) -> None:
    """Stop what the platform's cancel does not cover, and record the halt."""
    said: list[str] = []
    receipt: Mapping[str, Any] | None = None
    if reason == DELETED:
        reason = NOT_FOUND_HALT
        said.append(
            "the platform has no audit with this id for this key: deleted in your account, or the"
            " key belongs to another account"
        )
        # The owner of a deleted audit still reads its receipt; any other key gets a 404.
        if state.audit_id is not None:
            try:
                receipt = client.get_audit_receipt(state.audit_id)
            except DagnamError as exc:
                said.append(f"its receipt could not be read ({exc})")
    elif state.audit_id is not None:
        answer = ask_platform(
            client.cancel_audit,
            state.audit_id,
            client=client,
            schema=CANCELLED_SCHEMA,
            sleep=sleep,
        )
        receipt = answer.receipt
        if receipt is None:
            said.append(f"the platform gave no cancel receipt ({answer.failure})")
    theirs: set[str] = set()
    if receipt is not None:
        rows = receipt_rows(receipt)
        settle_cancel(state, receipt)
        ours = unclaimed(state)
        theirs = {
            str(r.get("id"))
            for r in rows
            if not (r.get("code") == NOT_CREATED_HERE and str(r.get("id")) in ours)
        }
        said += [
            f"the platform could not stop {r.get('kind')} {r.get('id')}: it may be billing"
            for r in rows
            if decide(r).verdict is Verdict.LEFT and str(r.get("id")) in theirs
        ]
    stopped: set[str] = set()
    gone: set[str] = set()
    for step in state.all_steps():
        for kind, made in live(step):
            if made in state.kept_ids or made in theirs:
                continue
            if receipt is None:
                said.append(f"not checked, and it may be billing: {_command(kind, made)}")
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


@contextmanager
def guarded(
    audit_dir: Path,
    state: AuditState,
    client: PlatformClient,
    publisher: Publisher | None,
    notice: Callable[[str], None],
    sleep: Callable[[float], None],
) -> Generator[None]:
    """Run the body; however it ends, stop or name what it leaves running.

    An error under an audit the account ended is not raised: the run ends as cancelled.
    """

    def name() -> None:
        found = still_live(state)
        if not found:
            return
        said = (
            f"still live, and may be billing: {', '.join(found)}; `dagnam audit cancel {audit_dir}`"
            " stops them"
        )
        notice(said)
        halted = state.halted
        if halted and halted["reason"] in ("error", "publish_failed"):
            halted["detail"] = f"{halted.get('detail', '')}; {said}"
            save_state(audit_dir, state)

    def ended() -> str | None:
        if publisher is None:
            return None
        return publisher.stopped or account_ended(client, state.audit_id)

    try:
        try:
            yield
        except Exception:
            reason = ended()
            if reason is None:
                if publisher is not None:
                    publisher.halt("error")
                raise
            stop_cancelled(audit_dir, state, reason, client, sleep)
        else:
            reason = ended()
            if reason is not None:
                stop_cancelled(audit_dir, state, reason, client, sleep)
            elif state.halted:
                if publisher is not None:
                    publisher.halt("budget" if state.halted["reason"] == "budget" else "error")
                name()
    except BaseException:
        save_state(audit_dir, state)
        name()
        raise


__all__ = ["NOT_FOUND_HALT", "account_ended", "guarded", "still_live", "stop_cancelled"]
