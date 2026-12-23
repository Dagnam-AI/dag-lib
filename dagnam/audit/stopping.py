"""The one way out of an audit run: every return, raise and interrupt passes :func:`guarded`.

A run the account cancelled, or whose audit is gone, stops what the platform's own cancel did not
cover: it asks that cancel again (for a gone audit, reads the stored receipt) and acts only on ids
the receipt has no row for, or says ``not_created_here`` of an id the audit never claimed. With no
receipt it touches and marks nothing. Whatever may be left running is named, with the command that
stops it. A run that fails, is interrupted or halts stops nothing (it can be resumed) and names
what is live; a clean finish leaves its endpoints serving and says nothing.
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
from dagnam.audit.cleanup_kinds import JOB_ENDED
from dagnam.audit.cleanup_local import (
    TERMINAL_RUN,
    find_command,
    live,
    mark_cancelled,
    receipt_rows,
    settle_cancel,
    unconfirmed,
)
from dagnam.audit.cleanup_walk import unclaimed
from dagnam.audit.lost_run import is_lost
from dagnam.audit.never_served import (
    FIRST_ROLLOUT_STATUSES,
    OFF_STATUSES,
    delete_never_served,
    pause_unconfirmed,
)
from dagnam.audit.publish import CANCELLED, DELETED, Publisher
from dagnam.audit.receipt_rows import NOT_CREATED_HERE, Verdict, decide
from dagnam.audit.state import AuditState, StepState, save_state
from dagnam.audit.steps import PlatformClient, required

NOT_FOUND_HALT = "audit_not_found"
"""``halted`` when the platform answers 404 for the audit: this key cannot see it. NOT the deleted
state, which only the platform's own completed delete writes."""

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


def _named(kind: str, made: str) -> str:
    """A receipt row's resource, with the command that stops it when there is one."""
    return _command(kind, made) if kind in ("training_job", "deployment") else f"{kind} {made}"


def _unconfirmed(state: AuditState) -> list[str]:
    """Each :func:`~dagnam.audit.cleanup_local.unconfirmed` endpoint, with how to stop it by hand."""
    return [
        f"endpoint {name}, if its create reached the platform (check `dagnam whoami`, find it with"
        f" `{find_command(state, name)}`, then `dagnam deployments delete <its id>` for the one"
        f" whose model_version_id is {version_id})"
        for name, version_id in unconfirmed(state)
    ]


def _stoppable(state: AuditState) -> list[str]:
    """What ``dagnam audit cancel`` can stop: live ids this directory holds."""
    return [
        _command(kind, made)
        for step in state.all_steps()
        for kind, made in live(step)
        if made not in state.kept_ids
    ]


def _lost_runs(state: AuditState) -> list[str]:
    """Each run whose create got no answer: it has no id here to stop it by."""
    return [
        "a training run whose create got no answer, if it reached the platform (`dagnam audit"
        " cancel` stops it if it carries this audit's id, and names any other)"
        for step in state.all_steps()
        if is_lost(step)
    ]


def _by_hand(state: AuditState) -> list[str]:
    """What may be billing under no id: a run with no job, an endpoint whose create got no answer."""
    # A run whose create named no job cannot be cancelled by id: it is named by its run.
    runs = [
        f"training run {step.run_id} (cancel it in the web app)"
        for step in state.all_steps()
        if step.run_id and step.training_job_id is None and step.run_status not in TERMINAL_RUN
    ]
    return runs + _lost_runs(state) + _unconfirmed(state)


def still_live(state: AuditState) -> list[str]:
    """What may still be billing, each with the command that stops it."""
    return _stoppable(state) + _by_hand(state)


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


def _stop_endpoint(
    client: PlatformClient,
    deployment_id: str,
    step: StepState,
    sleep: Callable[[float], None],
) -> Outcome:
    by_hand = _command("deployment", deployment_id)
    try:
        status = client.get_deployment(deployment_id).get("status")
        if status in OFF_STATUSES:
            return "stopped", None
        if status not in FIRST_ROLLOUT_STATUSES:
            client.pause_deployment(deployment_id)
            if why := pause_unconfirmed(client, deployment_id, sleep):
                return None, f"{why}: {by_hand}"
            return "stopped", f"endpoint {deployment_id} was paused"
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
    error: Exception | None = None,
) -> None:
    """Stop what the platform's cancel does not cover, and record the halt with ``error``'s text."""
    # Only a published audit can be ended by the account, so there is always an id here.
    audit_id = required(state.audit_id, "audit_id")
    said: list[str] = [] if error is None else [f"the run also failed: {error}"]
    receipt: Mapping[str, Any] | None = None
    if reason == DELETED:
        reason = NOT_FOUND_HALT
        said.append(
            "the platform has no audit with this id for this key: deleted in your account, or the"
            " key belongs to another account"
        )
        # The owner of a deleted audit still reads its receipt; any other key gets a 404.
        try:
            receipt = client.get_audit_receipt(audit_id)
        except DagnamError as exc:
            said.append(f"its receipt could not be read ({exc})")
    else:
        answer = ask_platform(
            client.cancel_audit,
            audit_id,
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
            f"the platform could not stop {_named(str(r.get('kind')), str(r.get('id')))}:"
            " it may be billing"
            for r in rows
            if decide(r).verdict in (Verdict.LEFT, Verdict.UNKNOWN) and str(r.get("id")) in theirs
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
                outcome, sentence = _stop_endpoint(client, made, step, sleep)
            if outcome is not None:
                (stopped if outcome == "stopped" else gone).add(made)
            if sentence is not None:
                said.append(sentence)
    unnamed = [*_lost_runs(state), *_unconfirmed(state)]
    said += [f"not checked, and it may be billing: {one}" for one in unnamed]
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
        stoppable, by_hand = _stoppable(state), _by_hand(state)
        parts: list[str] = []
        if stoppable:
            parts.append(f"{', '.join(stoppable)}; `dagnam audit cancel {audit_dir}` stops them")
        if by_hand:
            parts.append(f"to stop by hand: {', '.join(by_hand)}")
        if not parts:
            return
        said = f"still live, and may be billing: {'; '.join(parts)}"
        notice(said)
        halted = state.halted
        if halted and halted["reason"] in ("error", "publish_failed"):
            halted["detail"] = f"{halted.get('detail', '')}; {said}"
            save_state(audit_dir, state)

    def ended() -> str | None:
        if publisher is None:
            return None
        return publisher.stopped or account_ended(client, state.audit_id)

    def halted_instead(reason: str, error: Exception | None = None) -> bool:
        """Publish the run's halt; ``True`` if the platform answered that the account had ended it."""
        if publisher is None:
            return False
        publisher.halt(reason)
        if publisher.stopped is None:
            return False
        stop_cancelled(audit_dir, state, publisher.stopped, client, sleep, error)
        return True

    try:
        try:
            yield
        except Exception as exc:
            reason = ended()
            if reason is not None:
                stop_cancelled(audit_dir, state, reason, client, sleep, exc)
            elif not halted_instead("error", exc):
                raise
        else:
            reason = ended()
            if reason is not None:
                stop_cancelled(audit_dir, state, reason, client, sleep)
            elif state.halted and not halted_instead(
                "budget" if state.halted["reason"] == "budget" else "error"
            ):
                name()
    except BaseException:
        save_state(audit_dir, state)
        name()
        raise


__all__ = ["NOT_FOUND_HALT", "account_ended", "guarded", "still_live", "stop_cancelled"]
