"""The one way out of an audit run: every return, raise and interrupt passes :func:`guarded`.

A run the account cancelled, or whose audit is gone, stops what the platform's own cancel did not
cover: it reads the stored receipt, asks a cancel again when that one does not answer for everything
here, and acts only on ids the receipt has no row for, or says ``not_created_here`` of an id the
audit never claimed. With no receipt it touches and marks nothing. Whatever may be left running
is named, with the command that stops it. A run that fails, is interrupted or halts stops nothing
(it can be resumed) and names what is live; a clean finish leaves its endpoints serving and says
nothing.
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
from dagnam.audit.publish import CANCELLED, DELETED, Publisher, silent
from dagnam.audit.receipt_rows import (
    ALREADY_ABSENT,
    ALREADY_STOPPED,
    NOT_CREATED_HERE,
    STOPPED,
    Verdict,
    decide,
)
from dagnam.audit.state import AuditState, StepState, save_state
from dagnam.audit.steps import PlatformClient, required

NOT_FOUND_HALT = "audit_not_found"
"""``halted`` when the platform answers 404 for the audit: this key cannot see it. NOT the deleted
state, which only the platform's own completed delete writes."""

REFUSED_HALTED = (
    "the platform refused a publish because the audit is halted, but not by a cancel; nothing"
    " was stopped; run `dagnam audit run` again to resume"
)

type Outcome = tuple[str | None, str | None]
"""``("stopped" | "gone" | None, the sentence for the halt | None)``."""


def account_ended(
    client: PlatformClient, audit_id: str | None, told: str | None = None
) -> str | None:
    """``cancelled``/``deleted`` if the account ended the audit, read now; ``None`` if not.

    ``told`` is what the publisher already heard: it is the answer when the audit cannot be read.
    """
    if audit_id is None:
        return None
    try:
        audit = client.get_audit(audit_id)
    except APIError as exc:
        return DELETED if exc.status_code == 404 else told
    except DagnamError:
        return told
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


def _held(client: PlatformClient, audit_id: str) -> Mapping[str, Any] | None:
    """The receipt stored now: empty when there is none, ``None`` when it cannot be told."""
    try:
        return client.get_audit_receipt(audit_id)
    except APIError as exc:
        return {} if exc.status_code == 404 else None
    except DagnamError:
        return None


def _walked(
    client: PlatformClient, audit_id: str, state: AuditState, before: Mapping[str, Any] | None
) -> Mapping[str, Any] | None:
    """The stored cancel receipt, if it answers for everything this directory has going.

    Asking the cancel again walks the audit again, which pauses an endpoint resumed by hand since.
    It is still asked while something here has no row that answers for it (``blocked`` and unknown
    rows do not), or no id to have a row under, and when the receipt may be an older cancel's: the
    platform keeps one across a resume, so only one that differs from ``before`` is this cancel's.
    """
    if before is None or _lost_runs(state) or _unconfirmed(state):
        return None
    try:
        receipt = client.get_audit_receipt(audit_id)
    except DagnamError:
        return None
    if receipt.get("schema") != CANCELLED_SCHEMA or receipt == before:
        return None
    answered = {
        str(r.get("id"))
        for r in receipt_rows(receipt)
        if decide(r).verdict in (Verdict.DONE, Verdict.KEPT) or r.get("code") == NOT_CREATED_HERE
    } | set(state.kept_ids)
    every = all(made in answered for step in state.all_steps() for _, made in live(step))
    return receipt if every else None


def _read_back(
    client: PlatformClient,
    rows: list[dict[str, Any]],
    state: AuditState,
    sleep: Callable[[float], None],
) -> tuple[dict[str, str], set[str]]:
    """``(still up: id -> why, deleted since)`` of the endpoints a stored receipt calls stopped.

    The walk queues a pause and writes its row before the endpoint reads so, hence
    :func:`~dagnam.audit.never_served.pause_unconfirmed` and not one read.
    """
    called_off = {str(r.get("id")) for r in rows if r.get("status") == STOPPED}
    up: dict[str, str] = {}
    deleted: set[str] = set()
    for step in state.all_steps():
        for kind, made in live(step):
            if kind != "deployment" or made not in called_off or made in up or made in deleted:
                continue
            try:
                if why := pause_unconfirmed(client, made, sleep):
                    up[made] = why
            except DeploymentNotFoundError:
                deleted.add(made)
    return up, deleted


def stop_cancelled(
    audit_dir: Path,
    state: AuditState,
    reason: str,
    client: PlatformClient,
    sleep: Callable[[float], None],
    error: Exception | None = None,
    notice: Callable[[str], None] = silent,
    before: Mapping[str, Any] | None = None,
) -> None:
    """Stop what the platform's cancel does not cover, and record the halt with ``error``'s text.

    ``before`` is the receipt the audit held before the run (:func:`_held`); without it no stored
    receipt is trusted.
    """
    # Only a published audit can be ended by the account, so there is always an id here.
    audit_id = required(state.audit_id, "audit_id")
    said: list[str] = [] if error is None else [f"the run also failed: {error}"]
    receipt: Mapping[str, Any] | None = None
    stored = False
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
        receipt = _walked(client, audit_id, state, before)
        stored = receipt is not None
        if receipt is None:
            notice(
                "the audit was cancelled in your account; waiting for the platform's receipt of"
                " the cancel (this can take several minutes)"
            )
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
    off: set[str] = set()
    if receipt is not None:
        rows = receipt_rows(receipt)
        # Resumed since the walk: it keeps its status here and is named, never recorded paused.
        running, deleted = _read_back(client, rows, state, sleep) if stored else ({}, set[str]())
        said += [f"{why}: {_command('deployment', made)}" for made, why in running.items()]
        settled = [
            {**r, "status": ALREADY_ABSENT} if str(r.get("id")) in deleted else r
            for r in rows
            if str(r.get("id")) not in running
        ]
        settle_cancel(state, {**receipt, "entries": settled})
        ours = unclaimed(state)
        theirs = {
            str(r.get("id"))
            for r in rows
            if not (r.get("code") == NOT_CREATED_HERE and str(r.get("id")) in ours)
        }
        # After a website cancel the walk read here calls an endpoint the first walk paused
        # ``already_stopped``, which :func:`settle_cancel` marks nothing for.
        unfailed = {step.deployment_id for step in state.all_steps() if step.error is None}
        off = {
            str(r.get("id"))
            for r in rows
            if r.get("kind") == "deployment"
            and r.get("code") == ALREADY_STOPPED
            and r.get("id") in unfailed
            and str(r.get("id")) not in running.keys() | deleted
        }
        said += [
            f"the platform could not stop {_named(str(r.get('kind')), str(r.get('id')))}:"
            " it may be billing"
            for r in rows
            if decide(r).verdict in (Verdict.LEFT, Verdict.UNKNOWN) and str(r.get("id")) in theirs
        ]
    stopped: set[str] = set(off)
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
) -> Generator[Callable[[bool], None]]:
    """Run the body; if it does not finish cleanly, stop or name what it leaves running.

    An error under an audit the account ended is not raised: the run ends as cancelled. The body
    is given a function to tell it whether the platform applied ``publisher.resume()``.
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

    # The receipt no cancel of this run wrote; ``None`` trusts no stored one. An audit this run
    # has yet to create holds none.
    before: Mapping[str, Any] | None = {} if state.audit_id is None else None

    def resumed(applied: bool) -> None:
        nonlocal before
        # The platform refuses a resume while a walk is queued or running, so after an applied
        # one no earlier cancel can still write: what is stored now is an earlier cancel's.
        if applied:
            before = _held(client, required(state.audit_id, "audit_id"))

    def ended() -> str | None:
        if publisher is None:
            return None
        if publisher.stopped == DELETED:
            return DELETED
        # A publish refused because the audit is halted says ``cancelled`` whoever halted it.
        return account_ended(client, state.audit_id, publisher.stopped)

    def halted_instead(reason: str, error: Exception | None = None) -> bool:
        """Publish the run's halt; ``True`` if the platform answered that the account had ended it."""
        if publisher is None:
            return False
        publisher.halt(reason)
        # Read again: a halt the account already held is left as it is, and may be a cancel.
        end = ended()
        if end is None:
            return False
        stop_cancelled(audit_dir, state, end, client, sleep, error, notice, before)
        return True

    try:
        try:
            yield resumed
        except Exception as exc:
            reason = ended()
            if reason is not None:
                stop_cancelled(audit_dir, state, reason, client, sleep, exc, notice, before)
            elif not halted_instead("error", exc):
                raise
        else:
            reason = ended()
            if reason is not None:
                stop_cancelled(audit_dir, state, reason, client, sleep, None, notice, before)
                return
            if publisher is not None and publisher.stopped and not state.halted:
                # The run stopped early for it: not a clean finish.
                state.halted = {"reason": "error", "detail": REFUSED_HALTED}
                save_state(audit_dir, state)
            if state.halted and not halted_instead(
                "budget" if state.halted["reason"] == "budget" else "error"
            ):
                name()
    except BaseException:
        save_state(audit_dir, state)
        name()
        raise


__all__ = ["NOT_FOUND_HALT", "account_ended", "guarded", "still_live", "stop_cancelled"]
