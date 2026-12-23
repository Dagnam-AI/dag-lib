"""``audit cancel`` and ``audit delete``: what each does to a published or an unpublished audit.

**A published audit** (``state.json`` holds an ``audit_id``): the platform's cancel and delete
routes are the only paths that touch its resources. Both are accepted and finish later, so this
module waits for the receipt (:func:`wait_receipt`). It only RECORDS what the
platform's receipt says (:func:`settle_cancel`, :func:`settle_delete`) and removes this
machine's own files, so it cannot disagree with the platform about what is the audit's. When the
platform does not answer, or answers 404 (it cannot see the audit with this key: another account,
another host), nothing is touched and the receipt says so (:func:`unanswered`); only the
platform's own positive answer marks anything deleted. The one exception is the ids the platform
refused to CLAIM (``AuditState.unclaimed_ids``): this directory made them before the audit
existed, the platform never owned them, and they are stopped and deleted here as an unpublished
audit's are (:mod:`dagnam.audit.cleanup_walk`) -- except an id the platform said is in use
elsewhere, which is kept and never touched.

What a receipt row means is decided by :func:`~dagnam.audit.receipt_rows.decide` and the exit
status by :func:`~dagnam.audit.receipt_rows.exit_status`, and nowhere else.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Protocol

from dagnam_contracts.audit import CANCELLED_SCHEMA, DELETED_SCHEMA

from dagnam._core._retry import parse_retry_after
from dagnam._core.exceptions import (
    APIError,
    DagnamError,
    EndpointsServingError,
    TeardownInProgressError,
)
from dagnam._types import JsonObject
from dagnam.audit.cleanup_kinds import CleanupClient
from dagnam.audit.cleanup_local import (
    CANCELLED_ERROR,
    CANCELLED_FILE,
    DELETED_FILE,
    DEPLOY_DELETED,
    DEPLOY_PAUSED,
    GONE,
    LOCAL_KEYS,
    LOCAL_WORKLOADS,
    SCHEMA,
    deleted_elsewhere,
    forget_locally,
    live,
    mark_cancelled,
    not_created_here,
    now_iso,
    receipt_rows,
    record_kept,
    recorded_ids,
    settle_cancel,
    unanswered,
    unconfirmed_rows,
    write_receipt,
)
from dagnam.audit.cleanup_walk import (
    cancel_unpublished,
    delete_unpublished,
    remember,
    still_listed_rows,
    unclaimed,
    unclaimed_to_delete,
    walk,
)
from dagnam.audit.lost_run import WAITS_FOR_RUNS, adopt_lost_runs
from dagnam.audit.receipt_rows import Verdict, blocked, decide
from dagnam.audit.serving import refuse_if_serving, serving_here
from dagnam.audit.state import DELETED_STATE, AuditDeletedError, AuditState, load_state, save_state

NOT_FOUND = 404
TEARDOWN_WAIT = 120.0
"""How long a cancel or delete waits for another walk of the same audit before it gives up."""
TEARDOWN_POLL = 5.0
"""The pause between two asks when the platform sends no usable ``Retry-After``."""
RECEIPT_WAIT = 600.0
"""How long an accepted cancel or delete is waited on for its receipt."""
NOT_A_RECEIPT = "the answer was not a receipt"
NO_SUCH_AUDIT = "the platform has no audit with this id for this key"
SERVING_NOW = (
    "it may be serving now (or could not be read), so it was left in place: stop it with"
    " `dagnam audit cancel`, or delete it from its own page"
)


@dataclass(frozen=True, slots=True)
class Answer:
    """The platform's answer to a cancel or a delete: a receipt, or why there is none."""

    receipt: dict[str, Any] | None = None
    failure: str | None = None
    missing: bool = False
    """The answer was a 404: this key cannot see the audit. It decides nothing."""
    unknown: bool = False
    """The platform may have acted: it took the request, or its answer was lost or a failure."""


def _pause(exc: TeardownInProgressError) -> float:
    """How long the platform asked to wait: its ``Retry-After`` (any size up to the cap), else the poll."""
    asked = parse_retry_after(exc.retry_after_header, cap=TEARDOWN_WAIT)
    return asked if asked is not None and asked > 0 else TEARDOWN_POLL


class ReceiptClient(Protocol):
    """The one client method reading a receipt needs."""

    def get_audit_receipt(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}/receipt``; a 404 until one exists."""
        ...


def _latest_receipt(client: ReceiptClient, audit_id: str) -> JsonObject | None:
    """The receipt the audit holds now, or ``None`` when it has none (404)."""
    try:
        return client.get_audit_receipt(audit_id)
    except APIError as exc:
        if exc.status_code != NOT_FOUND:
            raise
        return None


def wait_receipt(
    client: ReceiptClient,
    audit_id: str,
    *,
    schema: str,
    before: JsonObject | None = None,
    timeout: float = RECEIPT_WAIT,
    sleep: Callable[[float], None] = time.sleep,
) -> JsonObject:
    """The receipt of the walk just accepted: one of ``schema`` that is not the one held ``before``.

    A 404 means "not written yet"; a refusal with ``Retry-After`` is waited out for as long as it
    says. Bounded by ``timeout`` of waiting.

    Raises:
        DagnamError: no such receipt within ``timeout``, or the platform failed to answer.
    """
    waited = 0.0
    while True:
        pause = TEARDOWN_POLL
        try:
            found = _latest_receipt(client, audit_id)
        except APIError as exc:
            asked = parse_retry_after(exc.retry_after_header, cap=timeout)
            if asked is None:
                raise
            pause = asked or TEARDOWN_POLL
        else:
            if found is not None and found.get("schema") == schema and found != before:
                return found
        if waited + pause > timeout:
            raise DagnamError(f"no receipt after {timeout:.0f}s: the platform may still be working")
        sleep(pause)
        waited += pause


def ask_platform(
    call: Callable[[str], dict[str, Any]],
    audit_id: str,
    *,
    client: ReceiptClient,
    schema: str,
    sleep: Callable[[float], None] = time.sleep,
) -> Answer:
    """The platform's own cancel or delete of a published audit, asked once, and its receipt.

    An accepted request (``job_id``) is followed by :func:`wait_receipt` for a new receipt of
    ``schema``; a stored receipt answered directly is taken as it is.

    A 404 is :attr:`Answer.missing`, not a decision. A 409 saying another walk holds the audit is
    waited out -- the platform's own pause, whatever its size, else :data:`TEARDOWN_POLL` -- up to
    :data:`TEARDOWN_WAIT` in all, then asked again; past that it is a failure to answer. A 409
    saying an endpoint is serving is neither waited on nor a failure to answer: it is the
    platform's refusal, and is raised for the caller to show. A 200
    that is not a receipt (no list of rows: a proxy, another host) is a failure too, never
    "nothing is left": an empty list is a receipt, a missing one is not.
    """
    waited = 0.0
    accepted = False
    while True:
        asked = False
        try:
            before = _latest_receipt(client, audit_id)
            asked = True
            receipt = call(audit_id)
            if "job_id" in receipt:
                accepted = True
                receipt = wait_receipt(client, audit_id, schema=schema, before=before, sleep=sleep)
            break
        except TeardownInProgressError as exc:
            pause = _pause(exc)
            if waited + pause > TEARDOWN_WAIT:
                return Answer(
                    failure=f"another cancel or delete of this audit is still running: {exc}"
                )
            sleep(pause)
            waited += pause
        except EndpointsServingError:
            raise
        except DagnamError as exc:
            if isinstance(exc, APIError) and exc.status_code == NOT_FOUND:
                return Answer(failure=NO_SUCH_AUDIT, missing=True)
            refused = isinstance(exc, APIError) and 400 <= exc.status_code < 500
            lost = asked and isinstance(exc, APIError) and not refused
            return Answer(failure=str(exc), unknown=accepted or lost)
    if not any(isinstance(receipt.get(key), list) for key in ("items", "entries")):
        return Answer(failure=NOT_A_RECEIPT, unknown=True)
    return Answer(receipt=receipt)


def settle_delete(
    audit_dir: Path,
    state: AuditState,
    receipt: Mapping[str, Any],
    client: CleanupClient,
    *,
    include_endpoints: bool = False,
) -> dict[str, Any]:
    """Record a published delete's receipt: write it as sent, and remove local files iff it deleted.

    The platform says whether it deleted the audit (``audit_status``); one that sends none is the
    legacy shape, deleted when no row is left, and one that sends a status this client does not
    know is not deleted. ``halted`` means the platform is not done: NOTHING local is removed,
    and the command exits 1 so the next call finishes it. Once it did delete, what it refused
    to claim is deleted here (:func:`~dagnam.audit.cleanup_walk.unclaimed_to_delete`) and joins
    the receipt; what that walk cannot remove is recorded as kept (the audit is gone, so the
    directory is deleted all the same: the receipt names it for the owner) rather than holding
    the directory out of the deleted state for ever; but a dataset kept for a run that is not the
    audit's, or whose runs could not be listed, is not recorded and does hold it out, so the next
    delete asks again. The ids the platform kept are recorded in
    the state so no listing offers them as the audit's. A deployment the platform left behind
    keeps the keys that call it; local files that cannot be removed (a link) are rows of their
    own on the written receipt.
    """
    rows = receipt_rows(receipt)
    verdicts = {decide(row).verdict for row in rows}
    reported = receipt.get("audit_status")
    deleted = reported == "deleted" or (
        reported is None and not verdicts & {Verdict.LEFT, Verdict.UNKNOWN}
    )
    write_receipt(audit_dir, receipt)
    # What the platform kept is on disk BEFORE the client's own network calls (the reads and
    # deletes below can be interrupted) and before any key or file goes: a replay the platform
    # answers with a 404, or `--already-deleted`, must still find it. The ids the audit never
    # created may be deleted by the walk below, so they are recorded after it, if still there.
    record_kept(state, rows, skip=not_created_here(rows))
    save_state(audit_dir, state)
    extra: list[dict[str, Any]] = []
    walked: set[str] = set()
    if deleted:
        mine = unclaimed_to_delete(state, rows)
        # The pre-check ran before the platform's walk, which can take minutes: an endpoint the
        # owner has resumed since is not deleted here. The audit is gone by now, so it cannot be
        # "nothing deleted"; it is left in place, recorded as blocked and as kept.
        if not include_endpoints:
            serving = {
                str(e["id"])
                for e in serving_here(client, mine["deployment"], unreadable_is_serving=True)
            }
            mine["deployment"] = [i for i in mine["deployment"] if i not in serving]
            extra = [blocked("deployment", i, SERVING_NOW) for i in sorted(serving)]
        walked = {i for found in mine.values() for i in found} | {str(r["id"]) for r in extra}
        extra += walk(client, mine, state)
    record_kept(state, rows, skip=walked)
    remember(state, extra, client.identity)
    if not deleted:
        save_state(audit_dir, state)
        return dict(receipt)
    waiting = any(r.get("code") in WAITS_FOR_RUNS for r in extra)
    state.kept_ids += [
        str(r.get("id"))
        for r in extra
        if decide(r).verdict is Verdict.LEFT
        and r.get("code") not in WAITS_FOR_RUNS
        and str(r.get("id")) not in state.kept_ids
    ]
    left = [r for r in rows if decide(r).verdict is Verdict.LEFT]
    stuck = [r for r in extra if decide(r).verdict is Verdict.LEFT]
    up = any(r.get("kind") == "deployment" for r in [*left, *stuck])
    save_state(audit_dir, state)  # the walked ids are settled: on disk before any key goes
    local = forget_locally(audit_dir, state, keep_keys=up, settled=not (left or waiting))
    full = {**receipt, "entries": [*rows, *extra, *local]}
    if extra or local:
        write_receipt(audit_dir, full)
    return full


def with_unconfirmed(
    receipt: Mapping[str, Any],
    state: AuditState,
    audit_dir: Path,
    lost: Sequence[dict[str, Any]] = (),
) -> Mapping[str, Any]:
    """``receipt`` of a cancel, plus a row for each run (``lost``) and endpoint it cannot name."""
    rows = [*lost, *unconfirmed_rows(state, audit_dir)]
    return {**receipt, "entries": [*receipt_rows(receipt), *rows]} if rows else receipt


def cancel_audit(
    audit_dir: Path,
    client: CleanupClient,
    *,
    on_missing: Callable[[], None] = lambda: None,
    sleep: Callable[[float], None] = time.sleep,
) -> Mapping[str, Any]:
    """Cancel the audit in ``audit_dir`` (the caller holds its lock); write ``cancelled.json``.

    Published: one call to the platform's cancel; its receipt is waited for, recorded and
    written as sent. What
    the platform refused to claim is stopped here. A 404 or a failure leaves everything as it
    was, with an ``audit blocked [not_answered]`` row (``on_missing`` is called on a 404, for the
    caller to say whose account that was). Unpublished: the recorded runs and endpoints are
    stopped here. Either way an endpoint whose create was never answered is a ``blocked`` row,
    and a run whose create was never answered is first looked up as a job: it is stopped only if
    it carries this audit's id (:func:`~dagnam.audit.lost_run.adopt_lost_runs`).

    Raises:
        AuditDeletedError: the directory holds a deleted audit.
    """
    state = load_state(audit_dir)
    if state.halted == DELETED_STATE:
        raise AuditDeletedError(f"{audit_dir} is a deleted audit: there is nothing to cancel")
    lost = adopt_lost_runs(client, state, cancelling=True)
    receipt: Mapping[str, Any]
    if state.audit_id is None:
        receipt = cancel_unpublished(state, client)
    else:
        answer = ask_platform(
            client.cancel_audit,
            state.audit_id,
            client=client,
            schema=CANCELLED_SCHEMA,
            sleep=sleep,
        )
        if answer.receipt is None:
            if answer.missing:
                on_missing()
            receipt = unanswered(
                state.audit_id, "cancel", answer.failure or NOT_A_RECEIPT, answer.unknown
            )
        else:
            receipt = settle_cancel(state, answer.receipt)
            seen = {str(r.get("id")) for r in receipt_rows(receipt)}  # the platform's own: not ours
            if mine := unclaimed(state) - seen:
                extra = cancel_unpublished(state, client, only=mine)
                receipt = {**receipt, "entries": [*receipt_rows(receipt), *receipt_rows(extra)]}
    receipt = with_unconfirmed(receipt, state, audit_dir, lost)
    write_receipt(audit_dir, receipt, CANCELLED_FILE)
    save_state(audit_dir, state)
    return receipt


def delete_audit(
    audit_dir: Path,
    client: CleanupClient,
    *,
    on_missing: Callable[[], None] = lambda: None,
    assume_gone: bool = False,
    dealt_with: bool = False,
    include_endpoints: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Delete the audit in ``audit_dir`` (the caller holds its lock); write ``deleted.json``.

    Published: one call to the platform's delete, whose receipt is written as sent; this
    machine's rows and keys are removed only when the platform says it deleted the audit. A 404
    or a failure touches nothing and says so (a 404 means only that this key cannot see the audit:
    ``assume_gone`` is the caller's word that it is deleted, and then the local files go). Never a
    direct call but for what the platform refused to claim. Unpublished: the recorded ids are
    deleted here. A directory whose audit is already deleted is not asked about again: only local
    leftovers are retried.

    All or nothing while an endpoint is serving: the platform answers ``409 endpoints_serving``
    and deletes nothing, and the endpoints this client would delete itself (an unpublished
    audit's, and those the platform refused to claim) are read before the first destructive call.
    Either way :class:`~dagnam._core.exceptions.EndpointsServingError` is raised with nothing
    deleted, no receipt written, no file removed and the deployment keys kept; this function
    writes nothing to ``state.json`` before it.

    A run whose create was never answered is first looked up as a job; only one carrying this
    audit's id is deleted with the rest. A run of that dataset version without it is a ``blocked``
    row and nothing is deleted, unless ``dealt_with``, which leaves that run as it is
    (``assume_gone`` does not skip the look-up and leaves it too). A local-only delete that finds
    no run listed is a ``blocked`` row as well, until ``dealt_with``.

    Every delete this client makes itself keeps a dataset or project that a run which is not the
    audit's uses, lost create or not, and keeps the directory out of the deleted state so that a
    delete after that run is gone removes them.

    Nothing is deleted either while an endpoint's create was never answered: it may be billing and
    no delete can name it, so each is a ``blocked`` row. ``dealt_with`` is the caller's word that
    each was dealt with. It is checked: the project's endpoints are searched for each version, under
    any name, and nothing is deleted while one is listed. It says nothing about the account, so every not-found guard
    stands. ``assume_gone`` does not imply it. (The CLI's earlier offer to claim resources an
    older dagnam published, if accepted, was recorded before the delete was asked and stays.)
    ``include_endpoints=True`` deletes them anyway.

    Raises:
        EndpointsServingError: an endpoint of the audit is serving and ``include_endpoints`` is off.
    """
    state = load_state(audit_dir)
    if state.halted == DELETED_STATE:
        receipt = {**deleted_elsewhere("delete"), "entries": forget_locally(audit_dir, state)}
        write_receipt(audit_dir, receipt)
        return receipt
    # Looked up under `assume_gone` too: what a run that is not the audit's reads is never deleted.
    rows = adopt_lost_runs(client, state, dealt_with=dealt_with, assume_gone=assume_gone)
    if assume_gone and state.audit_id is not None and not unclaimed(state):
        rows = []  # nothing here for this client to delete, so a failed look-up stops nothing
    rows += (
        still_listed_rows(state, client, audit_dir)
        if dealt_with
        else unconfirmed_rows(state, audit_dir)
    )
    if rows:
        receipt: dict[str, Any] = {"schema": SCHEMA, "deleted_at": now_iso(), "entries": rows}
        receipt["audit_status"] = "halted"
        write_receipt(audit_dir, receipt)
        return receipt
    if state.audit_id is None:
        return delete_unpublished(
            audit_dir,
            client,
            state,
            assume_gone=assume_gone,
            include_endpoints=include_endpoints,
        )
    # Before the platform's walk: it must not delete, and then find this client refusing.
    mine = unclaimed(state)
    refuse_if_serving(
        client,
        [i for i in recorded_ids(state)["deployment"] if i in mine],
        include=include_endpoints,
    )

    def ask(audit_id: str) -> dict[str, Any]:
        return client.delete_audit(audit_id, include_endpoints=include_endpoints)

    answer = ask_platform(ask, state.audit_id, client=client, schema=DELETED_SCHEMA, sleep=sleep)
    if answer.receipt is not None:
        return settle_delete(
            audit_dir, state, answer.receipt, client, include_endpoints=include_endpoints
        )
    if answer.missing:
        on_missing()
    if answer.missing and assume_gone:
        receipt = {**deleted_elsewhere("delete"), "entries": forget_locally(audit_dir, state)}
    else:
        receipt = unanswered(
            state.audit_id, "delete", answer.failure or NOT_A_RECEIPT, answer.unknown
        )
    write_receipt(audit_dir, receipt)
    return receipt


__all__ = [
    "CANCELLED_ERROR",
    "CANCELLED_FILE",
    "DELETED_FILE",
    "DELETED_STATE",
    "DEPLOY_DELETED",
    "DEPLOY_PAUSED",
    "GONE",
    "LOCAL_KEYS",
    "LOCAL_WORKLOADS",
    "NO_SUCH_AUDIT",
    "RECEIPT_WAIT",
    "SCHEMA",
    "TEARDOWN_POLL",
    "TEARDOWN_WAIT",
    "Answer",
    "AuditDeletedError",
    "ask_platform",
    "cancel_audit",
    "cancel_unpublished",
    "delete_audit",
    "delete_unpublished",
    "deleted_elsewhere",
    "forget_locally",
    "live",
    "mark_cancelled",
    "receipt_rows",
    "recorded_ids",
    "settle_cancel",
    "settle_delete",
    "unanswered",
    "unclaimed",
    "wait_receipt",
    "with_unconfirmed",
    "write_receipt",
]
