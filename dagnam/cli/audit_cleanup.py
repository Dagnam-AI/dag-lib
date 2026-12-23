"""``dagnam audit cancel`` and ``dagnam audit delete``: ask the platform once, show, record.

For a published audit the platform's own routes are the only thing that touches its
resources: this command calls one, prints the receipt, records the decisions, removes this
machine's files, and exits. It never finishes a job from here. When the platform does not
answer (a 5xx, a timeout, a refusal), or does not know the audit (404), it issues no destructive
call at all: the receipt says so (``audit blocked [not_answered]``) and the exit status is 1 for
both; only ``audit delete --already-deleted`` -- the person's word that the audit is gone -- turns
a 404 into a cleared directory (exit 0). An unpublished audit (no ``audit_id``) has no
platform record, so the ids this directory recorded as created are walked directly.

The exit status is one function (:func:`~dagnam.audit.receipt_rows.exit_status`): 1 iff
something of the audit's own is left; a row the platform kept never fails a command.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import UTC, datetime
import json
from pathlib import Path
import shlex
import sys
from typing import TYPE_CHECKING, Any, NoReturn

from dagnam.cli.audit_receipt import (
    finish,
    gone_hint,
    kept_untagged_note,
    render_receipt,
    retained_keys_note,
    unknown_note,
    wrong_account_note,
)
from dagnam.cli.audit_run import client_from_env, fail, resolve_audit_dir
from dagnam.cli.common import confirm_or_abort, error
from dagnam.cli.errors import ErrorReport, color_enabled, render_report
from dagnam.cli.presentation import emit_result, sanitize_terminal_text

if TYPE_CHECKING:
    from dagnam._core.client import DagnamClient
    from dagnam._core.exceptions import EndpointsServingError


def _cancel_under_live_run(
    args: argparse.Namespace, audit_dir: Path, client: DagnamClient, busy: str
) -> Mapping[str, Any]:
    """The platform's cancel of a published audit whose run is live; the run owns ``state.json``.

    The platform halts the audit, so the run stops at its next publish and records what it
    sees then; nothing is recorded or written here. An unpublished audit has nothing the
    platform could stop, and a platform that does not answer (or has no such audit) is an error
    that says what to do.
    """
    from dagnam_contracts.audit import CANCELLED_SCHEMA

    from dagnam.audit.cleanup import ask_platform, with_unconfirmed
    from dagnam.audit.lost_run import NOT_LISTED_YET, is_lost
    from dagnam.audit.receipt_rows import NOT_ANSWERED, blocked
    from dagnam.audit.state import load_state

    state = load_state(audit_dir)
    if state.audit_id is None:
        fail(args, f"{busy}: stop that `dagnam audit run` (Ctrl+C) first, then cancel")
    answer = ask_platform(
        client.cancel_audit, state.audit_id, client=client, schema=CANCELLED_SCHEMA
    )
    if answer.receipt is None:
        why = f"the platform did not answer the cancel ({answer.failure})"
        if answer.unknown:
            why += " and may have carried it out"
        fail(args, f"{busy}: {why}; stop that `dagnam audit run` (Ctrl+C), then cancel again")
    # Read again: the run may have sent a create while the platform was asked.
    state = load_state(audit_dir)
    # Named, never looked up here: one listed only after the platform's walk is still running.
    lost = [
        blocked("training_job", None, NOT_LISTED_YET, NOT_ANSWERED)
        for step in state.all_steps()
        if is_lost(step)
    ]
    return with_unconfirmed(answer.receipt, state, audit_dir, lost)


def cmd_audit_cancel(args: argparse.Namespace) -> None:
    """Cancel an audit: the platform stops what is the audit's own; an unpublished one is stopped here.

    Exits 1 when a run or an endpoint may still be running or serving (a ``blocked`` row), or
    the platform did not answer. A run the platform found already finished (``already_stopped``)
    is left as it was, so it stays resumable.
    """
    from dagnam.audit.cleanup import CANCELLED_FILE, AuditDeletedError, cancel_audit
    from dagnam.audit.state import AuditBusyError, lock_audit
    from dagnam.audit.workspace import UnsafeWorkloadsError

    audit_dir = resolve_audit_dir(args.audit_dir)
    client = client_from_env()
    try:
        # A live run owns `state.json` and the lock: it is stopped (Ctrl+C) before it is cancelled.
        with lock_audit(audit_dir):
            receipt = cancel_audit(audit_dir, client, on_missing=wrong_account_note)
    except AuditBusyError as exc:
        receipt = _cancel_under_live_run(args, audit_dir, client, str(exc))
    except (AuditDeletedError, FileNotFoundError, UnsafeWorkloadsError) as exc:
        fail(args, str(exc))
    path = audit_dir / CANCELLED_FILE
    emit_result(
        receipt,
        output=None,
        json_stdout=args.json,
        render_human=lambda _: render_receipt(receipt, path),
    )
    status, _, _, unknown = finish(receipt, "cancel")
    unknown_note(unknown)
    if status:
        error(
            f"something may still be running or serving, or the platform did not answer (see"
            f" above); the receipt is {path}{gone_hint(receipt, audit_dir)}",
            hint=f"dagnam audit cancel {audit_dir}",
        )


def _listing(audit_dir: Path, *, include_endpoints: bool = False) -> str:
    """What the delete is about to remove, from the state, for the confirmation prompt."""
    from dagnam.audit.cleanup import recorded_ids
    from dagnam.audit.state import load_state

    state = load_state(audit_dir)
    lines = [f"  {kind}: {', '.join(ids)}" for kind, ids in recorded_ids(state).items() if ids]
    if state.audit_id is not None:
        lines.append(f"  audit: {state.audit_id} (and its published report)")
    if include_endpoints:
        lines.append(
            "  --include-endpoints: endpoints that are still serving are deleted too,"
            " and apps calling them will start getting errors."
        )
    return "\n".join(lines) or "  (nothing recorded)"


MAX_ROWS = 10
"""How many blocking endpoints the table lists; the rest are counted."""
NAME_WIDTH = 40
ID_WIDTH = 64


def _clean(value: object, width: int) -> str:
    """Text from the platform on one line: control characters and line breaks gone, clipped to ``width``."""
    text = " ".join(sanitize_terminal_text(str(value if value is not None else "?")).split())
    return text if len(text) <= width else text[: width - 3] + "..."


def _state(endpoint: Mapping[str, Any], *, from_platform: bool) -> str:
    """``serving`` for a running endpoint; any other the platform lists is resuming (its word).

    An endpoint this client found itself is shown with the status it read: it cannot know that a
    ``deploying`` one ever served.
    """
    if endpoint.get("status") == "running":
        return "serving"
    return "resuming" if from_platform else _clean(endpoint.get("status"), NAME_WIDTH)


def _last_request(endpoint: Mapping[str, Any]) -> str:
    """When the platform last saw a request to the endpoint; nothing when it does not say."""
    if "last_request_at" not in endpoint:
        return ""
    when = endpoint["last_request_at"]
    if when is None:
        return "no requests recorded"
    try:
        stamp = datetime.fromisoformat(str(when).replace("Z", "+00:00"))
        return f"last request {stamp.astimezone(UTC):%Y-%m-%d %H:%M} UTC"
    except ValueError:
        return f"last request {when}"


def _refuse_serving(
    args: argparse.Namespace, audit_dir: Path, exc: EndpointsServingError
) -> NoReturn:
    """Say that nothing was deleted because an endpoint is serving, and what to run instead; exit 1.

    The platform's sentence once, the endpoints, then the two exits as commands that can be
    pasted. Nothing was removed here, so the directory is named as it is. Under ``--json``
    stdout is the refusal object alone.
    """
    where = shlex.quote(str(audit_dir))
    cancel = f"dagnam audit cancel {where}"
    again = f"dagnam audit delete {where}"
    override = f"{again} --include-endpoints"
    if args.json:
        hint = f"{cancel}, then {again}; or {override} to delete the endpoints too"
        print(
            json.dumps(
                {
                    "error": exc.message,
                    "hint": hint,
                    "code": "endpoints_serving",
                    "endpoints": exc.endpoints,
                }
            )
        )
        sys.exit(1)
    shown = exc.endpoints[:MAX_ROWS]
    rows = [
        (
            _clean(
                e.get("name") or e.get("id"), NAME_WIDTH
            ),  # the renderer cleans values, not labels
            "  ".join(
                part
                for part in (
                    _clean(e.get("id"), ID_WIDTH),
                    _state(e, from_platform=exc.from_platform),
                    _last_request(e),
                )
                if part
            ),
        )
        for e in shown
    ]
    if len(exc.endpoints) > len(shown):
        rows.append((f"(+{len(exc.endpoints) - len(shown)} more)", ""))
    report = ErrorReport(
        title=exc.message,
        fields=rows,
        tries=[
            ("", f"Nothing in {audit_dir} was removed."),
            (cancel, "stop every endpoint (and run), then delete again"),
            (override, "delete the endpoints too; apps calling them will get errors"),
        ],
    )
    print(render_report(report, color=color_enabled()), file=sys.stderr)
    sys.exit(1)


def _asks(prompt: str, *, assume_yes: bool) -> bool:
    """A yes/no question that, unlike ``confirm_or_abort``, lets the command go on when declined."""
    if assume_yes:
        return True
    print(prompt)
    try:
        return input("Type 'yes' to confirm: ").strip() == "yes"
    except EOFError:
        return False


def _offer_claim(args: argparse.Namespace, audit_dir: Path, client: DagnamClient) -> None:
    """For an audit an older dagnam published: offer to claim what it recorded, before the delete.

    The platform tags what a client names at creation; an older client named nothing, so the
    platform keeps what it cannot prove the audit created. Claiming them (while the audit still
    exists) is what lets the delete remove them. One confirmation; declined, the delete goes on
    and says what it kept; a claim that cannot be made is said and does not stop it.
    """
    from dagnam.audit.claims import CLAIMABLE, ClaimError, claim_recorded
    from dagnam.audit.cleanup import recorded_ids
    from dagnam.audit.state import DELETE_WAITING_STATE, DELETED_STATE, load_state, save_state

    state = load_state(audit_dir)
    if state.halted in (DELETED_STATE, DELETE_WAITING_STATE):
        return  # a deleted audit has nothing to claim for
    ids = recorded_ids(state)
    named = [
        f"  {kind}: {', '.join(ids[kind])}" for kind in CLAIMABLE if kind != "project" and ids[kind]
    ]
    if state.audit_id is None or state.tagged or not named:
        return
    prompt = (
        "This audit was published by an older dagnam, before the platform recorded which"
        " resources an audit created, so the platform keeps what it cannot prove is the audit's."
        " These are recorded in this directory:\n"
        + "\n".join(named)
        + "\nClaim them for the audit so that the delete removes them too?"
    )
    if not _asks(prompt, assume_yes=args.yes):
        return
    try:
        claim_recorded(client, state, lambda line: print(line, file=sys.stderr))
    except ClaimError as exc:
        print(
            f"The claim failed ({exc}); going on with the delete without it: what the platform"
            " cannot prove the audit created it keeps, and says so below.",
            file=sys.stderr,
        )
        return
    state.tagged = True
    save_state(audit_dir, state)


def cmd_audit_delete(args: argparse.Namespace) -> None:
    """Delete an audit: the platform deletes what is the audit's own; an unpublished one is deleted here.

    The delete always prints its receipt. Its exit status says whether it finished: 1 when
    anything that belongs to the audit is left (a ``blocked`` row, a platform that answers that
    it did not delete the audit, one that did not answer, a local file behind a link). A row the
    platform kept on purpose is shown and does not fail it. When the platform did not delete the
    audit, NOTHING local is removed and the next ``audit delete`` finishes it.
    """
    from dagnam._core.exceptions import EndpointsServingError
    from dagnam.audit.cleanup import DELETED_FILE, delete_audit, receipt_rows
    from dagnam.audit.cleanup_kinds import WEIGHTS_SERVED
    from dagnam.audit.lost_run import READ_BY_OTHER_RUN
    from dagnam.audit.receipt_rows import DEPLOYMENT_ADOPTED, KEPT
    from dagnam.audit.state import AuditBusyError, lock_audit
    from dagnam.audit.workspace import UnsafeWorkloadsError

    audit_dir = resolve_audit_dir(args.audit_dir)
    try:
        # Held from before the listing: a live run would go on creating what this deletes.
        with lock_audit(audit_dir):
            confirm_or_abort(
                "This deletes from your account:\n"
                + _listing(audit_dir, include_endpoints=args.include_endpoints),
                assume_yes=args.yes,
            )
            client = client_from_env()
            _offer_claim(args, audit_dir, client)
            receipt = delete_audit(
                audit_dir,
                client,
                on_missing=lambda: wrong_account_note(clearing=args.already_deleted),
                assume_gone=args.already_deleted,
                dealt_with=args.unanswered_dealt_with,
                include_endpoints=args.include_endpoints,
                keep_served_weights=args.keep_served_weights,
            )
    except EndpointsServingError as exc:
        _refuse_serving(args, audit_dir, exc)
    except (AuditBusyError, FileNotFoundError, UnsafeWorkloadsError) as exc:
        fail(args, str(exc))
    path = audit_dir / DELETED_FILE
    emit_result(
        receipt,
        output=None,
        json_stdout=args.json,
        render_human=lambda _: render_receipt(receipt, path),
    )
    status, left, kept, unknown = finish(receipt, "delete")
    # The last words, on stderr in both modes so under --json stdout is the receipt alone.
    unknown_note(unknown)
    kept_untagged_note(audit_dir, receipt)
    hint = gone_hint(receipt, audit_dir)
    # Without it, the next delete stops again at a run that is still not listed.
    dealt_with = " --unanswered-dealt-with" if args.unanswered_dealt_with else ""
    if args.keep_served_weights:
        dealt_with += " --keep-served-weights"
    if status:
        still = "artifact is" if left == 1 else "artifacts are"
        what = (
            f"{left} {still} still there (blocked above)"
            if left
            else "the platform did not finish the delete"
        )
        more = f"; {kept} more {'was' if kept == 1 else 'were'} kept on purpose" if kept else ""
        error(
            f"{what}{more}; nothing local was removed unless the platform deleted the audit;"
            f" the receipt is {path}{hint}",
            hint=f"dagnam audit delete {audit_dir} --yes{dealt_with}"
            + (" --include-endpoints" if args.include_endpoints else ""),
        )
    chosen = sum(
        1
        for row in receipt_rows(receipt)
        if row.get("status") == KEPT and row.get("code") == DEPLOYMENT_ADOPTED
    )
    served = sum(
        1
        for row in receipt_rows(receipt)
        if row.get("kind") == "model_version"
        and row.get("status") == KEPT
        and row.get("code") == WEIGHTS_SERVED
    )
    waiting = sum(1 for row in receipt_rows(receipt) if row.get("code") == READ_BY_OTHER_RUN)
    if not args.keep_served_weights:
        waiting += served
    left_as_asked = served if args.keep_served_weights else 0
    others = kept - chosen - waiting - left_as_asked  # each is a kept row: never negative
    them = "it" if others == 1 else "them"
    yours = f"(see the rows above): remove {them} yourself if you no longer need {them}"
    # The CLI has no delete for these two; a version still in use has its own sentences above.
    by_hand = (
        " `dagnam models` has no delete: remove a kept model version with"
        " `DagnamClient.purge_model_version`, then its model entry with"
        " `DagnamClient.delete_model_entry`."
        if any(
            row.get("kind") in ("model_entry", "model_version")
            and row.get("status") == KEPT
            and row.get("code") != WEIGHTS_SERVED
            for row in receipt_rows(receipt)
        )
        else ""
    )
    endpoints = f"{chosen} endpoint{'' if chosen == 1 else 's'} you chose to keep"
    as_asked = (
        f"{left_as_asked} model version{'' if left_as_asked == 1 else 's'} still in use, left in"
        " your account as you asked"
    )
    if waiting:
        more = f" {others} more kept on purpose {yours}." if others else ""
        if left_as_asked:
            more += f" Also {as_asked}."
        running = f" Also left running: {endpoints}." if chosen else ""
        finish_now = (
            " To finish without waiting for a model version and leave it in your account, add"
            " --keep-served-weights."
            if served and not args.keep_served_weights
            else ""
        )
        print(
            f"The audit is deleted, except {waiting} {'item' if waiting == 1 else 'items'} kept"
            f" while a run or an endpoint uses {'it' if waiting == 1 else 'them'} (kept above):"
            " once that run or endpoint is gone,"
            f" `dagnam audit delete {shlex.quote(str(audit_dir))}{dealt_with}` removes"
            f" {'it' if waiting == 1 else 'them'}.{finish_now}{more}{running}{by_hand}",
            file=sys.stderr,
        )
    elif left_as_asked:
        more = f" {others} more kept on purpose {yours}." if others else ""
        running = f" Also left running: {endpoints}." if chosen else ""
        print(
            f"The audit is deleted, except {as_asked} (kept above).{more}{running}{by_hand}",
            file=sys.stderr,
        )
    elif others and chosen:
        print(
            f"The audit is deleted. Left in place on purpose: {others}"
            f" {'item' if others == 1 else 'items'} {yours}, and {endpoints}, still running."
            f"{by_hand}",
            file=sys.stderr,
        )
    elif others:
        print(
            f"The audit is deleted, except {others} {'item' if others == 1 else 'items'} kept on"
            f" purpose {yours}.{by_hand}",
            file=sys.stderr,
        )
    elif chosen:
        print(
            f"The audit is deleted. {endpoints} {'was' if chosen == 1 else 'were'} left running"
            " (kept above).",
            file=sys.stderr,
        )
    else:
        print("Everything the audit created is deleted.", file=sys.stderr)
    retained_keys_note(audit_dir)


__all__ = ["cmd_audit_cancel", "cmd_audit_delete"]
