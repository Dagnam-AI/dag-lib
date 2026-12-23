"""The walks this client makes itself: an unpublished audit's ids, and what a claim refused.

A published audit's resources belong to the platform's own cancel and delete; the only ids this
client walks are those of an audit with no platform record, and those the platform refused to
claim, because this directory made them before the audit existed. Each walk stops or deletes an
id, reads it back, and records a row. Three rules keep it from destroying what is not this
directory's: an id the walk or the platform marked kept (``kept_ids``) is never touched; a dataset
that a project this directory did not create uses is kept (``in_use_elsewhere``); a dataset or
project that a run which is not the audit's uses is kept until that run is gone
(:func:`~dagnam.audit.lost_run.other_run_row`), and a model version a deployment or a run uses
(the purge refuses it) until nothing uses it (:func:`waits_on`); and a walk in
which this key is not PROVEN to see the account proves nothing: not-found is what a key from
another account is told, and a walk that also lost an id to a 5xx cannot tell the two apart. Only
what the owner's account alone can produce is proof: this very key's earlier confirmation of a
deletion (same host and key), a deletion or a stop it just got a positive answer to, a version the
platform's own purge answered as kept, or a read of a recorded deployment or training run. A
project, dataset or model version may be public, so reading those, or finding a dataset in use
elsewhere, proves nothing. The caller's word that it is gone (``--already-deleted``) stands in
for the proof. An unproven walk changes nothing local and marks nothing.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

from dagnam_contracts.audit import CANCELLED_SCHEMA

from dagnam._core.exceptions import DagnamError, DatasetNotFoundError, ProjectNotFoundError
from dagnam.audit.cleanup_kinds import (
    IN_USE_ELSEWHERE,
    KINDS,
    STOPS,
    WEIGHTS_SERVED,
    CleanupClient,
    can_read,
    delete_one,
)
from dagnam.audit.cleanup_local import (
    SCHEMA,
    delete_again_command,
    forget_locally,
    live,
    now_iso,
    recorded_ids,
    settle_cancel,
    unanswered,
    unanswered_name,
    write_receipt,
)
from dagnam.audit.lost_run import READ_BY_OTHER_RUN, WAITS_FOR_RUNS, other_run_row
from dagnam.audit.never_served import version_endpoints
from dagnam.audit.receipt_rows import (
    ALREADY_ABSENT,
    DELETED,
    KEPT,
    NOT_ANSWERED,
    NOT_CREATED_HERE,
    STOPPED,
    Verdict,
    blocked,
    decide,
)
from dagnam.audit.serving import refuse_if_serving, serving_here
from dagnam.audit.state import AuditState

OWNER_ONLY_READS = frozenset({"deployment", "training_job"})
"""The kinds whose read answers only the owner's account (the rest can be public)."""
PROJECT_HELD = "project_held"
"""The ``code`` of the project row this client writes while something in it was not removed."""


def waits_on(keep_served_weights: bool) -> frozenset[str]:
    """The row codes a later delete asks about again.

    A purge refused because the version is in use may be for some hours (a run) or for good (a
    deployment the owner keeps), and the refusal does not say which: it is waited for unless the
    caller says to leave the version (``keep_served_weights``).
    """
    return WAITS_FOR_RUNS if keep_served_weights else WAITS_FOR_RUNS | {WEIGHTS_SERVED}


def proven(
    client: CleanupClient,
    state: AuditState,
    rows: list[dict[str, Any]],
    ids: dict[str, list[str]],
) -> bool:
    """Whether this walk's answers come from a key that sees the account the ids live in.

    Proof is a positive answer only the owner's account can get, never an absence: this very key
    (host and key) confirmed a deletion before; or a row says a delete, a stop or the platform's
    own purge answered with success or a keep; or a recorded deployment or training run reads
    back with a row. A read of a project, dataset or model version is not proof (they may be
    public), and neither is a dataset found in use elsewhere (another account may have linked
    it). Everything else -- every id not found, some not found and the rest a 5xx or a timeout --
    is what another account's key is told too.
    """
    if state.confirmed_gone and state.confirmed_by == client.identity:
        return True
    if any(_answered_positively(r) for r in rows):
        return True
    unresolved = {(str(r.get("kind")), str(r.get("id"))) for r in rows} - {
        (str(r.get("kind")), str(r.get("id"))) for r in rows if r.get("status") == ALREADY_ABSENT
    }
    return any(
        can_read(client, kind, item_id)
        for kind, found in ids.items()
        for item_id in found
        if (kind, item_id) in unresolved and kind in OWNER_ONLY_READS
    )


def _answered_positively(row: dict[str, Any]) -> bool:
    """A row only the owner's account can have: a delete or stop that succeeded, or a purge's keep.

    So is a keep for a listed run: a run list is the workspace's own. A keep from the platform's own purge (a version in use) is the owner's alone.
    The two keeps this client writes itself prove nothing: ``project_held`` and ``in_use_elsewhere``
    (the latter is read from links another account may have made).
    """
    status = row.get("status")
    own_keep = row.get("code") in (PROJECT_HELD, IN_USE_ELSEWHERE)
    return status in (DELETED, STOPPED) or (status == KEPT and not own_keep)


def none_visible(count: int, verb: str) -> dict[str, Any]:
    """The receipt of a walk that could not show its key sees the account: nothing was touched."""
    why = (
        f"this key could not be shown to see any of the {count} ids this directory recorded"
        " (they are all not found, or the rest could not be read): another account or host?"
        " If you know they are gone, `dagnam audit delete <dir> --already-deleted` clears this"
        " directory"
    )
    return unanswered(None, verb, why)


def cancel_unpublished(
    state: AuditState, client: CleanupClient, *, only: Collection[str] | None = None
) -> dict[str, Any]:
    """Stop every live run and endpoint the state records (those in ``only``, when given); the receipt.

    Every stop is tried and every outcome is a row, so one that fails never keeps the next from
    being tried. Only what stopped or was found gone is marked; a run that had already finished
    answers ``already_stopped`` and stays resumable. An endpoint is stopped when it reads as
    possibly serving NOW, whatever the state saved after an earlier cancel. An id marked kept is not stopped, and when
    no answer proves the key sees the owner's account nothing is marked (see the module docstring).
    """
    targets: list[tuple[str, str]] = []
    for step in state.all_steps():
        found = live(step)
        deployment = step.deployment_id
        # Saved as paused by an earlier cancel: the owner may have resumed it since, and the
        # delete reads the live status, so this must too or the refusal can never be cleared.
        if (
            deployment is not None
            and ("deployment", deployment) not in found
            and deployment not in state.kept_ids
            and (only is None or deployment in only)
            and serving_here(client, [deployment], unreadable_is_serving=True)
        ):
            found.append(("deployment", deployment))
        targets += [
            (kind, item_id)
            for kind, item_id in found
            if item_id not in state.kept_ids and (only is None or item_id in only)
        ]
    entries = [STOPS[kind](client, item_id) for kind, item_id in targets]
    ids: dict[str, list[str]] = {kind: [] for kind in STOPS}
    for kind, item_id in targets:
        ids[kind].append(item_id)
    if only is None and entries and not proven(client, state, entries, ids):
        return none_visible(len(entries), "cancel")
    settle_cancel(state, {"entries": entries})
    return {"schema": CANCELLED_SCHEMA, "deleted_at": now_iso(), "entries": entries}


def _used_elsewhere(client: CleanupClient, dataset_id: str, own_project: str | None) -> bool:
    """Whether a project other than ``own_project`` links ``dataset_id``; a bad answer raises.

    Whether a dataset is somebody's work is not a guess: anything but one whole list of project
    ids raises, and the caller keeps the dataset. A deleted project counts until it is purged:
    restoring it brings its links back.
    """
    listing = client.get_dataset_projects(dataset_id)
    items = listing.get("items")
    if not isinstance(items, list) or listing.get("next_cursor", "") is not None:
        raise TypeError("the dataset's projects were not one whole list")
    found: list[str] = []
    for item in items:
        project = item.get("project_id") if isinstance(item, dict) else None
        if not isinstance(project, str):
            raise TypeError("a project of the dataset had no project_id")
        found.append(project)
    return any(project != own_project for project in found)


def _kept(kind: str, item_id: str, code: str, reason: str) -> dict[str, Any]:
    return {"kind": kind, "id": item_id, "status": KEPT, "code": code, "reason": reason}


def walk(
    client: CleanupClient, ids: dict[str, list[str]], state: AuditState
) -> list[dict[str, Any]]:
    """Each id deleted and re-read, children first.

    A dataset another project uses is kept, not deleted, and so is a dataset or project that a
    run the audit does not record uses; one whose links or runs cannot be read is a ``blocked``
    row. The project stays while anything in it was not removed, or weights a deployment or a run
    still uses were kept.
    """
    own_jobs = recorded_ids(state)["training_job"]
    rows: list[dict[str, Any]] = []
    for kind, delete, get, absent in KINDS:
        for item_id in ids[kind]:
            row = None
            if kind == "dataset":
                row = _dataset_guard(client, item_id, state.project_id) or other_run_row(
                    client, kind, item_id, own_jobs
                )
            elif kind == "project":
                row = _project_guard(client, item_id, own_jobs, rows)
            rows.append(row or delete_one(client, kind, delete, get, absent, item_id))
    return rows


def _holds_project(row: dict[str, Any]) -> bool:
    return decide(row).verdict is Verdict.LEFT or row.get("code") == WEIGHTS_SERVED


def _project_guard(
    client: CleanupClient, item_id: str, own_jobs: list[str], rows: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The row of a project that stays, or that is gone although its runs are listed; else ``None``.

    A deleted project's runs are still listed, so a project about to be kept for one is read
    first: one that is not there is ``already_absent`` and waits for nothing.
    """
    if any(_holds_project(r) for r in rows):
        reason = "left in place: something in it was not removed or is still in use"
        return _kept("project", item_id, PROJECT_HELD, reason)
    row = other_run_row(client, "project", item_id, own_jobs)
    if row is None and any(r.get("code") == READ_BY_OTHER_RUN for r in rows):
        reason = "left in place: something in it is kept for a run that is not this audit's"
        row = _kept("project", item_id, READ_BY_OTHER_RUN, reason)
    if row is not None and row["code"] == READ_BY_OTHER_RUN:
        try:
            client.get_project(item_id)
        except ProjectNotFoundError:
            return {"kind": "project", "id": item_id, "status": ALREADY_ABSENT}
        except DagnamError:
            pass  # unreadable: the keep stands
    return row


def _dataset_guard(
    client: CleanupClient, item_id: str, own_project: str | None
) -> dict[str, Any] | None:
    """The row that keeps a dataset another project uses, or says its links could not be read.

    A dataset that is not there needs no link check: when the links cannot be read the dataset
    itself is read, and one that is gone is ``already_absent`` (what another account's key, or a
    host that answers not-found to everything, is told too), never a reason to guess.
    """
    try:
        if not _used_elsewhere(client, item_id, own_project):
            return None
    except (DagnamError, KeyError, TypeError) as exc:
        try:
            client.get_dataset_meta(item_id)
        except DatasetNotFoundError:
            return {"kind": "dataset", "id": item_id, "status": ALREADY_ABSENT}
        except (DagnamError, KeyError, TypeError):
            pass  # unreadable too: the links error below is the reason
        reason = f"could not check whether another project uses it: {exc}"
        return blocked("dataset", item_id, reason)
    reason = "linked to a project this directory did not create; left alone"
    return _kept("dataset", item_id, IN_USE_ELSEWHERE, reason)


def remember(state: AuditState, rows: list[dict[str, Any]], identity: str) -> None:
    """Record what a walk saw: ids it confirmed deleted, and datasets it left to their other users.

    What was confirmed is scoped to the identity that saw it. Only the keep is final (never
    touched again). A project kept for what is still in it is
    asked again, so it is not recorded.
    """
    gone = {str(r.get("id")) for r in rows if r.get("status") == DELETED}
    kept = {str(r.get("id")) for r in rows if r.get("code") == IN_USE_ELSEWHERE}
    if gone:
        if state.confirmed_by != identity:  # another key's record is no proof for this one
            state.confirmed_gone = []
        state.confirmed_by = identity
        state.confirmed_gone += sorted(gone - set(state.confirmed_gone))
    state.kept_ids += sorted(kept - set(state.kept_ids))


def still_listed_rows(
    state: AuditState, client: CleanupClient, audit_dir: Path
) -> list[dict[str, Any]]:
    """A ``blocked`` row for each endpoint still serving what a create that got no answer asked for.

    Matched on the version, not the name: an endpoint renamed since still bills.
    For ``--unanswered-dealt-with``: a purge the platform refuses because an endpoint serves the
    version is a ``kept`` row, which fails nothing, so the delete would end with that endpoint
    billing and its only record gone. A create that cannot be looked up is a row too.
    """
    again = delete_again_command(audit_dir)
    rows: list[dict[str, Any]] = []
    for step in state.all_steps():
        if (name := unanswered_name(step)) is None:
            continue
        try:
            found = version_endpoints(client, str(state.project_id), str(step.model_version_id))
        except DagnamError as exc:
            why = (
                f"the platform could not say whether this endpoint is still there ({exc}), so"
                f" nothing was deleted: run `{again}` again"
            )
            rows.append(blocked("deployment", name, why, NOT_ANSWERED))
            continue
        rows += [
            blocked(
                "deployment",
                found_id,
                "the platform still lists this endpoint, which serves the version a create that got"
                " no answer asked for, and it may be billing: run"
                f" `dagnam deployments delete {found_id}`, then `{again}`",
            )
            for found_id in found
        ]
    return rows


def delete_unpublished(
    audit_dir: Path,
    client: CleanupClient,
    state: AuditState,
    *,
    assume_gone: bool = False,
    include_endpoints: bool = False,
    keep_served_weights: bool = False,
) -> dict[str, Any]:
    """Delete every recorded id of an unpublished audit, write ``deleted.json``, then local files.

    Before the first destructive call every recorded endpoint is read, and one that may be
    serving stops the whole delete (:func:`~dagnam.audit.serving.refuse_if_serving`) unless
    ``include_endpoints``: nothing is deleted, no receipt is written, ``state.json`` stays.

    Each id is deleted and re-read expecting not-found; a refusal, a failure, or a delete that
    still reads back is that id's ``blocked`` row, never the end of the walk. A registry version
    goes through its own purge route (``blocked [platform_only]`` when the platform has none; a
    version a deployment or a run uses is kept), never through the registry entry
    around it. The local rows and keys go unless an endpoint is still up; the state is marked
    deleted only when nothing is left; with something kept while another run or a deployment uses
    it (:func:`waits_on`) it is marked as waiting instead. When no answer proves the key sees the owner's account
    (every id not found, say) the walk changes nothing local (see the module docstring) unless
    ``assume_gone``.
    """
    ids = recorded_ids(state)
    refuse_if_serving(client, ids["deployment"], include=include_endpoints)
    rows = walk(client, ids, state)
    if rows and not assume_gone and not proven(client, state, rows, ids):
        receipt = none_visible(len(rows), "delete")
        write_receipt(audit_dir, receipt)
        return receipt
    remember(state, rows, client.identity)
    receipt: dict[str, Any] = {"schema": SCHEMA, "deleted_at": now_iso(), "entries": rows}
    write_receipt(audit_dir, receipt)
    left = [r for r in rows if decide(r).verdict is Verdict.LEFT]
    up = any(r.get("kind") == "deployment" for r in left)
    unanswered_id = any(r.get("code") == NOT_ANSWERED for r in rows)
    waiting = any(r.get("code") in waits_on(keep_served_weights) for r in rows)
    local = forget_locally(
        audit_dir, state, keep_keys=up or unanswered_id, settled=not left, waiting=waiting
    )
    receipt = {**receipt, "audit_status": "halted" if left or local else "deleted"}
    if local:
        receipt["entries"] = [*rows, *local]
    write_receipt(audit_dir, receipt)
    return receipt


def unclaimed(state: AuditState) -> set[str]:
    """The ids the platform does not own for this audit: refused a claim, or never asked.

    A claim that was never answered (``claim_pending``) leaves everything an earlier unpublished
    run recorded in the same position as a refusal: this directory made it, the platform did not.
    An id marked kept is never among them.
    """
    if state.claim_pending:
        every = recorded_ids(state)
        mine = {i for kind, found in every.items() if kind != "project" for i in found}
    else:
        mine = set(state.unclaimed_ids)
    return mine - set(state.kept_ids)


def unclaimed_to_delete(state: AuditState, rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The ids the platform did not claim that are still this directory's to delete.

    Not the project; not an id the platform's own receipt has a row for under any code but
    "recorded, not created here": it answered for it, so it owns it (a resource the owner moved
    or linked is theirs, and what it deleted or found gone is settled -- a claim whose answer
    was lost leaves both in the unclaimed set).
    """
    owned = {str(r.get("id")) for r in rows if r.get("code") != NOT_CREATED_HERE}
    mine = unclaimed(state) - owned
    return {
        kind: [] if kind == "project" else [i for i in found if i in mine]
        for kind, found in recorded_ids(state).items()
    }


__all__ = [
    "cancel_unpublished",
    "delete_unpublished",
    "none_visible",
    "proven",
    "remember",
    "unclaimed",
    "unclaimed_to_delete",
    "waits_on",
    "walk",
]
