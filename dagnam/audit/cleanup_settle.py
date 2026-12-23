"""What a published audit's delete receipt leaves this client to record and to remove.

The platform walks an audit's resources once. What is left to this machine is recording its
decisions, deleting the ids it refused to claim, trying again a model version it kept because
something was using it, and removing the local files
(:func:`~dagnam.audit.cleanup.delete_audit` calls :func:`settle_delete`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dagnam.audit.cleanup_kinds import WEIGHTS_SERVED, CleanupClient
from dagnam.audit.cleanup_local import (
    forget_locally,
    not_created_here,
    receipt_rows,
    record_kept,
    write_receipt,
)
from dagnam.audit.cleanup_walk import remember, unclaimed_to_delete, waits_on, walk
from dagnam.audit.receipt_rows import KEPT, Verdict, blocked, decide
from dagnam.audit.serving import serving_here
from dagnam.audit.state import AuditState, save_state

SERVING_NOW = (
    "it may be serving now (or could not be read), so it was left in place: stop it with"
    " `dagnam audit cancel`, or delete it from its own page"
)


def settle_delete(
    audit_dir: Path,
    state: AuditState,
    receipt: Mapping[str, Any],
    client: CleanupClient,
    *,
    include_endpoints: bool = False,
    keep_served_weights: bool = False,
) -> dict[str, Any]:
    """Record a published delete's receipt: write it as sent, and remove local files iff it deleted.

    The platform says whether it deleted the audit (``audit_status``); one that sends none is the
    legacy shape, deleted when no row is left, and one that sends a status this client does not
    know is not deleted. ``halted`` means the platform is not done: NOTHING local is removed,
    and the command exits 1 so the next call finishes it. Once it did delete, what it refused
    to claim is deleted here (:func:`~dagnam.audit.cleanup_walk.unclaimed_to_delete`) and joins
    the receipt; what that walk cannot remove is recorded as kept (the audit is gone, so the
    directory is deleted all the same) -- unless something waits (:func:`~dagnam.audit.cleanup_walk.waits_on`):
    then only endpoints are given up, and the next delete tries the rest again. The platform walks
    a deleted audit once, so a model version it kept because it is in use (``weights_served``) is
    purged from here, by this delete and by every later one, and its row replaces the platform's.
    ``keep_served_weights`` leaves one that is still in use; a purge that fails is tried again
    either way. The other ids the platform kept are recorded in the state so no listing offers them
    as the audit's. A
    deployment it left behind keeps the keys that call it; local files that cannot be removed
    (a link) are rows of their own on the written receipt.
    """
    rows = receipt_rows(receipt)
    verdicts = {decide(row).verdict for row in rows}
    reported = receipt.get("audit_status")
    deleted = reported == "deleted" or (
        reported is None and not verdicts & {Verdict.LEFT, Verdict.UNKNOWN}
    )
    write_receipt(audit_dir, receipt)
    # The audit's own, kept only while in use. An older dagnam recorded one as kept even when its
    # delete had not finished, so that record does not stop the retry.
    served = {
        str(r.get("id"))
        for r in rows
        if r.get("kind") == "model_version"
        and r.get("status") == KEPT
        and r.get("code") == WEIGHTS_SERVED
    }
    # What the platform kept is on disk BEFORE the client's own network calls (the reads and
    # deletes below can be interrupted) and before any key or file goes: a replay the platform
    # answers with a 404, or `--already-deleted`, must still find it. The ids the audit never
    # created may be deleted by the walk below, so they are recorded after it, if still there.
    record_kept(state, rows, skip=not_created_here(rows) | served)
    save_state(audit_dir, state)
    extra: list[dict[str, Any]] = []
    walked: set[str] = set()
    if deleted:
        state.kept_ids = [i for i in state.kept_ids if i not in served]  # the walk skips those
        mine = unclaimed_to_delete(state, rows)
        mine["model_version"] += sorted(served)  # what used it may be gone by now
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
    record_kept(state, rows, skip=walked | served)
    remember(state, extra, client.identity)
    if not deleted:
        save_state(audit_dir, state)
        return dict(receipt)
    waits = waits_on(keep_served_weights)
    waiting = any(r.get("code") in waits for r in extra) or any(
        # A purge of a served version that failed is tried again too, under either flag.
        str(r.get("id")) in served and decide(r).verdict is Verdict.LEFT
        for r in extra
    )
    # A waiting directory stays open: what is left is tried again, not given up. An endpoint is
    # given up all the same: a later delete would refuse on it, and no cancel reaches it by then.
    state.kept_ids += [
        str(r.get("id"))
        for r in extra
        if decide(r).verdict is Verdict.LEFT
        and (not waiting or r.get("kind") == "deployment")
        and str(r.get("id")) not in state.kept_ids
    ]
    left = [r for r in rows if decide(r).verdict is Verdict.LEFT]
    stuck = [r for r in extra if decide(r).verdict is Verdict.LEFT]
    up = any(r.get("kind") == "deployment" for r in [*left, *stuck])
    save_state(audit_dir, state)  # the walked ids are settled: on disk before any key goes
    settled = not (left or (waiting and any(r.get("kind") != "deployment" for r in stuck)))
    local = forget_locally(audit_dir, state, keep_keys=up, settled=settled, waiting=waiting)
    # A version tried again here has one row: the walk's, not the platform's stored "kept".
    shown = [
        r
        for r in rows
        if not (deleted and r.get("kind") == "model_version" and str(r.get("id")) in served)
    ]
    full = {**receipt, "entries": [*shown, *extra, *local]}
    if extra or local:
        write_receipt(audit_dir, full)
    return full


__all__ = ["SERVING_NOW", "settle_delete"]
