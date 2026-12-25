"""What the fake platform's endpoints read as, and what its cancel does with them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dagnam._core.exceptions import APIError
from dagnam._types import JsonArray, JsonObject

if TYPE_CHECKING:
    from tests.audit._platform import FakePlatform


def endpoint_status(platform: FakePlatform, deployment_id: str) -> str:
    """``paused``, ``deploying`` until a first rollout goes active, else ``running``."""
    if deployment_id in platform.paused:
        return "paused"
    first_rollout = deployment_id in platform.made and not (
        platform.revision_final == "active" and platform.rolled_out(deployment_id)
    )
    return "deploying" if first_rollout else "running"


def cancel_walk(platform: FakePlatform) -> JsonObject:
    """The walk's receipt: kept is left, a first rollout deleted, the rest stopped."""
    rows: JsonArray = [
        {"kind": "training_job", "id": i, "status": "stopped"} for i in platform.audit_jobs
    ]
    claimed = [r for _, entries in platform.claims for r in entries]
    for made in dict.fromkeys(str(r["id"]) for r in claimed if r["kind"] == "deployment"):
        row: JsonObject = {"kind": "deployment", "id": made}
        if made in platform.kept:
            row.update(status="kept", code="deployment_adopted")
        elif platform.status(made) == "deploying":
            platform.deleted.append(made)
            row.update(status="deleted", code="deleted")
        else:
            platform.paused.append(made)
            row.update(status="stopped")
        rows.append(row)
    return {"schema": "dagnam.audit.cancelled/1", "entries": rows}


def accept_cancel(platform: FakePlatform) -> JsonObject:
    """The real route answers an accepted job; the walk's receipt is read afterwards."""
    walk = platform.call_log.count("cancel_audit")  # no two walks write the same receipt
    platform.receipt = {**cancel_walk(platform), "walk": walk}
    return {"job_id": f"job-cancel-{walk}"}


def stored_receipt(platform: FakePlatform) -> JsonObject:
    """``GET .../receipt``: a 404 until a walk has written one."""
    if platform.receipt is None:
        raise APIError(404, "no receipt yet")
    return platform.receipt


def halt_status(platform: FakePlatform) -> JsonObject:
    """The audit read's status: a halt nobody published is the owner's cancel."""
    if not platform.audit_halted:
        return {"status": "running"}
    reason = platform.halts[-1][1] if platform.halts else "cancelled"
    return {"status": "halted", "halted_reason": reason}
