"""One artifact at a time: delete it or stop it, and say what happened as a receipt row.

This is the walk of an UNPUBLISHED audit only (``audit_id`` is ``None``: ``--local-only``, or
a run that never reached ``create_audit``). A published audit's resources are touched by the
platform's own delete and cancel routes and by nothing here
(:mod:`dagnam.audit.cleanup`). :data:`KINDS` says how one id of each kind is deleted and how
its absence is confirmed, :data:`STOPS` how a live one is stopped, and :func:`delete_one`
turns either outcome into a row -- never an exception, so one artifact the platform keeps or
fails on does not cost the receipt for every other one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from contextlib import suppress
import json
from typing import Any, Protocol, TypeGuard

from dagnam._core.client.common import short_error_text
from dagnam._core.exceptions import (
    APIError,
    ArchitectureVersionNotFoundError,
    DagnamError,
    DatasetNotFoundError,
    DeploymentNotFoundError,
    ModelNotFoundError,
    ProjectNotFoundError,
    TrainingJobNotFoundError,
    TrainingStateError,
    VersionKeptError,
)
from dagnam._types import JsonObject
from dagnam.audit.never_served import EndpointClient, delete_never_served, pause_unconfirmed
from dagnam.audit.receipt_rows import ALREADY_STOPPED, NOT_ANSWERED, PLATFORM_ONLY, blocked
from dagnam.audit.steps import CONFLICT_STATUS

JOB_ENDED = "job_not_cancellable"
"""The refusal of a cancel for a job that already ended."""
METHOD_NOT_ALLOWED = 405
"""The platform's answer to cancelling a run that already ended: a refusal, not a failure."""
PAUSED_STATUSES = frozenset({"paused", "stopped"})
STOPPED = "stopped"
"""A cancel's receipt status for a run it cancelled or a deployment it paused (the server's word)."""
NOT_FOUND_ON_DELETE = "the delete answered not found, but the id still reads back"
"""The reason on an id whose delete said it is not there and whose re-read finds it."""
STILL_THERE = "the platform reported the delete done, but the id still reads back"
"""The reason on an id whose delete answered success and whose re-read still finds it."""


class CleanupBlockedError(DagnamError):
    """The platform refused a delete; the message is the reason put in the receipt."""


class PlatformOnlyError(CleanupBlockedError):
    """The platform has no route this client can use for it; only the platform can remove it."""


class CleanupClient(EndpointClient, Protocol):
    """The ``DagnamClient`` methods deletion drives; a fake implements these and no more."""

    @property
    def identity(self) -> str:
        """Who the client asks as (host and key, digested): what a walk's memory is scoped to."""
        ...

    def cancel_audit(self, audit_id: str) -> JsonObject:
        """``POST /v2/audits/{id}/cancel``: accepted; the platform's own walk writes a receipt."""
        ...

    def delete_audit(self, audit_id: str, *, include_endpoints: bool = False) -> JsonObject:
        """``DELETE /v2/audits/{id}``: accepted like a cancel, or the stored receipt."""
        ...

    def get_audit_receipt(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}/receipt``: the latest receipt; a 404 until one exists."""
        ...

    def cancel_training_job(self, job_id: str) -> JsonObject:
        """``POST /v2/training/jobs/{id}/cancel``; an ended job is ``job_not_cancellable``."""
        ...

    def pause_deployment(self, deployment_id: str) -> JsonObject:
        """``POST /v2/deployments/{id}/pause``; raises ``DeploymentStateError`` when it cannot."""
        ...

    def get_model_version(self, version_id: str) -> JsonObject:
        """``GET /v2/registry/versions/{id}``; raises ``ModelNotFoundError``."""
        ...

    def purge_model_version(self, version_id: str) -> JsonObject | None:
        """``DELETE /v2/registry/versions/{id}``: this one version's weights, never its entry.

        Idempotent; answers one receipt row, refuses (409) a version a deployment serves.
        """
        ...

    def get_training_job(self, job_id: str) -> JsonObject:
        """``GET /v2/training/jobs/{id}``; raises ``TrainingJobNotFoundError``."""
        ...

    def bulk_delete_training_jobs(self, job_ids: list[str]) -> JsonObject:
        """``POST /v2/training/jobs/delete``; ``{"deleted": [id], "refused": [{"id", "code"}]}``."""
        ...

    def get_dataset_meta(self, dataset_id: str, version: str | None = None) -> JsonObject:
        """``GET /v2/datasets/{id}/meta``; raises ``DatasetNotFoundError``."""
        ...

    def delete_dataset(self, dataset_id: str) -> None:
        """``DELETE /v2/datasets/{id}``."""
        ...

    def get_project(self, project_id: str) -> JsonObject:
        """``GET /v2/projects/{id}``; raises ``ProjectNotFoundError``."""
        ...

    def list_projects(self, **filter_params: str | int) -> JsonObject | str | None:
        """``GET /v2/projects``: ``{"items", "total", "next_cursor"}``, ``limit`` and ``cursor``."""
        ...

    def get_project_datasets(self, project_id: str) -> JsonObject:
        """``GET /v2/projects/{id}/datasets``: the project's datasets grouped by role."""
        ...

    def delete_project(self, project_id: str) -> None:
        """``DELETE /v2/projects/{id}``."""
        ...


def _purge_version(client: CleanupClient, version_id: str) -> JsonObject | None:
    """A version is purged through its own route, never by deleting the registry entry around it.

    A platform without the route answers 404 (or 405), which is also how a version that is
    gone answers: the re-read tells them apart. One that still reads is a version only the
    platform can remove, and is reported so (:class:`PlatformOnlyError`).
    """
    try:
        return client.purge_model_version(version_id)
    except VersionKeptError as exc:
        return _kept_row(version_id, exc.row)
    except (ModelNotFoundError, APIError) as exc:
        if isinstance(exc, APIError) and exc.status_code != METHOD_NOT_ALLOWED:
            raise
        _read_version(client, version_id)  # gone: raises its not-found, which says so
        raise PlatformOnlyError(
            f"this platform has no route to remove version {version_id}: remove it on the website"
        ) from None


def _kept_row(version_id: str, detail: Mapping[str, object]) -> JsonObject:
    """The ``kept`` row for a purge the platform refused because a live endpoint serves the version.

    ``detail`` is the platform's own decision (``status: kept``, read from the response by the
    client): the version is not this audit's to remove, so it is ``kept`` -- never ``blocked`` --
    and an unpublished delete finishes around it.
    """
    reason = _words(str(detail.get("message") or detail.get("reason") or WEIGHTS_SERVED))
    code = short_error_text(str(detail.get("code") or detail.get("error") or WEIGHTS_SERVED))
    return {
        "kind": "model_version",
        "id": version_id,
        "status": "kept",
        "code": code,
        "reason": reason,
    }


def _read_version(client: CleanupClient, version_id: str) -> JsonObject:
    """The version's row, or its not-found.

    A purged row that still reads (``revoked``) is NOT gone: the platform's own purge answer
    says whether the weights went.
    """
    return client.get_model_version(version_id)


def _delete_training_job(client: CleanupClient, job_id: str) -> None:
    """A job is deleted through the bulk route (the platform has no per-job ``DELETE``).

    This is what frees the dataset: the run specification the audit submitted points at the job
    and at the dataset version, so while the job stands the dataset delete is refused. The route
    answers 200 with a per-id ``refused`` list rather than a status code, so a refusal surfaces
    here as :class:`CleanupBlockedError` carrying the server's own codes; ``not_found`` is left to
    the re-read.

    So a run still going is cancelled first: refused, it would go on training -- and billing --
    until its time bound. A run that already ended refuses the cancel, which is nothing to stop.
    """
    with suppress(APIError):
        client.cancel_training_job(job_id)
    refused = client.bulk_delete_training_jobs([job_id]).get("refused")
    if not isinstance(refused, list):
        raise TypeError("the job delete answered no `refused` list")
    stayed = [r for r in refused if not (isinstance(r, dict) and r.get("code") == "not_found")]
    if stayed:
        raise CleanupBlockedError(f"the platform refused the delete: {json.dumps(stayed)}")


type Delete = Callable[[CleanupClient, str], object]
GONE_STATUSES = frozenset({"deleted", "already_absent"})
"""The statuses of a platform's own answer to a delete that settle the id without a re-read."""
PROJECT_PAGES = 100
"""The most pages of the owner's projects read when looking for where a dataset is linked."""
IN_USE_ELSEWHERE = "in_use_elsewhere"
"""The ``code`` of a dataset left alone because a project this directory did not create uses it."""
WEIGHTS_SERVED = "weights_served"
"""The ``code`` of a version a live endpoint serves: the purge refuses (409) and keeps it."""
type Get = Callable[[CleanupClient, str], JsonObject]
type Stop = Callable[[CleanupClient, str], dict[str, Any]]

KINDS: tuple[tuple[str, Delete, Get, type[DagnamError]], ...] = (
    (
        "deployment",
        lambda c, i: c.delete_deployment(i),
        lambda c, i: c.get_deployment(i),
        DeploymentNotFoundError,
    ),
    (
        "model_version",
        _purge_version,
        _read_version,
        ModelNotFoundError,
    ),
    (
        "training_job",
        _delete_training_job,
        lambda c, i: c.get_training_job(i),
        TrainingJobNotFoundError,
    ),
    (
        "dataset",
        lambda c, i: c.delete_dataset(i),
        lambda c, i: c.get_dataset_meta(i),
        DatasetNotFoundError,
    ),
    (
        "project",
        lambda c, i: c.delete_project(i),
        lambda c, i: c.get_project(i),
        ProjectNotFoundError,
    ),
)
"""Deletion order (children before the project): kind, delete, re-read, its not-found error.

The training job sits before the dataset because it is what references it: a
dataset a run names cannot be deleted while that run exists. The run itself
needs no entry -- it is the job's ``ON DELETE CASCADE`` child.
"""
BY_KIND = {kind: (delete, get, absent) for kind, delete, get, absent in KINDS}
"""The same, by kind."""


_ANSWERS = (DagnamError, KeyError, TypeError)
"""What a platform answer can raise here: the client's own errors, and a body of the wrong shape.

A walk that has to finish and write its receipt cannot let a reply with a missing
field or a non-object body end it, whichever reader tripped on it.
"""


NO_REASON = "the platform gave no reason"
"""What a receipt says when the platform answered with an empty message."""


def _words(text: str) -> str:
    """Platform words as a receipt carries them: capped, and never empty."""
    return short_error_text(text) or NO_REASON


def _say(exc: Exception) -> str:
    """An error as a receipt says it: the client's own message, else what was raised."""
    return _words(str(exc) if isinstance(exc, DagnamError) else repr(exc))


def _reason(exc: Exception, refusal: int = CONFLICT_STATUS) -> str:
    """What the receipt says an id was kept for: the platform's own words when it refused."""
    if isinstance(exc, APIError) and exc.status_code == refusal:
        return _words(exc.message)
    return _say(exc)


def _project_page(client: CleanupClient, cursor: str | None) -> tuple[list[Any], str | None, int]:
    """One page of the owner's projects, oldest first: ``(items, next_cursor, total)``; a bad shape raises."""
    params: dict[str, str | int] = {"limit": 100, "sort_by": "created_at", "order": "asc"}
    if cursor is not None:
        params["cursor"] = cursor
    try:
        listing = client.list_projects(**params)
    except ArchitectureVersionNotFoundError:  # the client's name for a 404 with no project id
        raise APIError(404, "GET /v2/projects answered not found") from None
    if not isinstance(listing, dict):
        raise TypeError("the project list was not an object")
    items, total = listing.get("items"), listing.get("total")
    following = listing.get("next_cursor", "")
    if (
        not isinstance(items, list)
        or not _is_count(total)
        or not (following is None or (isinstance(following, str) and following))
    ):
        raise TypeError("the project list had no `items` list, `next_cursor` or integer `total`")
    return items, following, total


def _is_count(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def datasets_in_other_projects(client: CleanupClient, own_project: str | None) -> set[str]:
    """Every dataset id linked to a project of the owner's that this directory did not create.

    A dataset resource carries no list of the projects it is linked to, so the owner's projects
    are listed (a page of 100 at a time, oldest first so that touching a project does not move it
    between pages, at most :data:`PROJECT_PAGES`) and each one's datasets read. Whether a dataset
    is somebody's work is not a guess: any answer of the wrong shape (no ``items`` list, no
    ``next_cursor`` or integer ``total``, a role that is not a list, an entry with no id), a read that
    fails, a list longer than the bound, and a list whose ``total`` is not the same on every
    page and again on a last read of the first one (a project was made or deleted during the
    walk, so one may have been skipped) all raise, and the caller keeps the dataset.
    """
    found: set[str] = set()
    first_total: int | None = None
    cursor: str | None = None
    for _ in range(PROJECT_PAGES):
        items, cursor, total = _project_page(client, cursor)
        first_total = total if first_total is None else first_total
        if total != first_total:
            raise TypeError("the owner's projects changed while they were being listed")
        for project in items:
            if not isinstance(project, dict):
                raise TypeError("a project in the list was not an object")
            if str(project["id"]) != own_project:
                found |= _dataset_ids(client.get_project_datasets(str(project["id"])))
        if cursor is None:
            if _project_page(client, None)[2] != first_total:
                raise TypeError("the owner's projects changed while they were being listed")
            return found
    raise TypeError(f"the owner has more than {PROJECT_PAGES} pages of projects")


def _dataset_ids(grouped: JsonObject) -> set[str]:
    """The ids in a project's datasets grouped by role; a malformed group raises."""
    found: set[str] = set()
    for role, items in grouped.items():
        if not isinstance(items, list):
            raise TypeError(f"the datasets of role {role!r} were not a list")
        if role == "unavailable":  # bare ids: linked, though the owner can no longer read them
            if not all(isinstance(item, str) for item in items):
                raise TypeError("an unavailable dataset was not an id")
            found.update(str(item) for item in items)
            continue
        for item in items:
            if not isinstance(item, dict):
                raise TypeError(f"a dataset of role {role!r} was not an object")
            found.add(str(item["id"]))
    return found


def delete_one(
    client: CleanupClient,
    kind: str,
    delete: Delete,
    get: Get,
    absent: type[DagnamError],
    item_id: str,
) -> dict[str, Any]:
    """One id's receipt row: ``deleted``, ``already_absent``, or ``blocked`` with a reason.

    Nothing the platform answers raises out of here. A refusal arrives as
    whatever the client maps it to -- a 409 is an ``APIError`` on a dataset and
    a ``DeploymentStateError`` on a deployment -- and a failure as a 5xx or a
    dead connection; either is a ``blocked`` row carrying it, and so is a
    delete that reported success for an id that still reads back. One id never
    costs the receipt for every other one, nor the cancel of a run that is
    still billing; ``state.json`` keeps the id and the next ``audit delete``
    retries it. The re-read still decides: a refusal for an id that is in fact
    gone is ``already_absent``, not ``blocked``.
    """
    item: dict[str, Any] = {"kind": kind, "id": item_id}
    reason: str | None = None
    try:
        answer = delete(client, item_id)
    except absent:
        # One not-found is one answer: the read below is the second, and both must agree.
        reason = NOT_FOUND_ON_DELETE
    except PlatformOnlyError as exc:
        return blocked(kind, item_id, str(exc), PLATFORM_ONLY)
    except _ANSWERS as exc:
        reason = _reason(exc)
    else:
        status = answer.get("status") if isinstance(answer, dict) else None
        if status in GONE_STATUSES:  # the platform's own receipt row for this one id
            return {**item, "status": status}
        if status == "kept" and isinstance(answer, dict):  # the owner uses it: not ours to remove
            return {**item, **answer}
    try:
        get(client, item_id)
    except absent:
        return {**item, "status": "already_absent" if reason else "deleted"}
    except _ANSWERS as exc:
        # Neither the delete nor the read answered: this id's state is not known, which is not
        # the same as a refusal (the platform said no) and must not release local keys or rows.
        reason = reason or f"the delete could not be confirmed: {_say(exc)}"
        return blocked(kind, item_id, reason, NOT_ANSWERED)
    return blocked(kind, item_id, reason or STILL_THERE)


def can_read(client: CleanupClient, kind: str, item_id: str) -> bool:
    """Whether the platform answered a read of this id with a row: the account is seen to hold it."""
    try:
        BY_KIND[kind][1](client, item_id)
    except _ANSWERS:
        return False
    return True


def _stop_job(client: CleanupClient, job_id: str) -> dict[str, Any]:
    """Cancel one run: ``stopped``, ``stopped [already_stopped]``, ``already_absent`` or ``blocked``.

    A run that already ended refuses with ``job_not_cancellable``: it is ``already_stopped``, which marks nothing, so a
    finished run stays resumable. Any other failure (a 5xx, a dead connection) is a ``blocked``
    row, so one run that cannot be stopped never keeps the next one running.
    """
    row: dict[str, Any] = {"kind": "training_job", "id": job_id}
    try:
        client.cancel_training_job(job_id)
    except TrainingJobNotFoundError:
        return {**row, "status": "already_absent"}
    except TrainingStateError as exc:
        if exc.reason == JOB_ENDED:
            return {**row, "status": STOPPED, "code": ALREADY_STOPPED}
        return blocked("training_job", job_id, _say(exc))
    except APIError as exc:
        return blocked("training_job", job_id, _say(exc))
    except _ANSWERS as exc:
        return blocked("training_job", job_id, _say(exc))
    return {**row, "status": STOPPED}


def _stop_deployment(client: CleanupClient, deployment_id: str) -> dict[str, Any]:
    """Pause one deployment: ``stopped``, ``deleted``, ``already_absent`` or ``blocked`` with why.

    One still on its first rollout cannot be paused and is deleted; never a raise.
    """
    row: dict[str, Any] = {"kind": "deployment", "id": deployment_id}
    try:
        client.pause_deployment(deployment_id)
    except DeploymentNotFoundError:
        return {**row, "status": "already_absent"}
    except _ANSWERS as exc:
        if _has_status(
            client, deployment_id, PAUSED_STATUSES
        ):  # the owner paused it already: nothing to stop
            return {**row, "status": STOPPED, "code": ALREADY_STOPPED}
        try:
            if delete_never_served(client, deployment_id):
                return {**row, "status": "deleted"}
        except DeploymentNotFoundError:
            return {**row, "status": "already_absent"}
        except _ANSWERS as failed:
            return blocked("deployment", deployment_id, _say(failed))
        if _has_status(
            client, deployment_id, {"failed"}
        ):  # nothing runs: as the platform counts it
            return {**row, "status": STOPPED, "code": ALREADY_STOPPED}
        return blocked("deployment", deployment_id, _say(exc))
    if why := pause_unconfirmed(client, deployment_id):
        return blocked("deployment", deployment_id, why)
    return {**row, "status": STOPPED}


def _has_status(client: CleanupClient, deployment_id: str, statuses: Set[str]) -> bool:
    """Whether the endpoint itself says it is in one of ``statuses`` (read back after a refusal)."""
    try:
        return client.get_deployment(deployment_id).get("status") in statuses
    except _ANSWERS:
        return False


STOPS: dict[str, Stop] = {"training_job": _stop_job, "deployment": _stop_deployment}
"""How a live artifact of each kind is stopped: a run is cancelled, a deployment paused."""

__all__ = [
    "BY_KIND",
    "IN_USE_ELSEWHERE",
    "JOB_ENDED",
    "KINDS",
    "STILL_THERE",
    "STOPPED",
    "STOPS",
    "CleanupBlockedError",
    "CleanupClient",
    "PlatformOnlyError",
    "can_read",
    "datasets_in_other_projects",
    "delete_one",
]
