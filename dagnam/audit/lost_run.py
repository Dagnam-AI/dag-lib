"""A training run whose create got no answer: marked before the send, found again as a job.

Within a day a repeated create replays the first run, later it makes a second paid one, so a
marked candidate is never sent again while its project lists a run of its dataset version.
Only a job carrying this audit's own ``audit_id`` is ever recorded, and so cancelled or deleted:
any other run of that version may be one the user started by hand, and is only named.
The job is all a rerun, ``audit cancel`` and ``audit delete`` need: its id stops and deletes
it, and it answers the status, the charge and the pushed version.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Protocol

from dagnam._core.exceptions import APIError, DagnamError, DatasetNotFoundError
from dagnam._core.pagination import iter_items
from dagnam._types import JsonObject, JsonValue, QueryValue
from dagnam.audit.receipt_rows import KEPT, NOT_ANSWERED, blocked
from dagnam.audit.state import AuditState, StepState

RUN_REQUESTED = "requested"
"""``StepState.run_status`` from just before the create is sent until its answer is read."""
NOT_FOUND = 404


class JobListClient(Protocol):
    """The client methods that find a lost run."""

    def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        """``GET /v2/training/jobs``, one page."""
        ...

    def get_audit(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}``: its ``status`` and workloads; the uniform 404 once deleted."""
        ...


class RunListClient(JobListClient, Protocol):
    """The client methods that say which runs read a dataset or a project."""

    def list_dataset_runs(self, dataset_id: str, *, cursor: str | None = None) -> JsonObject:
        """``GET /v2/datasets/{id}/runs``, one page: every run that read it, by ``job_id``."""
        ...


def is_lost(step: StepState) -> bool:
    """Whether ``step`` asked for a run and no id of it reached this machine."""
    return step.run_status == RUN_REQUESTED and step.run_id is None and step.training_job_id is None


def lost_jobs(
    client: JobListClient, state: AuditState, step: StepState
) -> tuple[list[JsonObject], list[JsonObject]]:
    """``(own, others)``: the fine-tuning jobs on ``step``'s dataset version that no candidate records.

    ``own`` carry this audit's ``audit_id``, the one thing a run started by hand does not have;
    a local-only audit has none. A tagged job the published audit names on another candidate is
    the website's Retrain run, and is in neither list. When the create carried the audit's id
    (``step.run_tagged``) a job without it cannot be the lost one, and ``others`` is empty.
    """
    taken = {other.training_job_id for other in state.all_steps()}
    listed = _project_jobs(client, str(state.project_id), kind="foundation")
    own: list[JsonObject] = []
    others: list[JsonObject] = []
    for job in listed:
        if job.get("id") in taken or not _reads(job, str(step.version_id)):
            continue
        tagged = state.audit_id is not None and job.get("audit_id") == state.audit_id
        if tagged:
            own.append(job)
        elif not step.run_tagged:
            others.append(job)
    if own:
        elsewhere = _named_elsewhere(client.get_audit(str(state.audit_id)), step)
        own = [job for job in own if job.get("id") not in elsewhere]
    return own, others


def _project_jobs(
    client: JobListClient, project_id: str, **filters: QueryValue
) -> list[JsonObject]:
    """The project's training jobs; none for a project the platform does not find."""
    try:
        return list(
            iter_items(
                lambda cursor: client.list_training_jobs(
                    project_id=project_id, cursor=cursor, limit=100, **filters
                )
            )
        )
    except APIError as exc:
        if exc.status_code != NOT_FOUND:
            raise
        return []


def _reads(job: JsonObject, version_id: str) -> bool:
    inputs = job.get("inputs")
    return isinstance(inputs, list) and any(
        isinstance(source, dict) and source.get("dataset_version_id") == version_id
        for source in inputs
    )


def _named_elsewhere(audit: JsonObject, step: StepState) -> list[JsonValue]:
    """The job ids the published audit names on a candidate that is not ``step``'s."""
    workloads = audit.get("workloads")
    named: list[JsonValue] = []
    for workload in workloads if isinstance(workloads, list) else []:
        candidates = workload.get("candidates") if isinstance(workload, dict) else None
        named += [
            candidate.get("training_job_id")
            for candidate in (candidates if isinstance(candidates, list) else [])
            if isinstance(candidate, dict) and candidate.get("id") != step.published_candidate_id
        ]
    return named


def adopt_job(step: StepState, job: JsonObject) -> None:
    """Record ``job``, one of this audit's own (:func:`lost_jobs`), as ``step``'s run."""
    step.training_job_id = str(job["id"])
    status = job.get("status")
    step.run_status = status if isinstance(status, str) else "queued"
    charged = job.get("charged_credits")
    cost = job.get("credits_estimate_max") if charged is None else charged
    if isinstance(cost, int | float):
        step.training_cost_credits = float(cost)
    version = job.get("model_version_id")
    if isinstance(version, str):
        step.model_version_id = version


def several_runs(jobs: list[JsonObject]) -> str:
    """Why none of several runs of this audit is taken, and what to do about it."""
    return (
        "the create of this training run got no answer and the project lists more than one run"
        f" of this audit on its dataset version ({_ids(jobs)}), so dagnam cannot tell which to"
        " follow: cancel and delete those you do not want (`dagnam training cancel <id>`,"
        " `dagnam training delete <id>`), then run this again"
    )


def not_this_audits(jobs: list[JsonObject]) -> str:
    """Why a run without this audit's ``audit_id`` is only named, and what to do about it."""
    return (
        "the create of a training run got no answer, and the project lists a run of its dataset"
        f" version that does not carry this audit's id ({_ids(jobs)}). It may be one you started"
        " yourself, so dagnam does not take, cancel or delete it, and buys no second run while it"
        " is listed. If you do not want it, run `dagnam training cancel <id>` and `dagnam training"
        " delete <id>`. To keep it, `dagnam audit delete` with `--unanswered-dealt-with` leaves it,"
        " with the dataset it reads; a published audit then stays until that run is deleted"
    )


def _ids(jobs: list[JsonObject]) -> str:
    return ", ".join(str(job.get("id")) for job in jobs)


NOT_LISTED_YET = (
    "the create of a training run got no answer and no run of it is listed yet, so it may still"
    " appear and bill: run `dagnam audit cancel` again in a minute; if none is listed after a few"
    " minutes, nothing was started"
)

NOT_LISTED_BEFORE_DELETE = (
    "the create of a training run got no answer and no run of it is listed yet, so it may still"
    " appear, bill and need the audit's dataset: nothing was deleted. Wait a few minutes; if the"
    " project still lists no such run, nothing was started, and `dagnam audit delete` with"
    " `--unanswered-dealt-with` deletes the rest"
)

READ_BY_OTHER_RUN = "read_by_other_run"
"""The ``code`` of a dataset or project left in place for a run that is not this audit's."""
RUNS_UNREAD = "runs_unread"
"""The ``code`` of a dataset or project left because the runs that read it could not be listed."""
WAITS_FOR_RUNS = frozenset({READ_BY_OTHER_RUN, RUNS_UNREAD})
"""A row with one of these keeps the directory out of the deleted state: a later delete asks again."""


def other_run_row(
    client: RunListClient, kind: str, item_id: str, own: Collection[str]
) -> dict[str, Any] | None:
    """The row that keeps a dataset or project (``kind``) that a run not in ``own`` uses.

    ``own`` holds the job ids the audit records as its own. A run list that cannot be read is a
    ``blocked`` row: nothing is deleted that is not shown to be unused. A dataset or project the
    platform does not find has no run to protect.
    """
    try:
        if kind == "project":
            runs = [job.get("id") for job in _project_jobs(client, item_id)]
        else:
            listed = iter_items(lambda cursor: client.list_dataset_runs(item_id, cursor=cursor))
            runs = [run.get("job_id") for run in listed]
    except DatasetNotFoundError:
        return None
    except DagnamError as exc:
        reason = (
            f"the runs that use it could not be listed ({exc}), so it was not deleted: run the"
            " delete again"
        )
        return blocked(kind, item_id, reason, RUNS_UNREAD)
    others = [str(run) for run in runs if run not in own]
    if not others:
        return None
    reason = (
        f"used by a training run that is not this audit's ({', '.join(others)}), so it is left in"
        " place. To remove it, delete that run (`dagnam training cancel <id>`, `dagnam training"
        " delete <id>`), then run `dagnam audit delete` again"
    )
    return {
        "kind": kind,
        "id": item_id,
        "status": KEPT,
        "code": READ_BY_OTHER_RUN,
        "reason": reason,
    }


def adopt_lost_runs(
    client: JobListClient,
    state: AuditState,
    *,
    cancelling: bool = False,
    dealt_with: bool = False,
    assume_gone: bool = False,
) -> list[dict[str, Any]]:
    """Give every lost run of this audit's its job id before a cancel or a delete.

    Returns the ``blocked`` rows of what it cannot name as its own. ``cancelling`` also reports a
    run that is not listed yet, and so does a delete of a local-only audit (a published one's is
    the platform's to delete) unless ``dealt_with``. ``dealt_with`` is also the caller's word about
    the listed runs without this audit's id, which are then left alone (a delete keeps what they
    use: :func:`other_run_row`); ``assume_gone`` leaves those too, but says nothing about a run
    that is not listed. Several runs that all carry the id need no row: the platform's own cancel
    and delete take each.
    """
    rows: list[dict[str, Any]] = []
    for step in state.all_steps():
        if not is_lost(step):
            continue
        try:
            own, others = lost_jobs(client, state, step)
        except DagnamError as exc:
            reason = (
                "the create of a training run got no answer and the platform could not list the"
                f" project's runs ({exc}), so it may be billing: run this again"
            )
            rows.append(blocked("training_job", None, reason, NOT_ANSWERED))
            continue
        if len(own) == 1:
            adopt_job(step, own[0])
        elif own or (others and (dealt_with or assume_gone)):
            continue
        elif others:
            rows += [
                blocked("training_job", job.get("id"), not_this_audits([job])) for job in others
            ]
        elif cancelling:
            rows.append(blocked("training_job", None, NOT_LISTED_YET, NOT_ANSWERED))
        elif state.audit_id is None and not dealt_with:
            rows.append(blocked("training_job", None, NOT_LISTED_BEFORE_DELETE, NOT_ANSWERED))
    return rows


__all__ = [
    "NOT_LISTED_BEFORE_DELETE",
    "NOT_LISTED_YET",
    "READ_BY_OTHER_RUN",
    "RUNS_UNREAD",
    "RUN_REQUESTED",
    "WAITS_FOR_RUNS",
    "JobListClient",
    "RunListClient",
    "adopt_job",
    "adopt_lost_runs",
    "is_lost",
    "lost_jobs",
    "not_this_audits",
    "other_run_row",
    "several_runs",
]
