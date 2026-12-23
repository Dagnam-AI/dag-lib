"""A training run whose create got no answer: marked before the send, found again as a job.

Within a day a repeated create replays the first run, later it makes a second paid one, so a
marked candidate is never sent again while its project lists a run of its dataset version.
The job is all a rerun, ``audit cancel`` and ``audit delete`` need: its id stops and deletes
it, and it answers the status, the charge and the pushed version.
"""

from __future__ import annotations

from typing import Any, Protocol

from dagnam._core.exceptions import DagnamError
from dagnam._core.pagination import iter_items
from dagnam._types import JsonObject, QueryValue
from dagnam.audit.receipt_rows import NOT_ANSWERED, blocked
from dagnam.audit.state import AuditState, StepState

RUN_REQUESTED = "requested"
"""``StepState.run_status`` from just before the create is sent until its answer is read."""


class JobListClient(Protocol):
    """The one client method that finds a lost run."""

    def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        """``GET /v2/training/jobs``, one page."""
        ...


def is_lost(step: StepState) -> bool:
    """Whether ``step`` asked for a run and no id of it reached this machine."""
    return step.run_status == RUN_REQUESTED and step.run_id is None and step.training_job_id is None


def lost_jobs(client: JobListClient, state: AuditState, step: StepState) -> list[JsonObject]:
    """The project's fine-tuning jobs on ``step``'s dataset version that no candidate records."""
    taken = {other.training_job_id for other in state.all_steps()}
    listed = iter_items(
        lambda cursor: client.list_training_jobs(
            project_id=str(state.project_id), kind="foundation", cursor=cursor, limit=100
        )
    )
    return [
        job for job in listed if job.get("id") not in taken and _reads(job, str(step.version_id))
    ]


def _reads(job: JsonObject, version_id: str) -> bool:
    inputs = job.get("inputs")
    return isinstance(inputs, list) and any(
        isinstance(source, dict) and source.get("dataset_version_id") == version_id
        for source in inputs
    )


def adopt_job(state: AuditState, step: StepState, job: JsonObject) -> None:
    """Record ``job`` as ``step``'s run.

    A job the platform did not tag with this audit (asked before it was published) joins
    ``unclaimed_ids``, so ``audit cancel`` and ``audit delete`` handle it here.
    """
    job_id = str(job["id"])
    step.training_job_id = job_id
    status = job.get("status")
    step.run_status = status if isinstance(status, str) else "queued"
    charged = job.get("charged_credits")
    cost = job.get("credits_estimate_max") if charged is None else charged
    if isinstance(cost, int | float):
        step.training_cost_credits = float(cost)
    version = job.get("model_version_id")
    if isinstance(version, str):
        step.model_version_id = version
    if state.audit_id is not None and job.get("audit_id") != state.audit_id:
        state.unclaimed_ids.append(job_id)


def several_runs(jobs: list[JsonObject]) -> str:
    """Why none of several matching jobs is taken, and what to do about it."""
    ids = ", ".join(str(job.get("id")) for job in jobs)
    return (
        "the create of this training run got no answer and the project lists more than one run"
        f" of its dataset version ({ids}), so dagnam cannot tell which is its own: cancel and"
        " delete those you do not want (`dagnam training cancel <id>`, `dagnam training delete"
        " <id>`), then run this again"
    )


def adopt_lost_runs(client: JobListClient, state: AuditState) -> list[dict[str, Any]]:
    """Give every lost run its job id before a cancel or a delete; the rows of those not named."""
    rows: list[dict[str, Any]] = []
    for step in state.all_steps():
        if not is_lost(step):
            continue
        try:
            found = lost_jobs(client, state, step)
        except DagnamError as exc:
            reason = (
                "the create of a training run got no answer and the platform could not list the"
                f" project's runs ({exc}), so it may be billing: run this again"
            )
            rows.append(blocked("training_job", None, reason, NOT_ANSWERED))
            continue
        if len(found) == 1:
            adopt_job(state, step, found[0])
        else:
            rows += [blocked("training_job", job.get("id"), several_runs(found)) for job in found]
    return rows


__all__ = [
    "RUN_REQUESTED",
    "JobListClient",
    "adopt_job",
    "adopt_lost_runs",
    "is_lost",
    "lost_jobs",
    "several_runs",
]
