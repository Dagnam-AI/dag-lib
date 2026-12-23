"""The deployment and training-job reads of the audit fakes (the run's platform and the cleanup ones)."""

from __future__ import annotations

from dagnam._core.exceptions import TrainingJobNotFoundError
from dagnam._types import JsonObject, QueryValue


class ListsDeployments:
    """``listed`` is what the platform holds; a test sets it before running."""

    listed: list[JsonObject]
    jobs: list[JsonObject]
    """The training jobs the job list answers; a fake with its own job read overrides it."""
    candidates_named: list[JsonObject]
    """The candidates the published audit's read names."""

    def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        """By the jobs' own columns: a deleted project's are listed too, as the platform does."""
        items: list[JsonObject] = [
            job
            for job in getattr(self, "jobs", [])
            if job.get("project_id") == filters.get("project_id")
            and filters.get("kind") in (None, job.get("kind"))
        ]
        return {"items": [*items], "next_cursor": None}

    def list_dataset_runs(self, dataset_id: str, *, cursor: str | None = None) -> JsonObject:
        """The jobs whose inputs name a version of the dataset (``<dataset id>-v<n>``)."""
        items: list[JsonObject] = [
            {"job_id": job["id"]}
            for job in getattr(self, "jobs", [])
            if f"'{dataset_id}-v" in str(job.get("inputs"))
        ]
        return {"items": [*items], "next_cursor": None}

    def get_audit(self, audit_id: str) -> JsonObject:
        """The published audit, naming in ``candidates`` what its workload's candidates hold."""
        candidates: list[JsonObject] = getattr(self, "candidates_named", [])
        return {"id": audit_id, "workloads": [{"candidates": [*candidates]}]}

    def get_training_job(self, job_id: str) -> JsonObject:
        for job in getattr(self, "jobs", []):
            if job.get("id") == job_id:
                return job
        raise TrainingJobNotFoundError(job_id)

    def list_deployments(
        self,
        *,
        project_id: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        items: list[JsonObject] = [
            row
            for row in getattr(self, "listed", [])
            if row.get("project_id") == project_id
            and (search is None or search in str(row.get("name")))
        ]
        return {"items": [*items], "next_cursor": None}
