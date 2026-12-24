"""``audit delete`` never deletes a dataset or project that a run which is not the audit's uses."""

from __future__ import annotations

from pathlib import Path
from typing import override

import pytest
from tests.audit._cleanup import FakeCleanup

from dagnam._core.exceptions import APIError, DatasetNotFoundError
from dagnam._types import JsonObject, QueryValue
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.cleanup import cancel_audit, delete_audit
from dagnam.audit.state import (
    DELETE_WAITING_STATE,
    DELETED_STATE,
    AuditDeletedError,
    AuditState,
    StepState,
    load_state,
    save_state,
)


def _run(job_id: str = "job-hand", dataset_id: str = "ds-1") -> JsonObject:
    """A run of the project that reads ``dataset_id`` and carries no audit id."""
    return {
        "id": job_id,
        "project_id": "proj-1",
        "kind": "foundation",
        "audit_id": None,
        "inputs": [{"dataset_version_id": f"{dataset_id}-v2"}],
    }


def _state(audit_id: str | None = None) -> AuditState:
    """An audit with one run of its own and no create left unanswered."""
    state = AuditState(project_id="proj-1", audit_id=audit_id)
    state.workloads["w1"] = {
        CandidateKind.HEAD_TUNE: StepState(dataset_id="ds-1", training_job_id="job-1")
    }
    if audit_id is not None:
        state.unclaimed_ids = ["ds-1"]
    return state


def _platform(*runs: JsonObject, cls: type[FakeCleanup] = FakeCleanup) -> FakeCleanup:
    ids = [str(run["id"]) for run in runs]
    client = cls(job=["job-1", *ids], dataset=["ds-1"], project=["proj-1"])
    client.jobs = [*runs]
    return client


def _rows(receipt: JsonObject) -> dict[str, tuple[object, object]]:
    entries = receipt["entries"]
    assert isinstance(entries, list)
    return {
        str(row["kind"]): (row["status"], row.get("code"))
        for row in entries
        if isinstance(row, dict)
    }


KEPT_FOR_RUN = ("kept", "read_by_other_run")


def test_what_a_run_of_yours_uses_is_kept_named_and_taken_once_the_run_is_gone(
    tmp_path: Path,
) -> None:
    save_state(tmp_path, _state())
    client = _platform(_run())

    receipt = delete_audit(tmp_path, client)

    assert _rows(receipt)["dataset"] == KEPT_FOR_RUN
    assert _rows(receipt)["project"] == KEPT_FOR_RUN
    assert "(job-hand)" in str(receipt["entries"])
    assert (client.present["dataset"], client.present["project"]) == ({"ds-1"}, {"proj-1"})
    assert load_state(tmp_path).halted != DELETED_STATE
    assert load_state(tmp_path).kept_ids == []

    client.jobs, client.present["job"] = [], set()
    delete_audit(tmp_path, client)

    assert (client.present["dataset"], client.present["project"]) == (set(), set())
    assert load_state(tmp_path).halted == DELETED_STATE


def test_a_dataset_the_platform_refused_to_claim_is_kept_for_a_run_that_reads_it(
    tmp_path: Path,
) -> None:
    save_state(tmp_path, _state("audit-1"))
    client = _platform(_run())

    receipt = delete_audit(tmp_path, client)

    assert _rows(receipt)["dataset"] == KEPT_FOR_RUN
    assert client.present["dataset"] == {"ds-1"}
    assert load_state(tmp_path).halted != DELETED_STATE
    assert load_state(tmp_path).kept_ids == []

    client.jobs = []
    delete_audit(tmp_path, client)

    assert client.present["dataset"] == set()
    assert load_state(tmp_path).halted == DELETED_STATE


def test_a_run_on_your_own_data_in_the_project_keeps_the_project_only(tmp_path: Path) -> None:
    save_state(tmp_path, _state())
    client = _platform(_run(dataset_id="ds-mine"))

    receipt = delete_audit(tmp_path, client)

    assert _rows(receipt)["dataset"] == ("deleted", None)
    assert _rows(receipt)["project"] == KEPT_FOR_RUN


def test_the_audits_own_run_that_would_not_delete_is_not_called_yours(tmp_path: Path) -> None:
    save_state(tmp_path, _state())
    client = _platform()
    client.jobs = [_run("job-1")]
    client.sticky = {"job-1"}
    client.held_by_job = {"ds-1": "job-1"}

    rows = _rows(delete_audit(tmp_path, client))

    assert rows["dataset"][0] == "blocked"
    assert rows["project"] == ("kept", "project_held")


class _Unlistable(FakeCleanup):
    @override
    def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        raise APIError(500, "boom")

    @override
    def list_dataset_runs(self, dataset_id: str, *, cursor: str | None = None) -> JsonObject:
        raise APIError(500, "boom")


@pytest.mark.parametrize("audit_id", ["audit-1", None])
def test_nothing_the_run_list_cannot_show_unused_is_deleted(
    tmp_path: Path, audit_id: str | None
) -> None:
    save_state(tmp_path, _state(audit_id))
    client = _platform(cls=_Unlistable)

    receipt = delete_audit(tmp_path, client)

    assert _rows(receipt)["dataset"] == ("blocked", "runs_unread")
    assert "run the delete again" in str(receipt["entries"])
    assert client.present["dataset"] == {"ds-1"}
    assert load_state(tmp_path).halted != DELETED_STATE
    assert load_state(tmp_path).kept_ids == []


def test_a_deleted_project_that_still_lists_your_run_is_gone_and_the_delete_finishes(
    tmp_path: Path,
) -> None:
    save_state(tmp_path, _state())
    client = FakeCleanup(job=["job-1", "job-hand"])
    client.jobs = [_run(dataset_id="ds-mine")]

    receipt = delete_audit(tmp_path, client)

    assert _rows(receipt)["project"] == ("already_absent", None)
    assert load_state(tmp_path).halted == DELETED_STATE


def test_the_audits_own_run_that_was_stuck_is_tried_again_not_called_yours(tmp_path: Path) -> None:
    state = _state("audit-1")
    state.unclaimed_ids, state.claim_pending = [], True
    save_state(tmp_path, state)
    client = _platform(_run())
    client.jobs = [_run("job-1"), _run()]
    client.sticky = {"job-1"}

    assert _rows(delete_audit(tmp_path, client))["dataset"] == KEPT_FOR_RUN
    assert load_state(tmp_path).kept_ids == []

    client.jobs, client.sticky = [_run("job-1")], set()
    delete_audit(tmp_path, client)

    assert (client.present["job"], client.present["dataset"]) == ({"job-hand"}, set())
    assert load_state(tmp_path).halted == DELETED_STATE


@pytest.mark.parametrize("audit_id", ["audit-1", None])
def test_a_directory_waiting_on_your_run_is_not_cancelled_or_run_again(
    tmp_path: Path, audit_id: str | None
) -> None:
    save_state(tmp_path, _state(audit_id))
    client = _platform(_run())
    delete_audit(tmp_path, client)

    assert load_state(tmp_path).halted == DELETE_WAITING_STATE
    with pytest.raises(AuditDeletedError, match="once that run or endpoint is gone"):
        cancel_audit(tmp_path, client)


def test_the_project_stays_when_a_run_elsewhere_keeps_one_of_its_datasets(tmp_path: Path) -> None:
    save_state(tmp_path, _state())
    client = _platform({**_run(), "project_id": "proj-other"})

    receipt = delete_audit(tmp_path, client)

    assert _rows(receipt)["project"] == KEPT_FOR_RUN
    assert "something in it is kept for a run" in str(receipt["entries"])
    assert client.present["project"] == {"proj-1"}


def test_a_project_that_cannot_be_read_stays_kept_for_your_run(tmp_path: Path) -> None:
    save_state(tmp_path, _state())
    client = _platform(_run())
    client.unreadable = {"proj-1": APIError(500, "boom")}

    assert _rows(delete_audit(tmp_path, client))["project"] == KEPT_FOR_RUN
    assert client.present["project"] == {"proj-1"}


class _NoDataset(FakeCleanup):
    @override
    def list_dataset_runs(self, dataset_id: str, *, cursor: str | None = None) -> JsonObject:
        raise DatasetNotFoundError(dataset_id)


def test_a_dataset_gone_by_the_time_its_runs_are_listed_has_no_run_to_protect(
    tmp_path: Path,
) -> None:
    save_state(tmp_path, _state())
    client = _NoDataset(job=["job-1"], dataset=["ds-1"], project=["proj-1"])

    assert _rows(delete_audit(tmp_path, client))["dataset"] == ("deleted", None)
    assert load_state(tmp_path).halted == DELETED_STATE
