"""``audit delete`` comes back for weights that were in use, and always has a way to finish."""

from __future__ import annotations

from pathlib import Path
from typing import override

import pytest
from tests.audit import _receipts as r
from tests.audit._cleanup import FakeCleanup, as_cleanup_client
from tests.audit._scans import labels, scan

from dagnam._core.exceptions import APIError, VersionKeptError
from dagnam._types import JsonObject
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.cleanup import delete_audit, receipt_rows
from dagnam.audit.state import (
    DELETE_WAITING_STATE,
    DELETED_STATE,
    AuditDeletedError,
    AuditState,
    StepState,
    load_state,
    save_state,
)

IN_USE = VersionKeptError({"status": "kept", "code": "weights_served", "message": "in use"})


def _state(audit_id: str | None) -> AuditState:
    state = AuditState(project_id="proj-1", audit_id=audit_id)
    state.workloads["w1"] = {
        CandidateKind.HEAD_TUNE: StepState(
            dataset_id="ds-1", training_job_id="job-1", model_version_id="mv-1"
        )
    }
    return state


def _platform(cls: type[FakeCleanup] = FakeCleanup) -> FakeCleanup:
    """``mv-1`` is in use; a published delete answers its stored receipt, the same every time."""
    client = cls(model=["mv-1"], job=["job-1"], dataset=["ds-1"], project=["proj-1"])
    client.purge_errors = {"mv-1": IN_USE}
    client.server_receipt = r.designed(
        r.row("training_job", "job-1", "deleted"), r.WEIGHTS_SERVED_ROW
    )
    return client


def _delete(audit_dir: Path, client: FakeCleanup, *, keep: bool = False) -> list[JsonObject]:
    receipt = delete_audit(audit_dir, as_cleanup_client(client), keep_served_weights=keep)
    return [row for row in receipt_rows(receipt) if row["kind"] == "model_version"]


@pytest.mark.parametrize("audit_id", ["audit-1", None])
def test_weights_in_use_are_waited_for_and_removed_once_free(
    tmp_path: Path, audit_id: str | None
) -> None:
    save_state(tmp_path, _state(audit_id))
    client = _platform()

    (row,) = _delete(tmp_path, client)

    assert (row["status"], row["code"]) == ("kept", "weights_served")
    assert load_state(tmp_path).halted == DELETE_WAITING_STATE
    assert load_state(tmp_path).kept_ids == []

    client.purge_errors = {}
    (row,) = _delete(tmp_path, client)

    assert row["status"] == "deleted"
    assert client.present["model"] == set()
    assert load_state(tmp_path).halted == DELETED_STATE
    if audit_id is None:
        assert client.present["project"] == set()


@pytest.mark.parametrize("audit_id", ["audit-1", None])
def test_weights_in_use_for_good_are_left_when_asked_and_the_delete_finishes(
    tmp_path: Path, audit_id: str | None
) -> None:
    save_state(tmp_path, _state(audit_id))
    client = _platform()
    _delete(tmp_path, client)

    (row,) = _delete(tmp_path, client, keep=True)

    assert (row["status"], row["code"]) == ("kept", "weights_served")
    assert client.present["model"] == {"mv-1"}
    assert load_state(tmp_path).halted == DELETED_STATE


@pytest.mark.parametrize("audit_id", ["audit-1", None])
def test_the_flag_still_removes_weights_that_are_free(tmp_path: Path, audit_id: str | None) -> None:
    save_state(tmp_path, _state(audit_id))
    client = _platform()
    client.purge_errors = {}

    (row,) = _delete(tmp_path, client, keep=True)

    assert row["status"] == "deleted"
    assert load_state(tmp_path).halted == DELETED_STATE


@pytest.mark.parametrize("keep", [False, True])
def test_a_retried_purge_that_fails_is_not_given_up(tmp_path: Path, keep: bool) -> None:
    save_state(tmp_path, _state("audit-1"))
    client = _platform()
    client.purge_errors = {"mv-1": APIError(500, "boom")}
    client.unreadable = {"mv-1": APIError(500, "boom")}

    (row,) = _delete(tmp_path, client, keep=keep)

    assert row["status"] == "blocked"
    assert load_state(tmp_path).halted is None
    assert load_state(tmp_path).kept_ids == []

    client.purge_errors, client.unreadable = {}, {}
    _delete(tmp_path, client, keep=keep)

    assert client.present["model"] == set()
    assert load_state(tmp_path).halted == DELETED_STATE


def test_nothing_is_purged_while_the_platform_has_not_finished(tmp_path: Path) -> None:
    save_state(tmp_path, _state("audit-1"))
    client = _platform()
    client.server_receipt = r.designed(r.WEIGHTS_SERVED_ROW, status="halted")

    _delete(tmp_path, client)

    assert ("purge_model_version", "mv-1") not in client.call_log
    assert load_state(tmp_path).kept_ids == []


def test_a_version_an_older_dagnam_marked_kept_is_tried_again(tmp_path: Path) -> None:
    """An older delete recorded it as kept although it had not finished."""
    state = _state("audit-1")
    state.kept_ids = ["mv-1"]
    save_state(tmp_path, state)
    client = _platform()
    client.purge_errors = {}

    _delete(tmp_path, client)

    assert client.present["model"] == set()
    assert load_state(tmp_path).kept_ids == []
    assert load_state(tmp_path).halted == DELETED_STATE


class _Resumed(FakeCleanup):
    """The owner resumes the endpoint while the platform walks."""

    @override
    def delete_audit(self, audit_id: str, *, include_endpoints: bool = False) -> JsonObject:
        self.statuses["dep-1"] = "running"
        return super().delete_audit(audit_id, include_endpoints=include_endpoints)


def test_an_endpoint_left_while_waiting_does_not_refuse_the_next_delete(tmp_path: Path) -> None:
    state = _state("audit-1")
    state.workloads["w1"][CandidateKind.HEAD_TUNE].deployment_id = "dep-1"
    state.unclaimed_ids = ["dep-1"]
    save_state(tmp_path, state)
    client = _platform(_Resumed)
    client.present["deployment"] = {"dep-1"}

    delete_audit(tmp_path, as_cleanup_client(client))

    assert load_state(tmp_path).kept_ids == ["dep-1"]

    client.purge_errors = {}
    delete_audit(tmp_path, as_cleanup_client(client))

    assert client.present["deployment"] == {"dep-1"}  # left as it is, to be removed by hand
    assert client.present["model"] == set()
    assert load_state(tmp_path).halted == DELETED_STATE


def test_a_waiting_directory_takes_no_new_scan(tmp_path: Path) -> None:
    save_state(tmp_path, AuditState(halted=dict(DELETE_WAITING_STATE)))

    with pytest.raises(AuditDeletedError, match="new --out"):
        scan(tmp_path, {"w1": labels(5)}, force=True)

    assert not (tmp_path / "scan-report.json").exists()
    assert not (tmp_path / "workloads").exists()
