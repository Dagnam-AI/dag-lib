"""A run whose create got no answer: found as a job, and never made twice."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import override

import pytest
from tests.audit._cleanup import FakeCleanup
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import APIError, DagnamError, QuotaExceededError
from dagnam._types import JsonObject, QueryValue
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.cleanup import cancel_audit, delete_audit
from dagnam.audit.lost_run import RUN_REQUESTED, adopt_lost_runs, is_lost
from dagnam.audit.state import AuditState, StepState, load_state, save_state
from dagnam.audit.steps import StepContext
from dagnam.audit.steps_train import credits_spent, resolve_model_version, submit, wait_run


def _job(job_id: str = "job-9", **fields: str | int | None) -> JsonObject:
    return {
        "id": job_id,
        "project_id": "proj-1",
        "kind": "foundation",
        "status": "running",
        "inputs": [{"dataset_version_id": "ds-1-v2"}],
        "credits_estimate_max": 100,
        "charged_credits": None,
        **fields,
    }


def _lost(audit_id: str | None = None) -> AuditState:
    state = AuditState(project_id="proj-1", audit_id=audit_id)
    state.workloads["w1"] = {
        CandidateKind.HEAD_TUNE: StepState(
            dataset_id="ds-1", version_id="ds-1-v2", split_done=True, run_status=RUN_REQUESTED
        )
    }
    return state


def _step(state: AuditState) -> StepState:
    return state.workloads["w1"][CandidateKind.HEAD_TUNE]


def test_a_rerun_takes_the_listed_job_and_follows_it_to_its_version(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.jobs = [_job(status="completed", charged_credits=7, model_version_id="mv-9")]
    ctx = make_ctx()
    state = submit(_lost(), ctx)
    state = resolve_model_version(wait_run(state, ctx), ctx)
    step = _step(state)
    assert platform.submits == 0
    assert (step.run_id, step.training_job_id, step.model_version_id) == (None, "job-9", "mv-9")
    assert step.training_cost_credits == 7.0


def test_a_job_still_running_is_followed_by_its_job_reads(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.jobs = [_job()]
    ctx = make_ctx()
    state = submit(_lost(), ctx)
    platform.jobs = [_job(status="completed", charged_credits=12)]
    state = wait_run(state, ctx)
    assert (_step(state).run_status, _step(state).training_cost_credits) == ("completed", 12.0)


def test_no_listed_job_means_the_run_is_asked_for_again(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.jobs = [_job(project_id="another")]
    state = submit(_lost(), make_ctx())
    assert platform.submits == 1
    assert _step(state).run_id == "run-1"


def test_several_listed_jobs_stop_the_run_and_nothing_is_sent(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.jobs = [_job("job-8"), _job("job-9")]
    state = _lost()
    with pytest.raises(DagnamError, match="job-8, job-9"):
        submit(state, make_ctx())
    assert platform.submits == 0
    assert is_lost(_step(state))


@pytest.mark.parametrize(
    ("error", "kept"),
    [
        (APIError(500, "boom"), True),
        (APIError(422, "dataset too small"), False),
        (APIError(403, "verify your email"), False),
        (QuotaExceededError("plan limit"), False),
    ],
)
def test_the_mark_stays_only_when_the_create_may_stand(
    make_ctx: Callable[..., StepContext],
    platform: FakePlatform,
    error: DagnamError,
    kept: bool,
) -> None:
    platform.submit_errors = [error]
    ctx = make_ctx()
    state = AuditState(project_id="proj-1")
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: StepState(version_id="ds-1-v2")}
    with suppress(APIError):
        submit(state, ctx)
    assert is_lost(_step(state)) is kept


def test_a_lost_run_is_budgeted_at_its_ceiling() -> None:
    assert credits_spent(_lost()) > 0


def _platform_with(job: JsonObject) -> FakeCleanup:
    client = FakeCleanup(job=[str(job["id"])], dataset=["ds-1"], project=["proj-1"])
    client.jobs = [job]
    client.running = {str(job["id"])}
    return client


def test_a_cancel_stops_the_lost_run_of_an_unpublished_audit(tmp_path: Path) -> None:
    save_state(tmp_path, _lost())
    receipt = cancel_audit(tmp_path, _platform_with(_job()))
    assert [(r["kind"], r["id"], r["status"]) for r in receipt["entries"]] == [
        ("training_job", "job-9", "stopped")
    ]
    assert _step(load_state(tmp_path)).training_job_id == "job-9"


def test_a_delete_names_the_lost_run_and_removes_it(tmp_path: Path) -> None:
    save_state(tmp_path, _lost())
    client = _platform_with(_job(status="completed"))
    client.running = set()
    receipt = delete_audit(tmp_path, client)
    assert ("training_job", "job-9", "deleted") in [
        (r["kind"], r["id"], r["status"]) for r in receipt["entries"]
    ]


def test_an_untagged_job_of_a_published_audit_is_this_clients_to_remove() -> None:
    state = _lost("audit-1")
    assert adopt_lost_runs(_platform_with(_job(audit_id=None)), state) == []
    assert state.unclaimed_ids == ["job-9"]
    tagged = _lost("audit-1")
    adopt_lost_runs(_platform_with(_job(audit_id="audit-1")), tagged)
    assert tagged.unclaimed_ids == []


class _Unlistable(FakeCleanup):
    @override
    def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        raise APIError(500, "boom")


def test_a_delete_removes_nothing_while_a_lost_run_cannot_be_named(tmp_path: Path) -> None:
    save_state(tmp_path, _lost())
    client = _Unlistable(dataset=["ds-1"], project=["proj-1"])
    receipt = delete_audit(tmp_path, client)
    assert receipt["audit_status"] == "halted"
    assert [r["status"] for r in receipt["entries"]] == ["blocked"]
    assert client.present["dataset"] == {"ds-1"}
