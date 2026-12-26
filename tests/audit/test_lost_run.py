"""A run whose create got no answer: found as a job, never made twice, and never anyone else's."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import override

import pytest
from tests.audit._cleanup import FakeCleanup
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import APIError, AuthError, DagnamError, QuotaExceededError
from dagnam._types import JsonObject, QueryValue
from dagnam.audit.candidates import CandidateKind
from dagnam.audit.cleanup import cancel_audit, delete_audit
from dagnam.audit.lost_run import RUN_REQUESTED, adopt_lost_runs, is_lost
from dagnam.audit.state import AuditState, StepState, load_state, save_state
from dagnam.audit.steps import StepContext
from dagnam.audit.steps_train import credits_spent, resolve_model_version, submit, wait_run
from dagnam.cli.audit_scan import retired_notice


def _job(job_id: str = "job-9", **fields: str | int | None) -> JsonObject:
    return {
        "id": job_id,
        "project_id": "proj-1",
        "kind": "foundation",
        "status": "running",
        "audit_id": "audit-1",
        "inputs": [{"dataset_version_id": "ds-1-v2"}],
        "credits_estimate_max": 100,
        "charged_credits": None,
        **fields,
    }


def _by_hand(job_id: str = "job-hand", **fields: str | int | None) -> JsonObject:
    """A run the user started from the web on the audit's project and dataset version."""
    return _job(job_id, audit_id=None, **fields)


def _lost(audit_id: str | None = "audit-1") -> AuditState:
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
    platform.jobs = [
        _by_hand(),
        _job(
            status="completed",
            charged_credits=7,
            model_version_id="mv-9",
        ),
    ]
    platform.jobs[1]["config"] = {"base_catalog_entry_id": "not-in-the-catalog"}
    ctx = make_ctx()
    state = submit(_lost(), ctx)
    state = resolve_model_version(wait_run(state, ctx), ctx)
    step = _step(state)
    assert platform.submits == 0
    assert (step.run_id, step.training_job_id, step.model_version_id) == (None, "job-9", "mv-9")
    assert step.training_cost_credits == 7.0
    assert step.base == "not-in-the-catalog"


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


def test_a_run_on_another_version_or_one_already_recorded_is_not_the_lost_one(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    other_version: JsonObject = {**_job("job-7"), "inputs": [{"dataset_version_id": "ds-9-v1"}]}
    platform.jobs = [other_version, _job("job-8")]
    recorded = StepState(version_id="ds-1-v2", training_job_id="job-8")
    state = submit(_with_first_run(_lost(), recorded), make_ctx())

    assert platform.submits == 1  # neither was taken, so the run was asked for
    assert _step(state).training_job_id not in ("job-7", "job-8")


def test_the_websites_retrain_run_is_not_taken_as_the_candidates_own(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    client = _platform_with(_job())
    client.candidates_named = [{"id": "cand-web", "origin": "web", "training_job_id": "job-9"}]
    state = _lost()
    assert adopt_lost_runs(client, state) == []
    assert is_lost(_step(state))


@pytest.mark.parametrize(
    ("audit_id", "jobs", "match"),
    [
        ("audit-1", [_job("job-8"), _job("job-9")], "job-8, job-9"),
        ("audit-1", [_by_hand()], "may be one you started yourself"),
        (None, [_by_hand()], "may be one you started yourself"),
    ],
)
def test_a_run_that_cannot_be_told_apart_stops_the_rerun_and_nothing_is_sent(
    make_ctx: Callable[..., StepContext],
    platform: FakePlatform,
    audit_id: str | None,
    jobs: list[JsonObject],
    match: str,
) -> None:
    platform.jobs = jobs
    state = _lost(audit_id)
    with pytest.raises(DagnamError, match=match):
        submit(state, make_ctx())
    assert platform.submits == 0
    assert is_lost(_step(state))


@pytest.mark.parametrize(
    ("error", "kept"),
    [
        (APIError(500, "boom"), True),
        (APIError(422, "dataset too small"), False),
        (APIError(403, "verify your email"), False),
        (AuthError("invalid or expired API key"), False),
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
    with suppress(DagnamError):
        submit(state, ctx)
    assert is_lost(_step(state)) is kept


@pytest.mark.parametrize("error", [APIError(422, "no"), AuthError("expired")])
def test_a_refusal_after_an_unanswered_send_keeps_the_search_going(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, error: DagnamError
) -> None:
    error.after_unanswered = True
    platform.submit_errors = [error]
    ctx = make_ctx()
    state = AuditState(project_id="proj-1")
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: StepState(version_id="ds-1-v2")}
    with pytest.raises(DagnamError):
        submit(state, ctx)
    assert is_lost(_step(state))
    assert _step(state).error is None


def test_a_quota_refusal_after_an_unanswered_send_keeps_the_mark(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    error = QuotaExceededError("plan limit")
    error.after_unanswered = True
    platform.submit_errors = [error]
    state = AuditState(project_id="proj-1")
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: StepState(version_id="ds-1-v2")}

    state = submit(state, make_ctx())

    assert state.halted is not None
    assert state.halted["reason"] == "budget"
    assert is_lost(_step(state))


def test_a_lost_run_is_budgeted_at_its_ceiling() -> None:
    assert credits_spent(_lost()) > 0


def _platform_with(*jobs: JsonObject) -> FakeCleanup:
    ids = [str(job["id"]) for job in jobs]
    client = FakeCleanup(job=ids, dataset=["ds-1"], project=["proj-1"])
    client.jobs = [*jobs]
    client.running = set(ids)
    return client


def _rows(receipt: object) -> list[tuple[str, str | None, str]]:
    assert isinstance(receipt, dict)
    return [(r["kind"], r["id"], r["status"]) for r in receipt["entries"]]


def _touched(client: FakeCleanup, job_id: str) -> list[str]:
    """The calls that stop or delete ``job_id``."""
    return [
        call
        for call, ids in client.call_log
        if call in ("cancel_training_job", "bulk_delete_training_jobs") and job_id in ids
    ]


def test_a_cancel_records_the_audits_lost_run_and_asks_the_platform(tmp_path: Path) -> None:
    save_state(tmp_path, _lost())
    cancel_audit(tmp_path, _platform_with(_job()))
    assert _step(load_state(tmp_path)).training_job_id == "job-9"


@pytest.mark.parametrize("audit_id", ["audit-1", None])
@pytest.mark.parametrize("status", ["running", "completed"])
def test_a_run_started_by_hand_on_the_same_version_is_never_cancelled_or_deleted(
    tmp_path: Path, audit_id: str | None, status: str
) -> None:
    save_state(tmp_path, _lost(audit_id))
    client = _platform_with(_by_hand(status=status, model_version_id="mv-hand"))
    client.present["model"] = {"mv-hand"}

    assert ("training_job", "job-hand", "blocked") in _rows(cancel_audit(tmp_path, client))
    assert _rows(delete_audit(tmp_path, client)) == [("training_job", "job-hand", "blocked")]
    assert client.present["dataset"] == {"ds-1"}
    delete_audit(tmp_path, client, dealt_with=True)

    assert _touched(client, "job-hand") == []
    assert client.present["job"] == {"job-hand"}
    assert client.present["model"] == {"mv-hand"}


def test_a_local_only_delete_keeps_what_the_run_it_leaves_reads(tmp_path: Path) -> None:
    save_state(tmp_path, _lost(None))
    client = _platform_with(_by_hand(status="queued"))

    receipt = delete_audit(tmp_path, client, dealt_with=True)

    assert (client.present["dataset"], client.present["project"]) == ({"ds-1"}, {"proj-1"})
    assert _rows(receipt) == [("dataset", "ds-1", "kept"), ("project", "proj-1", "kept")]
    assert receipt["audit_status"] == "deleted"


def _with_first_run(state: AuditState, step: StepState) -> AuditState:
    """``state`` plus a candidate made before the lost one."""
    state.workloads["w0"] = {CandidateKind.HEAD_TUNE: step}
    return state


def test_what_a_run_reads_is_deleted_once_that_run_is_gone(tmp_path: Path) -> None:
    save_state(tmp_path, _with_first_run(_lost(None), StepState(deployment_id="dep-1")))
    client = _platform_with(_by_hand(status="queued"))
    client.present["deployment"] = {"dep-1"}
    client.delete_errors["dep-1"] = APIError(500, "boom")

    assert delete_audit(tmp_path, client, dealt_with=True)["audit_status"] == "halted"
    assert client.present["dataset"] == {"ds-1"}
    assert load_state(tmp_path).kept_ids == []

    client.delete_errors.clear()
    client.jobs, client.present["job"] = [], set()
    assert delete_audit(tmp_path, client, dealt_with=True)["audit_status"] == "deleted"
    assert (client.present["dataset"], client.present["project"]) == (set(), set())


def test_a_listed_run_proves_the_key_when_nothing_else_is_left(tmp_path: Path) -> None:
    save_state(tmp_path, _with_first_run(_lost(None), StepState(training_job_id="job-gone")))
    receipt = delete_audit(tmp_path, _platform_with(_by_hand(status="queued")), dealt_with=True)

    assert receipt["audit_status"] == "deleted"
    assert ("training_job", "job-gone", "already_absent") in _rows(receipt)


def test_already_deleted_keeps_what_a_run_started_by_hand_reads(tmp_path: Path) -> None:
    save_state(tmp_path, _lost(None))
    client = _platform_with(_by_hand(status="queued"))

    receipt = delete_audit(tmp_path, client, assume_gone=True)

    assert (client.present["dataset"], client.present["project"]) == ({"ds-1"}, {"proj-1"})
    assert _rows(receipt) == [("dataset", "ds-1", "kept"), ("project", "proj-1", "kept")]
    assert _touched(client, "job-hand") == []


def test_already_deleted_keeps_an_unclaimed_dataset_a_run_reads(tmp_path: Path) -> None:
    state = _lost()
    state.claim_pending = True
    save_state(tmp_path, state)
    client = _platform_with(_by_hand(status="queued"))

    delete_audit(tmp_path, client, assume_gone=True)

    assert client.present["dataset"] == {"ds-1"}


@pytest.mark.parametrize("status", [401, 403, 408, 425, 429])
def test_a_rerun_refused_before_the_create_is_read_keeps_the_mark(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, status: int
) -> None:
    error = AuthError("expired") if status == 401 else APIError(status, "not now")
    platform.submit_errors = [error]
    state = _lost()
    with pytest.raises(DagnamError):
        submit(state, make_ctx())
    assert is_lost(_step(state))


def test_a_rerun_the_platform_rejects_clears_the_mark(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.submit_errors = [APIError(422, "no")]
    state = submit(_lost(), make_ctx())
    assert not is_lost(_step(state))


def test_an_untagged_run_cannot_be_one_whose_create_carried_the_audit_id(
    make_ctx: Callable[..., StepContext], platform: FakePlatform
) -> None:
    platform.jobs = [_by_hand()]
    state = _lost()
    _step(state).run_tagged = True
    assert submit(state, make_ctx()) is state
    assert platform.submits == 1


@pytest.mark.parametrize("stop", ["budget", "no_base", "catalog"])
def test_a_rerun_that_stops_before_asking_again_keeps_the_mark(
    make_ctx: Callable[..., StepContext],
    platform: FakePlatform,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    ctx = make_ctx(max_credits=1) if stop == "budget" else make_ctx()
    if stop == "no_base":
        platform.bases = []
    if stop == "catalog":
        monkeypatch.setattr(platform, "list_foundation_catalog", _interrupt)
    state = _lost()
    with suppress(KeyboardInterrupt):
        submit(state, ctx)
    assert platform.submits == 0
    assert is_lost(_step(state))


def _interrupt(*, cursor: str | None = None, limit: int | None = None) -> JsonObject:
    raise KeyboardInterrupt


@pytest.mark.parametrize("error", [APIError(422, "no"), AuthError("expired")])
def test_a_refusal_after_a_capacity_wait_keeps_the_mark(
    make_ctx: Callable[..., StepContext], platform: FakePlatform, error: DagnamError
) -> None:
    platform.submit_errors = [APIError(503, "at capacity", retry_after_header="1"), error]
    ctx = make_ctx()
    state = AuditState(project_id="proj-1")
    state.workloads["w1"] = {CandidateKind.HEAD_TUNE: StepState(version_id="ds-1-v2")}
    with pytest.raises(DagnamError):
        submit(state, ctx)
    assert is_lost(_step(state))


def test_a_delete_of_a_published_audit_leaves_tagged_runs_to_the_platform(tmp_path: Path) -> None:
    save_state(tmp_path, _lost())
    client = _platform_with(_job("job-8"), _job("job-9"), _by_hand())
    delete_audit(tmp_path, client)
    assert ("delete_audit", "audit-1") in client.call_log
    assert _touched(client, "job-hand") == []


@pytest.mark.parametrize("assume_gone", [False, True])
def test_a_local_only_delete_waits_for_a_run_that_is_not_listed_yet(
    tmp_path: Path, assume_gone: bool
) -> None:
    save_state(tmp_path, _lost(None))
    client = _platform_with()

    receipt = delete_audit(tmp_path, client, assume_gone=assume_gone)

    assert _rows(receipt) == [("training_job", None, "blocked")]
    assert "--unanswered-dealt-with" in str(receipt["entries"])
    assert client.present["dataset"] == {"ds-1"}

    done = delete_audit(tmp_path, client, assume_gone=assume_gone, dealt_with=True)

    assert done["audit_status"] == "deleted"
    assert client.present["dataset"] == set()


def test_a_published_delete_leaves_a_run_not_listed_yet_to_the_platform(tmp_path: Path) -> None:
    save_state(tmp_path, _lost())
    client = _platform_with()
    delete_audit(tmp_path, client)
    assert ("delete_audit", "audit-1") in client.call_log


@pytest.mark.parametrize("audit_id", ["audit-1", None])
def test_a_cancel_says_when_no_run_is_listed_yet(tmp_path: Path, audit_id: str | None) -> None:
    save_state(tmp_path, _lost(audit_id))
    receipt = cancel_audit(tmp_path, _platform_with())
    assert ("training_job", None, "blocked") in _rows(receipt)
    assert "cancel` again in a minute" in str(receipt["entries"])


class _Unlistable(FakeCleanup):
    @override
    def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        raise APIError(500, "boom")


@pytest.mark.parametrize(
    ("audit_id", "dealt_with", "assume_gone"),
    [("audit-1", False, False), ("audit-1", True, False), (None, False, True)],
)
def test_a_delete_removes_nothing_while_the_runs_cannot_be_listed(
    tmp_path: Path, audit_id: str | None, dealt_with: bool, assume_gone: bool
) -> None:
    save_state(tmp_path, _lost(audit_id))
    client = _Unlistable(dataset=["ds-1"], project=["proj-1"])
    receipt = delete_audit(tmp_path, client, dealt_with=dealt_with, assume_gone=assume_gone)
    assert receipt["audit_status"] == "halted"
    assert [r["status"] for r in receipt["entries"]] == ["blocked"]
    assert client.present["dataset"] == {"ds-1"}


def test_a_retired_unanswered_run_is_not_called_billed_for_certain() -> None:
    lines = retired_notice([("unanswered_run", "ds-1-v2")], Path("audit"))
    assert lines[0] == "warning: 1 retired run(s) or endpoint(s) may be live and billed:"
    assert lines[1] == "  unanswered_run of dataset version ds-1-v2"
