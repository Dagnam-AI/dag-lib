"""Answers an audit meets when stopping or reusing things, beyond the usual ones."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from dagnam._core.exceptions import (
    APIError,
    DagnamError,
    DeploymentNotFoundError,
    TrainingStateError,
)
from dagnam._types import JsonObject
from dagnam.audit.claims import ClaimError
from dagnam.audit.cleanup_kinds import BY_KIND, STOPS, delete_one
from dagnam.audit.orchestrate import describe_failure
from dagnam.audit.state import StepState
from dagnam.audit.steps_data import _same_rows
from dagnam.audit.steps_serve import _shut
from dagnam.audit.stopping import _stop_endpoint, account_ended


def _client(**methods: Any) -> Any:
    return mock.Mock(**methods)


def test_a_job_delete_that_says_nothing_about_refusals_is_blocked() -> None:
    client = _client(
        bulk_delete_training_jobs=mock.Mock(return_value={}),
        get_training_job=mock.Mock(return_value={"id": "j"}),
    )
    delete, get, absent = BY_KIND["training_job"]
    row = delete_one(client, "training_job", delete, get, absent, "j")
    assert row["status"] == "blocked"


def test_a_run_refused_for_another_state_is_blocked() -> None:
    refusal = TrainingStateError("still starting", reason="job_not_ready")
    client = _client(cancel_training_job=mock.Mock(side_effect=refusal))
    assert STOPS["training_job"](client, "j")["status"] == "blocked"


def test_an_endpoint_gone_while_it_was_being_deleted_is_already_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "dagnam.audit.cleanup_kinds.delete_never_served",
        mock.Mock(side_effect=DeploymentNotFoundError("d")),
    )
    client = _client(
        pause_deployment=mock.Mock(side_effect=APIError(409, "no")),
        get_deployment=mock.Mock(return_value={"status": "deploying"}),
    )
    assert STOPS["deployment"](client, "d")["status"] == "already_absent"


def test_a_failed_endpoint_that_cannot_be_paused_runs_nothing() -> None:
    client = _client(
        pause_deployment=mock.Mock(side_effect=APIError(409, "no")),
        get_deployment=mock.Mock(return_value={"status": "failed"}),
    )
    assert STOPS["deployment"](client, "d")["status"] == "stopped"


def test_an_endpoint_already_off_needs_nothing() -> None:
    client = _client(get_deployment=mock.Mock(return_value={"status": "paused"}))
    assert _stop_endpoint(client, "d", StepState(), lambda _s: None) == ("stopped", None)
    client.pause_deployment.assert_not_called()


def test_an_audit_that_cannot_be_read_is_not_taken_as_ended() -> None:
    client = _client(get_audit=mock.Mock(side_effect=DagnamError("offline")))
    assert account_ended(client, "a") is None


def _ctx(platform: Any) -> Any:
    return SimpleNamespace(client=platform, sleep=lambda _s: None, audit_dir=Path("audit"))


def test_a_confirmed_pause_is_said() -> None:
    client = _client(get_deployment=mock.Mock(return_value={"status": "paused"}))
    assert _shut(_ctx(client), StepState(), "d") == "paused"


def test_an_endpoint_that_can_be_neither_paused_nor_deleted_is_named() -> None:
    client = _client(
        pause_deployment=mock.Mock(side_effect=APIError(409, "not running")),
        get_deployment=mock.Mock(return_value={"status": "running"}),
    )
    said = _shut(_ctx(client), StepState(), "d")
    assert "it may be billing" in said
    assert client.pause_deployment.call_count == 2
    client.delete_deployment.assert_not_called()


def test_a_failed_claim_is_described_as_the_halt_says_it() -> None:
    said = describe_failure(ClaimError("no answer"))
    assert "claim for resources" in said
    assert "no answer" in said


def test_an_analysed_upload_is_the_same_only_with_the_same_row_count(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text("{}\n{}\n\n", encoding="utf-8")
    found: JsonObject = {
        "size_bytes": rows.stat().st_size,
        "analysis_status": "completed",
        "num_samples": 2,
    }
    assert _same_rows(found, rows)
    assert not _same_rows({**found, "num_samples": 3}, rows)
