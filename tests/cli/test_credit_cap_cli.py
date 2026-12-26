"""CLI: credit limits on runs and deployments, and statuses the library does not know."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture

OPTIONS = {
    "default": {"class": "demo", "gpu_count": 2},
    "options": [
        {
            "class": "demo",
            "gpu_count": 2,
            "credits_per_hour": 19,
            "credits_min": 3,
            "credits_max": 8,
            "rate_id": "r",
            "selectable": True,
        }
    ],
}


@pytest.mark.parametrize(("extra", "sent"), [([], None), (["--max-credits", "500"], 500)])
def test_training_create_names_the_credit_cap_only_when_asked(
    run_cli: CliRunner, extra: list[str], sent: int | None
) -> None:
    create = mock.Mock(return_value={"id": "j1"})
    with (
        mock.patch("dagnam.create_training_job", create),
        mock.patch("dagnam.resources.training.compute_options", return_value=OPTIONS),
    ):
        run_cli(["training", "create", "p1", "--epochs", "1", *extra])
    assert create.call_args.kwargs["max_credits"] == sent


def test_an_unknown_run_status_and_stop_reason_are_printed_as_is(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    payload = {
        "id": "j1",
        "status": "something_new",
        "error_category": "a_new_reason",
        "error_message": "A new sentence.",
    }
    with mock.patch("dagnam.get_training_job", mock.Mock(return_value=payload)):
        assert run_cli(["training", "get", "j1"]) == 0
    out = capsys.readouterr().out
    assert "Status: something_new" in out
    assert "Reason: a_new_reason: A new sentence." in out


@pytest.mark.parametrize(
    ("extra", "line"),
    [({"error_category": "a_new_reason"}, "Reason: a_new_reason"), ({}, None)],
)
def test_training_get_reason_line_follows_what_the_job_says(
    run_cli: CliRunner, capsys: StrCapture, extra: dict[str, object], line: str | None
) -> None:
    payload = {"id": "j1", "status": "timeout", **extra}
    with mock.patch("dagnam.get_training_job", mock.Mock(return_value=payload)):
        run_cli(["training", "get", "j1"])
    out = capsys.readouterr().out
    assert (line in out) if line else ("Reason" not in out)


def test_an_unknown_run_status_is_listed_as_is(run_cli: CliRunner, capsys: StrCapture) -> None:
    listed = {"items": [{"id": "j1", "status": "new_state"}], "next_cursor": None}
    with mock.patch("dagnam.list_training_jobs", mock.Mock(return_value=listed)):
        assert run_cli(["training", "list"]) == 0
    assert "new_state" in capsys.readouterr().out


def test_deploy_version_forwards_the_credit_cap(run_cli: CliRunner) -> None:
    fake = SimpleNamespace(deploy_model_version=mock.Mock(return_value={"id": "dep-1"}))
    with mock.patch("dagnam.deployments", fake):
        args = ["deployments", "deploy-version", "mv-1", "--name", "bot", "--project-id", "p1"]
        run_cli([*args, "--max-credits", "500"])
    assert fake.deploy_model_version.call_args.kwargs["max_credits"] == 500


@pytest.mark.parametrize(
    ("flags", "cap", "clear"),
    [(["--max-credits", "500"], 500, False), (["--no-max-credits"], None, True)],
)
def test_deployments_update_changes_the_credit_cap(
    run_cli: CliRunner, flags: list[str], cap: int | None, clear: bool
) -> None:
    with mock.patch("dagnam.deployments.update", return_value={"id": "dep-1"}) as m:
        assert run_cli(["deployments", "update", "dep-1", *flags]) == 0
    m.assert_called_once_with("dep-1", name=None, max_credits=cap, clear_max_credits=clear)


def test_deployments_update_with_nothing_to_change_says_so(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        run_cli(["deployments", "update", "dep-1"])
    assert exc_info.value.code == 1
    assert "--name" in capsys.readouterr().err


def test_an_unknown_deployment_status_is_listed_as_is(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    listed = {"items": [{"id": "d1", "status": "new_state"}], "next_cursor": None, "total": 1}
    with mock.patch("dagnam.deployments.list", return_value=listed):
        assert run_cli(["deployments", "list"]) == 0
    assert "new_state" in capsys.readouterr().out
