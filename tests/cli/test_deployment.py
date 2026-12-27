"""CLI deployments subcommand."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from dagnam._core.exceptions import APIError, LROTimeoutError

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture


# ---------------------------------------------------------------- deployments


def test_deployments_list(run_cli: CliRunner, capsys: StrCapture) -> None:
    deployment_id = "dep-123456-7890"
    fake = SimpleNamespace(
        list=mock.Mock(
            return_value={
                "items": [
                    {
                        "id": deployment_id,
                        "name": "api-prod",
                        "status": "running",
                        "platform": "aws",
                        "updated_at": "2026-05-20T12:34:56",
                    }
                ],
                "total": 1,
            }
        )
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "list"])
    out = capsys.readouterr().out
    assert deployment_id in out
    assert "api-prod" in out
    assert "running" in out
    assert '"items"' not in out


def test_deployments_list_verbose_prints_full_json(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        list=mock.Mock(return_value={"items": [{"id": "dep-1", "name": "api-prod"}], "total": 1})
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "list", "--verbose"])
    out = capsys.readouterr().out
    assert '"items"' in out
    assert '"name": "api-prod"' in out


def test_deployments_list_json_redacts_serving_key(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    output = tmp_path / "deployments.json"
    fake = SimpleNamespace(
        list=mock.Mock(
            return_value={"items": [{"id": "dep-1", "api_key": "serving-secret"}], "total": 1}
        )
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "list", "--json", "--output", str(output)])

    stdout = capsys.readouterr().out
    saved = output.read_text(encoding="utf-8")
    assert "serving-secret" not in stdout
    assert "serving-secret" not in saved
    assert "<redacted>" in stdout
    assert "<redacted>" in saved


def test_deployments_list_prints_pagination_footer(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        list=mock.Mock(return_value={"items": [{"id": "dep-1"}], "total": 3, "page": 1, "pages": 3})
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "list"])
    assert "Showing 1 of 3" in capsys.readouterr().out


def test_deployments_get(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(get=mock.Mock(return_value={"id": "dep-1", "api_key": "secret"}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "get", "dep-1"])
    out = capsys.readouterr().out
    assert "dep-1" in out
    assert "<redacted>" in out
    assert "secret" not in out


def test_deployments_deploy_version_prints_the_key_once(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    fake = SimpleNamespace(
        deploy_model_version=mock.Mock(
            return_value={"id": "dep-1", "status": "not_provisioned", "api_key": "dep-secret"}
        )
    )
    with mock.patch("dagnam.deployments", fake):
        args = ["deployments", "deploy-version", "mv-1", "--name", "bot", "--project-id", "p1"]
        assert run_cli(args) == 0
    fake.deploy_model_version.assert_called_once_with(
        "mv-1",
        name="bot",
        project_id="p1",
        gpu=None,
        context_window=None,
        warm=False,
        kv_cache=None,
        max_credits=None,
        idempotency_key=None,
    )
    captured = capsys.readouterr()
    assert captured.out.count("dep-secret") == 1
    assert "will not be shown again" in captured.out
    assert "Next: dagnam deployments revisions dep-1" in captured.err


def test_deployments_deploy_version_forwards_flags_and_saves_json(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    out_path = tmp_path / "deployment.json"
    fake = SimpleNamespace(
        deploy_model_version=mock.Mock(return_value={"id": "dep-1", "api_key": "dep-secret"})
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(
            [
                "deployments",
                "deploy-version",
                "mv-1",
                "--name",
                "bot",
                "--project-id",
                "p1",
                "--json",
                "--output",
                str(out_path),
            ]
        )
    fake.deploy_model_version.assert_called_once_with(
        "mv-1",
        name="bot",
        project_id="p1",
        gpu=None,
        context_window=None,
        warm=False,
        kv_cache=None,
        max_credits=None,
        idempotency_key=None,
    )
    assert json.loads(capsys.readouterr().out)["api_key"] == "dep-secret"
    assert json.loads(out_path.read_text(encoding="utf-8"))["api_key"] == "dep-secret"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
@pytest.mark.parametrize("existing", [False, True], ids=["new file", "loose existing file"])
def test_the_saved_key_file_is_readable_by_its_owner_only(
    run_cli: CliRunner, tmp_path: Path, existing: bool
) -> None:
    out_path = tmp_path / "deployment.json"
    if existing:
        out_path.write_text("old content that is longer than the new" * 10, encoding="utf-8")
        out_path.chmod(0o644)
    fake = SimpleNamespace(deploy_model_version=mock.Mock(return_value={"api_key": "dk"}))
    with mock.patch("dagnam.deployments", fake):
        args = ["deployments", "deploy-version", "mv-1", "--name", "n", "--project-id", "p1"]
        assert run_cli([*args, "--output", str(out_path)]) == 0
    assert out_path.stat().st_mode & 0o777 == 0o600
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"api_key": "dk"}


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks")
def test_a_link_at_the_key_file_is_replaced_not_followed(
    run_cli: CliRunner, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    other.write_text("mine", encoding="utf-8")
    out_path = tmp_path / "deployment.json"
    out_path.symlink_to(other)
    fake = SimpleNamespace(deploy_model_version=mock.Mock(return_value={"api_key": "dk"}))
    with mock.patch("dagnam.deployments", fake):
        args = ["deployments", "deploy-version", "mv-1", "--name", "n", "--project-id", "p1"]
        assert run_cli([*args, "--output", str(out_path)]) == 0
    assert other.read_text(encoding="utf-8") == "mine"
    assert not out_path.is_symlink()
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"api_key": "dk"}


def test_an_output_that_cannot_be_written_still_shows_the_key(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    fake = SimpleNamespace(deploy_model_version=mock.Mock(return_value={"api_key": "dk"}))
    with mock.patch("dagnam.deployments", fake):
        args = ["deployments", "deploy-version", "mv-1", "--name", "n", "--project-id", "p1"]
        assert run_cli([*args, "--output", str(tmp_path / "missing" / "d.json")]) == 1
    assert "dk" in capsys.readouterr().out


def test_a_wait_that_runs_out_says_the_change_may_still_finish(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    operation = mock.Mock()
    operation.wait.side_effect = LROTimeoutError("timed out")
    fake = SimpleNamespace(pause=mock.Mock(return_value=operation))
    with mock.patch("dagnam.deployments", fake):
        with pytest.raises(SystemExit) as stopped:
            run_cli(["deployments", "pause", "dep-1"])
    assert stopped.value.code == 1
    assert "may still finish" in capsys.readouterr().err


def test_deployments_pause(run_cli: CliRunner, capsys: StrCapture) -> None:
    chain = mock.Mock()
    chain.wait.return_value = chain
    fake = SimpleNamespace(pause=mock.Mock(return_value=chain))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "pause", "dep-1"])
    assert "paused" in capsys.readouterr().out


def test_deployments_resume(run_cli: CliRunner, capsys: StrCapture) -> None:
    chain = mock.Mock()
    chain.wait.return_value = chain
    fake = SimpleNamespace(resume=mock.Mock(return_value=chain))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "resume", "dep-1"])
    assert "resumed" in capsys.readouterr().out


def test_deployments_delete(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(delete=mock.Mock(return_value=None))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "delete", "dep-1"])
    assert "deleted" in capsys.readouterr().out


def test_deployments_logs(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(logs=mock.Mock(return_value={"items": []}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "logs", "dep-1", "--level", "ERROR"])
    assert "items" in capsys.readouterr().out


def test_deployments_metrics(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(metrics=mock.Mock(return_value={"qps": 1}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "metrics", "dep-1"])
    assert "qps" in capsys.readouterr().out


@pytest.mark.parametrize(
    "cmd_args",
    [
        ["deployments", "list"],
        ["deployments", "get", "x"],
        ["deployments", "deploy-version", "mv-1", "--name", "n", "--project-id", "p1"],
        ["deployments", "pause", "x"],
        ["deployments", "resume", "x"],
        ["deployments", "delete", "x"],
        ["deployments", "logs", "x"],
        ["deployments", "metrics", "x"],
        ["deployments", "revisions", "x"],
        ["deployments", "update", "x", "--name", "n"],
    ],
)
def test_deployments_apierrors_exit(
    run_cli: CliRunner, capsys: StrCapture, cmd_args: list[str]
) -> None:
    from dagnam._core.exceptions import APIError

    fake = SimpleNamespace(
        list=mock.Mock(side_effect=APIError(500, "boom")),
        get=mock.Mock(side_effect=APIError(500, "boom")),
        deploy_model_version=mock.Mock(side_effect=APIError(500, "boom")),
        pause=mock.Mock(side_effect=APIError(500, "boom")),
        resume=mock.Mock(side_effect=APIError(500, "boom")),
        delete=mock.Mock(side_effect=APIError(500, "boom")),
        logs=mock.Mock(side_effect=APIError(500, "boom")),
        metrics=mock.Mock(side_effect=APIError(500, "boom")),
        revisions=mock.Mock(side_effect=APIError(500, "boom")),
        update=mock.Mock(side_effect=APIError(500, "boom")),
    )
    with mock.patch("dagnam.deployments", fake):
        assert run_cli(cmd_args) == 1
    err = capsys.readouterr().err
    assert "the Dagnam API had an internal error (HTTP 500)" in err
    assert "boom" in err


def test_deployments_list_empty_message(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(list=mock.Mock(return_value={"items": [], "total": 0}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "list"])
    assert "No deployments found." in capsys.readouterr().out


def test_deployments_list_non_dict_result_passthrough(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    # A bare list (not a paginated dict) exercises the list-branch of the helpers.
    fake = SimpleNamespace(list=mock.Mock(return_value=[{"id": "dep-1", "name": "api"}]))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "list"])
    assert "dep-1" in capsys.readouterr().out


def test_deployments_get_non_dict_passthrough(run_cli: CliRunner, capsys: StrCapture) -> None:
    """A non-dict deployment payload is returned unchanged by the redactor."""
    fake = SimpleNamespace(get=mock.Mock(return_value=["not", "a", "dict"]))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "get", "dep-1"])
    assert "not" in capsys.readouterr().out


def test_deployments_list_dict_without_list_items(run_cli: CliRunner, capsys: StrCapture) -> None:
    """A dict result whose ``items`` is not a list skips per-item redaction."""
    fake = SimpleNamespace(list=mock.Mock(return_value={"items": None, "total": 0}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "list"])
    assert "No deployments found." in capsys.readouterr().out


# ---------------------------------------------------------------- update


def test_deployments_update_renames(run_cli: CliRunner, capsys: StrCapture) -> None:
    with mock.patch("dagnam.deployments.update", return_value={"id": "dep-1"}) as m:
        assert run_cli(["deployments", "update", "dep-1", "--name", "n2"]) == 0
    m.assert_called_once_with("dep-1", name="n2", max_credits=None, clear_max_credits=False)
    assert "dep-1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra", [["--num-instances", "4"], ["--instance-type", "t3.large"], ["--auto-scaling"]]
)
def test_deployments_update_refuses_what_it_does_not_take(
    run_cli: CliRunner, capsys: StrCapture, extra: list[str]
) -> None:
    # Serving capacity is managed by the platform, so there is no size to change.
    with mock.patch("dagnam.deployments.update") as m, pytest.raises(SystemExit) as exc_info:
        run_cli(["deployments", "update", "dep-1", *extra])
    assert exc_info.value.code == 2
    m.assert_not_called()


def test_deployments_revisions(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(revisions=mock.Mock(return_value={"items": [{"id": "rev1"}]}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "revisions", "dep-1", "--cursor", "c1", "--limit", "5"])
    fake.revisions.assert_called_once_with("dep-1", limit=5, cursor="c1")
    assert '"rev1"' in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [
        "create",
        "scale",
        "rollback",
        "retry",
        "estimate-cost",
        "collect-metrics",
        "platforms",
        "validate",
    ],
)
def test_removed_deployment_commands_are_unknown(
    run_cli: CliRunner, capsys: StrCapture, command: str
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        run_cli(["deployments", command, "--help"])
    assert exc_info.value.code == 2
    assert f"unknown subcommand '{command}'" in capsys.readouterr().err


@pytest.mark.parametrize(("flag", "expected"), [("--on", True), ("--off", False)])
def test_deployments_warm_sets_the_pin(
    run_cli: CliRunner, capsys: StrCapture, flag: str, expected: bool
) -> None:
    operation = mock.Mock()
    operation.wait.return_value = operation
    fake = SimpleNamespace(set_warm=mock.Mock(return_value=operation))
    operation.result.return_value = {"warm": expected}
    with mock.patch("dagnam.deployments", fake):
        assert run_cli(["deployments", "warm", "dep-1", flag]) == 0
    fake.set_warm.assert_called_once_with("dep-1", expected)
    assert json.loads(capsys.readouterr().out) == {"warm": expected}


def test_deployments_warm_needs_exactly_one_of_on_and_off(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    for extra in ([], ["--on", "--off"]):
        with pytest.raises(SystemExit) as exc_info:
            run_cli(["deployments", "warm", "dep-1", *extra])
        assert exc_info.value.code == 2
    assert "--on" in capsys.readouterr().err


def test_deployments_warm_reports_a_deployment_that_is_not_serving(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    from dagnam._core.exceptions import DeploymentStateError

    fake = SimpleNamespace(set_warm=mock.Mock(side_effect=DeploymentStateError("not serving")))
    with mock.patch("dagnam.deployments", fake):
        assert run_cli(["deployments", "warm", "dep-1", "--on"]) == 1
    assert "not serving" in capsys.readouterr().err


def test_options_show_what_is_selectable_and_why_not(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    rows = [
        {
            "class": "gpu-a",
            "gpu_count": 1,
            "selectable": True,
            "credits_per_hour": 5,
            "context_window": 4096,
            "cold_start_seconds": {"low": 120, "high": 300, "billed": True},
        },
        {
            "class": "gpu-b",
            "gpu_count": 1,
            "selectable": False,
            "reason": "too small",
            "suggestion": None,
        },
    ]
    with mock.patch("dagnam.deployments.compute_options", return_value={"options": rows}):
        assert run_cli(["deployments", "options", "mv-1"]) == 0
    out = capsys.readouterr().out
    assert "starting takes about 120-300 seconds and is billed" in out
    assert "gpu-b:1 unavailable: too small" in out


def test_deployments_list_all_follows_the_cursor(run_cli: CliRunner, capsys: StrCapture) -> None:
    pages = [
        {"items": [{"id": "dep-first"}], "total": 2, "next_cursor": "c2"},
        {"items": [{"id": "dep-second"}], "total": 2, "next_cursor": None},
    ]
    with mock.patch("dagnam.deployments.list", side_effect=pages) as listed:
        assert run_cli(["deployments", "list", "--all"]) == 0
    assert [call.kwargs["cursor"] for call in listed.call_args_list] == [None, "c2"]
    out = capsys.readouterr().out
    assert "dep-first" in out
    assert "dep-second" in out


def test_options_say_when_nothing_fits(run_cli: CliRunner, capsys: StrCapture) -> None:
    answer = {"options": [], "nothing_fits": "the model is too large"}
    with mock.patch("dagnam.deployments.compute_options", return_value=answer):
        assert run_cli(["deployments", "options", "mv-1"]) == 0
    assert "Nothing fits: the model is too large" in capsys.readouterr().out


def test_a_deploy_refusing_its_key_says_it_exists(run_cli: CliRunner, capsys: StrCapture) -> None:
    refused = APIError(409, "Key used with another request.", code="idempotency_mismatch")
    fake = SimpleNamespace(deploy_model_version=mock.Mock(side_effect=refused))
    argv = ["deployments", "deploy-version", "v1", "--name", "n", "--project-id", "p"]
    with mock.patch("dagnam.deployments", fake):
        assert run_cli([*argv, "--gpu", "gpu-a"]) == 1
    assert "dagnam deployments list" in capsys.readouterr().err
