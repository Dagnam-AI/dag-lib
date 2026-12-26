"""Small branches of the command line: empty sections, wrong input and fallbacks."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from dagnam._core.exceptions import DagnamError
from dagnam._core.exceptions_platform import LicenseAcceptanceRequiredError
from dagnam.cli.account import _render_usage
from dagnam.cli.deployment import _cold_start_line
from dagnam.cli.evaluation import _render_scorers
from dagnam.cli.login import _signed_in_as
from dagnam.cli.refusal_reports import license_report

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, StrCapture

type CliRunner = Callable[[list[str]], int]


def test_usage_without_a_credit_balance_names_the_plan_only() -> None:
    assert _render_usage({"plan": {"code": "free"}}).startswith("Plan: free")


def test_a_choice_without_a_cold_start_has_no_line_for_it() -> None:
    assert _cold_start_line({}) is None


def test_scorers_with_nothing_refused_have_no_refused_section() -> None:
    assert "Not offered" not in _render_scorers({"offered": [{"key": "bleu"}]})


def test_a_sign_in_whose_account_cannot_be_read_still_says_signed_in() -> None:
    with (
        mock.patch("dagnam.cli.login.signin.AccessToken.of"),
        mock.patch("dagnam.cli.login.DagnamClient") as client,
    ):
        client.return_value.get_me.side_effect = DagnamError("offline")
        assert _signed_in_as("https://api.test", mock.Mock()) == "Signed in."


@pytest.mark.parametrize(
    ("owed", "command"),
    [
        ({"version_id": "v1", "license": "gemma"}, "--version-id v1"),
        ({"license": "gemma"}, None),
        ({"version_id": "v1"}, None),
    ],
)
def test_a_license_refusal_names_the_command_only_when_it_can(
    owed: dict[str, str], command: str | None
) -> None:
    refusal = LicenseAcceptanceRequiredError(
        "accept it", version_id=owed.get("version_id"), license=owed.get("license")
    )
    report = license_report(refusal)
    said = " ".join(part for row in report.tries for part in row)
    assert ("accept-license" in said) is (command is not None)
    assert command is None or command in said


@pytest.mark.parametrize("tty", [True, False])
def test_a_zip_without_a_destination_goes_to_a_pipe_but_not_a_terminal(
    run_cli: CliRunner, monkeypatch: PytestMonkeyPatch, tty: bool
) -> None:
    written: list[bytes] = []
    stdout = SimpleNamespace(
        isatty=lambda: tty,
        buffer=SimpleNamespace(write=written.append),
        write=lambda _text: 0,
        flush=lambda: None,
    )
    with mock.patch("dagnam.codegen.download", return_value=b"PK"):
        monkeypatch.setattr("sys.stdout", stdout)
        if tty:
            with pytest.raises(SystemExit):
                run_cli(["codegen", "download", "p"])
        else:
            assert run_cli(["codegen", "download", "p"]) == 0
    assert written == ([] if tty else [b"PK"])


@pytest.mark.parametrize(
    ("command", "values", "said"),
    [
        ("split-by-ratio", "[1]", "JSON object"),
        ("split-by-ratio", '{"train": "1"}', "numbers"),
        ("split-explicit", '{"train": [1.5]}', "row numbers"),
    ],
)
def test_wrong_split_values_are_refused_before_anything_is_sent(
    run_cli: CliRunner, capsys: StrCapture, command: str, values: str, said: str
) -> None:
    with pytest.raises(SystemExit):
        run_cli(["dataset", command, "d", "v", values])
    assert said in capsys.readouterr().err


def test_harness_config_keeps_the_newest_revision_while_none_is_active(
    run_cli: CliRunner,
) -> None:
    pages = {"items": [{"id": "new", "capabilities": {"n": 1}}, {"id": "old"}], "next_cursor": None}
    with (
        mock.patch("dagnam.deployments.revisions", return_value=pages),
        mock.patch("dagnam.cli.harness.harness.config", return_value={}) as config,
    ):
        run_cli(["deployments", "harness-config", "d", "--tool", "codex"])
    assert config.call_args.kwargs["capabilities"] == {"n": 1}


def test_a_recorded_license_without_its_text_still_asks(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    terms = {"items": [{"licence": "gemma", "terms_sha256": "ab"}]}
    with (
        mock.patch("dagnam.hub.recorded_license_terms", return_value=terms),
        mock.patch("dagnam.hub.accept_recorded_license") as accept,
    ):
        run_cli(["hub", "accept-license", "--version-id", "v", "--license", "gemma", "--yes"])
    accept.assert_called_once()
    assert "no link" in capsys.readouterr().out


def test_validation_and_test_datasets_get_their_roles(run_cli: CliRunner) -> None:
    create = mock.Mock(return_value={"id": "j"})
    with mock.patch("dagnam.estimate_resources", create):
        run_cli(
            [
                *["training", "estimate", "p", "--dataset-id", "a"],
                *["--val-dataset-id", "b", "--test-dataset-id", "c"],
            ]
        )
    assert create.call_args.kwargs["config_overrides"]["data"]["sources"] == [
        {"dataset_id": "a", "roles": ["training"]},
        {"dataset_id": "b", "roles": ["validation"]},
        {"dataset_id": "c", "roles": ["testing"]},
    ]


def test_a_dataset_version_needs_a_matching_dataset(run_cli: CliRunner, capsys: StrCapture) -> None:
    with pytest.raises(SystemExit):
        run_cli(["training", "estimate", "p", "--dataset-version", "a=1"])
    assert "matching --dataset-id" in capsys.readouterr().err


def _options(**row: object) -> dict[str, object]:
    return {"options": [{"class": "a", "gpu_count": 1, "selectable": True, **row}]}


def test_options_can_be_saved_printed_as_json_and_say_nothing_fits(
    run_cli: CliRunner, capsys: StrCapture, tmp_path
) -> None:
    result = {"options": [], "nothing_fits": "Too large for every GPU."}
    out = tmp_path / "o.json"
    with mock.patch("dagnam.resources.training.compute_options", return_value=result):
        run_cli(["training", "options", "p", "--output", str(out)])
        assert "Too large" in capsys.readouterr().out
        run_cli(["training", "options", "p", "--json"])
    assert '"nothing_fits"' in capsys.readouterr().out
    assert out.exists()


@pytest.mark.parametrize(
    ("options", "flags", "said"),
    [
        (_options(), ["--gpu", "b"], "b"),
        (_options(), ["--gpu", "a"], "No current rate"),
    ],
)
def test_a_run_is_not_created_without_a_choice_and_its_rate(
    run_cli: CliRunner, capsys: StrCapture, options: dict[str, object], flags: list[str], said: str
) -> None:
    with (
        mock.patch("dagnam.resources.training.compute_options", return_value=options),
        mock.patch("dagnam.create_training_job") as create,
        pytest.raises(SystemExit),
    ):
        run_cli(["training", "create", "p", *flags])
    create.assert_not_called()
    assert said in capsys.readouterr().err


def test_a_dataset_named_without_a_role_is_sent_without_one(run_cli: CliRunner) -> None:
    estimate = mock.Mock(return_value={"id": "j"})
    with mock.patch("dagnam.estimate_resources", estimate):
        run_cli(["training", "estimate", "p", "--dataset-id", "a"])
    assert estimate.call_args.kwargs["config_overrides"]["data"]["sources"] == [{"dataset_id": "a"}]


def test_a_test_dataset_alone_keeps_the_others_for_training(run_cli: CliRunner) -> None:
    estimate = mock.Mock(return_value={"id": "j"})
    with mock.patch("dagnam.estimate_resources", estimate):
        run_cli(["training", "estimate", "p", "--dataset-id", "a", "--test-dataset-id", "c"])
    assert estimate.call_args.kwargs["config_overrides"]["data"]["sources"] == [
        {"dataset_id": "a", "roles": ["training"]},
        {"dataset_id": "c", "roles": ["testing"]},
    ]
