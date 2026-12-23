"""Paid training previews and dataset overrides."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest import mock

import pytest

from dagnam._core.exceptions_platform import PriceChangedError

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


def test_create_sends_the_chosen_class_count_and_rate(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    def create(*args: object, **kwargs: object) -> dict[str, str]:
        output = capsys.readouterr().err
        for text in ("demo", "19", "3", "8"):
            assert text in output
        assert kwargs["compute"] == {"class": "demo", "gpu_count": 2}
        assert kwargs["rate_id"] == "r"
        return {"id": "j"}

    with (
        mock.patch("dagnam.resources.training.compute_options", return_value=OPTIONS),
        mock.patch("dagnam.create_training_job", create),
    ):
        run_cli(["training", "create", "p", "--gpu", "demo:2"])


def test_dataset_flags_build_the_data_member(run_cli: CliRunner) -> None:
    with mock.patch("dagnam.create_training_job", return_value={"id": "j"}) as create:
        run_cli(
            [
                "training",
                "create",
                "p",
                "--execution-mode",
                "local",
                "--dataset-id",
                "d:train",
                "--dataset-id",
                "d:val",
                "--dataset-version",
                "d=v",
                "--seed",
                "0",
                "--train-split",
                "0.9",
            ]
        )
    assert create.call_args.kwargs["config_overrides"]["data"] == {
        "sources": [{"dataset_id": "d", "roles": ["training", "validation"], "version": "v"}],
        "seed": 0,
        "splits": {"train": 0.9},
    }


def test_a_moved_price_tells_the_user_to_run_options_again(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    with (
        mock.patch("dagnam.resources.training.compute_options", return_value=OPTIONS),
        mock.patch("dagnam.create_training_job", side_effect=PriceChangedError("changed")),
    ):
        with pytest.raises(SystemExit):
            run_cli(["training", "create", "p"])
    assert "options again" in capsys.readouterr().err


def test_cli_prints_the_way_out(run_cli: CliRunner, capsys: StrCapture) -> None:
    options = {
        "options": [
            {
                "class": "demo",
                "gpu_count": 1,
                "selectable": False,
                "reason": "too large",
                "suggestion": {"class": "larger"},
            }
        ]
    }
    with mock.patch("dagnam.resources.training.compute_options", return_value=options):
        with pytest.raises(SystemExit):
            run_cli(["training", "create", "p", "--gpu", "demo"])
    assert "larger" in capsys.readouterr().err


def test_options_and_pause(run_cli: CliRunner, capsys: StrCapture) -> None:
    with mock.patch("dagnam.resources.training.compute_options", return_value=OPTIONS):
        run_cli(["training", "options", "p"])
        assert "demo" in capsys.readouterr().out
    with mock.patch("dagnam.resources.training.pause_training_job", return_value={"id": "j"}):
        run_cli(["training", "pause", "j"])
        assert '"id"' in capsys.readouterr().out


def test_an_unknown_dataset_role_is_refused_before_the_request(run_cli: CliRunner) -> None:
    with mock.patch("dagnam.create_training_job") as create, pytest.raises(SystemExit):
        run_cli(["training", "create", "p", "--dataset-id", "d:holdout"])
    create.assert_not_called()


FOUNDATION = ["training", "options", "p", "--base", "b", "--recipe", "k"]


def test_options_prices_a_fine_tune_of_a_base(run_cli: CliRunner, capsys: StrCapture) -> None:
    with mock.patch("dagnam.resources.foundation.compute_options", return_value=OPTIONS) as priced:
        run_cli([*FOUNDATION, "--dataset-version", "v", "--hyperparameters", '{"a": 1}'])
    priced.assert_called_once_with(
        project_id="p",
        base_catalog_entry_id="b",
        dataset_version_id="v",
        recipe_key="k",
        hyperparameters={"a": 1},
    )
    assert "19 credits/hour" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--dataset-version", "v", "--dataset-version", "w"],
        ["--dataset-version", "v", "--hyperparameters", "[]"],
        ["--dataset-version", "v", "--hyperparameters", "{"],
    ],
)
def test_options_refuses_an_incomplete_fine_tune(run_cli: CliRunner, extra: list[str]) -> None:
    with (
        mock.patch("dagnam.resources.foundation.compute_options") as priced,
        pytest.raises(SystemExit),
    ):
        run_cli([*FOUNDATION, *extra])
    priced.assert_not_called()


@pytest.mark.parametrize("extra", [["--recipe", "k"], ["--hyperparameters", "{}"]])
def test_options_refuses_fine_tune_flags_without_a_base(
    run_cli: CliRunner, capsys: StrCapture, extra: list[str]
) -> None:
    with (
        mock.patch("dagnam.resources.training.compute_options") as priced,
        pytest.raises(SystemExit),
    ):
        run_cli(["training", "options", "p", *extra])
    priced.assert_not_called()
    assert "--base" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [["--config", "{}"], ["--epochs", "3"], ["--max-duration-seconds", "60"], ["--seed", "0"]],
)
def test_options_refuses_design_run_flags_with_a_base(
    run_cli: CliRunner, capsys: StrCapture, extra: list[str]
) -> None:
    with (
        mock.patch("dagnam.resources.foundation.compute_options") as priced,
        pytest.raises(SystemExit),
    ):
        run_cli([*FOUNDATION, "--dataset-version", "v", *extra])
    priced.assert_not_called()
    assert extra[0] in capsys.readouterr().err


def test_create_at_a_quoted_rate_sends_that_rate_not_the_current_one(run_cli: CliRunner) -> None:
    with (
        mock.patch("dagnam.resources.training.compute_options", return_value=OPTIONS),
        mock.patch("dagnam.create_training_job", return_value={"id": "j"}) as create,
    ):
        run_cli(["training", "create", "p", "--rate-id", "quoted"])
    assert create.call_args.kwargs["rate_id"] == "quoted"
    assert create.call_args.kwargs["compute"] is None


def test_a_quoted_rate_is_refused_for_a_local_run(run_cli: CliRunner, capsys: StrCapture) -> None:
    argv = ["training", "create", "p", "--execution-mode", "local", "--rate-id", "quoted"]
    with mock.patch("dagnam.create_training_job") as create, pytest.raises(SystemExit):
        run_cli(argv)
    create.assert_not_called()
    assert "platform execution" in capsys.readouterr().err
