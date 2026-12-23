"""``dagnam evaluate`` and ``dagnam evaluations``."""

from __future__ import annotations

from collections.abc import Iterator
import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, override
from unittest import mock

import pytest

from dagnam._core.exceptions import APIError
from dagnam.resources.foundation import CatalogueRef, RunRef, VersionRef

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, PytestMonkeyPatch, StrCapture

LISTING: dict[str, Any] = {
    "offered": [
        {"key": "accuracy@1", "params": []},
        {"key": "top-k-accuracy@1", "params": [{"name": "k", "default": 5}]},
    ],
    "not_offered": [
        {"key": "bleu@1", "missing": ["reference"]},
        {"key": "fid@1", "missing": [], "reason": "not available yet"},
    ],
}
OPTIONS: dict[str, Any] = {
    "default": {"class": "a10g", "gpu_count": 1},
    "options": [
        {
            "class": "a10g",
            "gpu_count": 1,
            "selectable": True,
            "credits_per_hour": 170,
            "credits_min": 3,
            "credits_max": 9,
            "rate_id": "rate-1",
        }
    ],
}
LIST = ["evaluate", "--version", "v1", "--dataset-version", "dv1"]
SCORE = [*LIST, "--project", "p1", "--scorer", "accuracy@1"]


class Terminal(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


@pytest.fixture
def api() -> Iterator[mock.MagicMock]:
    """The evaluation calls, faked; each is a child of the returned mock."""
    calls = mock.MagicMock()
    calls.list_scorers.return_value = LISTING
    calls.evaluation_compute_options.return_value = OPTIONS
    calls.evaluate.return_value = {"run_id": "e1", "training_job_id": "j1"}
    with mock.patch.multiple(
        "dagnam.resources.foundation",
        list_scorers=calls.list_scorers,
        evaluation_compute_options=calls.evaluation_compute_options,
        evaluate=calls.evaluate,
        get_evaluation=calls.get_evaluation,
    ):
        yield calls


@pytest.mark.parametrize(
    ("flag", "subject"),
    [("--version", VersionRef("x")), ("--catalogue", CatalogueRef("x")), ("--run", RunRef("x"))],
)
def test_without_a_scorer_the_offered_ones_are_listed(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock, flag: str, subject: object
) -> None:
    assert run_cli(["evaluate", flag, "x", "--dataset-version", "dv1"]) == 0
    api.list_scorers.assert_called_once_with(subject, "dv1", "test")
    api.evaluate.assert_not_called()
    out = capsys.readouterr().out
    assert "  accuracy@1\n" in out
    assert "  top-k-accuracy@1  (k=5)\n" in out
    assert "  bleu@1  needs reference\n" in out
    assert "  fid@1  not available yet\n" in out
    assert "--scorer KEY" in out


def test_a_listing_with_nothing_offered_says_so(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock
) -> None:
    api.list_scorers.return_value = {"offered": [], "not_offered": [{"key": "mae@1"}]}
    assert run_cli([*LIST, "--split", "validation"]) == 0
    assert api.list_scorers.call_args.args[2] == "validation"
    out = capsys.readouterr().out
    assert "No scorer can score this model on this split." in out
    assert "  mae@1  -" in out
    assert "--scorer KEY" not in out


def test_a_listing_can_be_saved_and_printed_as_json(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock, tmp_path: Path
) -> None:
    saved = tmp_path / "scorers.json"
    assert run_cli([*LIST, "--json", "--output", str(saved)]) == 0
    assert json.loads(capsys.readouterr().out) == LISTING
    assert json.loads(saved.read_text(encoding="utf-8")) == LISTING


def test_yes_shows_the_price_and_starts_at_it(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock, tmp_path: Path
) -> None:
    saved = tmp_path / "run.json"
    more = ["--baseline-version", "v0", "--max-examples", "20", "--confirm-resource-warning"]
    assert run_cli([*SCORE, *more, "--yes", "--output", str(saved)]) == 0
    request = {
        "project_id": "p1",
        "subject": VersionRef("v1"),
        "baseline": VersionRef("v0"),
        "dataset_version_id": "dv1",
        "dataset_split": "test",
        "scorer_keys": ["accuracy@1"],
        "max_examples": 20,
        "confirm_resource_warning": True,
    }
    api.evaluation_compute_options.assert_called_once_with(**request)
    api.evaluate.assert_called_once_with(**request, rate_id="rate-1")
    captured = capsys.readouterr()
    assert "a10g:1 170 credits/hour, 3-9 credits estimated" in captured.err
    assert "Next: dagnam evaluations show e1" in captured.err
    assert json.loads(saved.read_text(encoding="utf-8"))["run_id"] == "e1"


def test_the_confirmation_starts_the_run_on_yes(
    run_cli: CliRunner, monkeypatch: PytestMonkeyPatch, api: mock.MagicMock
) -> None:
    monkeypatch.setattr("sys.stdin", Terminal("yes\n"))
    assert run_cli(SCORE) == 0
    api.evaluate.assert_called_once()


@pytest.mark.parametrize("reply", ["no\n", "\n"])
def test_the_confirmation_starts_nothing_otherwise(
    run_cli: CliRunner, monkeypatch: PytestMonkeyPatch, api: mock.MagicMock, reply: str
) -> None:
    monkeypatch.setattr("sys.stdin", Terminal(reply))
    with pytest.raises(SystemExit):
        run_cli(SCORE)
    api.evaluate.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([*LIST, "--scorer", "accuracy@1"], "needs --project"),
        (SCORE, "add --yes"),
    ],
)
def test_nothing_is_priced_without_a_project_or_a_way_to_confirm(
    run_cli: CliRunner,
    monkeypatch: PytestMonkeyPatch,
    capsys: StrCapture,
    api: mock.MagicMock,
    argv: list[str],
    message: str,
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with pytest.raises(SystemExit):
        run_cli(argv)
    assert message in capsys.readouterr().err
    api.evaluation_compute_options.assert_not_called()


def test_a_price_without_a_rate_starts_nothing(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock
) -> None:
    row = {**OPTIONS["options"][0], "rate_id": None}
    api.evaluation_compute_options.return_value = {**OPTIONS, "options": [row]}
    with pytest.raises(SystemExit):
        run_cli([*SCORE, "--yes"])
    assert "No current rate" in capsys.readouterr().err
    api.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "argv",
    [
        ["evaluate", "--dataset-version", "dv1"],
        [*LIST, "--run", "j1"],
    ],
)
def test_no_subject_and_two_subjects_are_refused(
    run_cli: CliRunner, api: mock.MagicMock, argv: list[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        run_cli(argv)
    assert refused.value.code == 2
    api.list_scorers.assert_not_called()


def test_a_refusal_is_printed_with_its_code(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock
) -> None:
    api.list_scorers.side_effect = APIError(
        422, "nothing can run this model", code="evaluation_subject_unsupported"
    )
    assert run_cli(LIST) == 1
    err = capsys.readouterr().err
    assert "nothing can run this model" in err
    assert "evaluation_subject_unsupported" in err


def test_show_prints_each_result(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock
) -> None:
    api.get_evaluation.return_value = {
        "run_id": "e1",
        "training_job_id": "j1",
        "dataset_split": "test",
        "results": [
            {
                "role": "subject",
                "scorer_key": "accuracy@1",
                "value": 0.91,
                "sample_count": 1000,
                "interval_low": 0.891,
                "interval_high": 0.927,
            },
            {"scorer_key": "mae@1", "value": None, "sample_count": 10},
        ],
    }
    assert run_cli(["evaluations", "show", "e1"]) == 0
    api.get_evaluation.assert_called_once_with("e1")
    out = capsys.readouterr().out
    assert "Evaluation run e1" in out
    assert "0.891 to 0.927" in out
    assert "accuracy@1" in out
    assert "mae@1" in out


def test_an_output_that_cannot_be_written_still_shows_the_started_run(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock, tmp_path: Path
) -> None:
    missing = tmp_path / "missing" / "run.json"
    assert run_cli([*SCORE, "--yes", "--output", str(missing)]) == 1
    assert json.loads(capsys.readouterr().out)["run_id"] == "e1"


@pytest.mark.parametrize(
    ("results", "first"),
    [([], "No scores."), ([{"scorer_key": "mae@1", "value": 1, "sample_count": 2}], "mae@1")],
)
def test_show_says_why_a_scorer_was_skipped(
    run_cli: CliRunner,
    capsys: StrCapture,
    api: mock.MagicMock,
    results: list[dict[str, object]],
    first: str,
) -> None:
    api.get_evaluation.return_value = {
        "run_id": "e1",
        "results": results,
        "scorers_absent": [{"key": "roc-auc@1", "reason": "one class only"}],
    }
    assert run_cli(["evaluations", "show", "e1"]) == 0
    out = capsys.readouterr().out
    assert first in out
    assert "Not scored:\n  roc-auc@1  one class only\n" in out


def test_show_says_when_there_are_no_scores_yet(
    run_cli: CliRunner, capsys: StrCapture, api: mock.MagicMock
) -> None:
    api.get_evaluation.return_value = {"run_id": "e1", "results": []}
    assert run_cli(["evaluations", "show", "e1"]) == 0
    assert "No scores yet." in capsys.readouterr().out


def test_evaluations_predictions_prints_the_saved_file(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    download = mock.Mock(return_value="out/r1-predictions.jsonl")
    with mock.patch("dagnam.resources.foundation.download_predictions", download):
        run_cli(["evaluations", "predictions", "r1", "--output-dir", "out"])
    download.assert_called_once_with("r1", "out")
    assert "r1-predictions.jsonl" in capsys.readouterr().out
