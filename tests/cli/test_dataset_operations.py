from unittest.mock import patch

from tests.typing_helpers import CliRunner


def test_dataset_ratio(run_cli: CliRunner) -> None:
    with patch("dagnam.datasets.split_by_ratio", return_value={"items": []}) as split:
        run_cli(["dataset", "split-by-ratio", "d", "v", '{"train":0.8,"test":0.2}', "--seed", "7"])
    split.assert_called_once_with("d", "v", {"train": 0.8, "test": 0.2}, seed=7)


def test_version_reports(run_cli: CliRunner) -> None:
    with patch("dagnam.datasets.list_version_reports", return_value={"items": []}) as reports:
        run_cli(["dataset", "reports", "d", "v", "--cursor", "c"])
    reports.assert_called_once_with("d", "v", cursor="c")


def test_explicit_and_scan(run_cli: CliRunner) -> None:
    for command, method, extra in [
        ("scan-pii", "scan_pii", []),
        ("split-explicit", "create_explicit_splits", ['{"train":[1]}']),
    ]:
        with patch("dagnam.datasets." + method) as start:
            start.return_value.initial.return_value = {"id": "o"}
            run_cli(["dataset", command, "d", "v", *extra, "--no-wait"])
            start.return_value.initial.assert_called_once()


def test_reports_all_walks_every_page(run_cli: CliRunner) -> None:
    pages = [{"items": [{"id": 1}], "next_cursor": "c"}, {"items": [], "next_cursor": None}]
    with patch("dagnam.datasets.list_version_reports", side_effect=pages) as reports:
        run_cli(["dataset", "reports", "d", "v", "--all"])
    assert [call.kwargs["cursor"] for call in reports.call_args_list] == [None, "c"]


def test_runs_lists_a_datasets_runs(run_cli: CliRunner) -> None:
    with patch("dagnam.datasets.runs", return_value={"items": [], "next_cursor": None}) as runs:
        run_cli(["dataset", "runs", "d", "--cursor", "c"])
    runs.assert_called_once_with("d", cursor="c")


def test_runs_all_walks_every_page(run_cli: CliRunner) -> None:
    pages = [{"items": [{"id": 1}], "next_cursor": "c"}, {"items": [], "next_cursor": None}]
    with patch("dagnam.datasets.runs", side_effect=pages) as runs:
        run_cli(["dataset", "runs", "d", "--all"])
    assert [call.kwargs["cursor"] for call in runs.call_args_list] == [None, "c"]
