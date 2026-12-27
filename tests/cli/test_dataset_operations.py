from unittest.mock import patch

import pytest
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


def test_delete_version_asks_first(run_cli: CliRunner) -> None:
    with patch("dagnam.datasets.delete_version") as delete:
        with patch("builtins.input", return_value="no"), pytest.raises(SystemExit):
            run_cli(["dataset", "delete-version", "d", "v"])
        delete.assert_not_called()
        run_cli(["dataset", "delete-version", "d", "v", "--yes"])
    delete.assert_called_once_with("d", "v")


def test_deleted_restore_and_cancel(run_cli: CliRunner) -> None:
    with patch("dagnam.datasets.list_deleted", return_value={"items": []}) as deleted:
        run_cli(["dataset", "deleted", "--limit", "5"])
    deleted.assert_called_once_with(limit=5, cursor=None)
    with patch("dagnam.datasets.restore", return_value={"id": "d"}) as restore:
        run_cli(["dataset", "restore", "d"])
    restore.assert_called_once_with("d")
    with patch("dagnam.datasets.cancel_operation", return_value={"id": "a"}) as cancel:
        run_cli(["dataset", "cancel-operation", "d", "a"])
    cancel.assert_called_once_with("d", "a")


def test_deleted_all_walks_every_page(run_cli: CliRunner) -> None:
    pages = [{"items": [{"id": 1}], "next_cursor": "c"}, {"items": [], "next_cursor": None}]
    with patch("dagnam.datasets.list_deleted", side_effect=pages) as deleted:
        run_cli(["dataset", "deleted", "--all"])
    assert [call.kwargs["cursor"] for call in deleted.call_args_list] == [None, "c"]
