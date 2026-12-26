"""CLI dataset subcommand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.typing_helpers import CliRunner, PytestMonkeyPatch, StrCapture


# ---------------------------------------------------------------- dataset


def test_dataset_list_empty(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    with mock.patch(
        "dagnam._core.client.DagnamClient.list_datasets",
        return_value={"items": [], "next_cursor": None},
    ):
        run_cli(["dataset", "list"])
    assert "No datasets found" in capsys.readouterr().out


def test_dataset_list_with_rows(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    with mock.patch(
        "dagnam._core.client.DagnamClient.list_datasets",
        return_value={
            "items": [
                {
                    "id": "ds-1",
                    "name": "Iris",
                    "format": "csv",
                    "num_samples": 150,
                    "dataset_type": "tabular",
                }
            ],
            "next_cursor": None,
        },
    ):
        run_cli(["dataset", "list"])
    out = capsys.readouterr().out
    assert "ds-1" in out
    assert "Iris" in out


def test_dataset_list_json_forwards_filters_and_overrides(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    # The API key is resolved from the environment/config, never a CLI flag
    # (an --api-key argv value would leak via ps/shell history).
    monkeypatch.setenv("DAGNAM_API_KEY", "key")
    list_datasets = mock.Mock(return_value={"items": [{"id": "ds-1"}], "next_cursor": None})
    with mock.patch("dagnam._core.client.DagnamClient") as client:
        client.return_value.list_datasets = list_datasets
        run_cli(
            [
                "dataset",
                "list",
                "--type",
                "tabular",
                "--search",
                "iris",
                "--api-url",
                "https://example.test",
                "--json",
            ]
        )
    client.assert_called_once_with("https://example.test", "key")
    list_datasets.assert_called_once_with(
        dataset_type="tabular",
        search="iris",
        scope="all",
        cursor=None,
        limit=None,
        source_type=None,
        format=None,
        analysis_status=None,
        sort_by=None,
        order=None,
    )
    assert json.loads(capsys.readouterr().out) == {"items": [{"id": "ds-1"}], "next_cursor": None}


def test_dataset_list_autherror_exits(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch, tmp_path: Path
) -> None:
    from pathlib import Path

    monkeypatch.delenv("DAGNAM_API_KEY", raising=False)
    # Redirect config to an empty location so auth resolution fails.
    monkeypatch.setattr("dagnam._core.config.CONFIG_FILE", Path(tmp_path) / "missing.json")
    assert run_cli(["dataset", "list"]) == 1
    err = capsys.readouterr().err
    assert "Error: authentication failed" in err
    assert "dagnam login" in err


def test_dataset_list_apierror_exits(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    from dagnam._core.exceptions import APIError

    with mock.patch(
        "dagnam._core.client.DagnamClient.list_datasets",
        side_effect=APIError(500, "boom"),
    ):
        assert run_cli(["dataset", "list"]) == 1
    err = capsys.readouterr().err
    assert "Error: the Dagnam API had an internal error (HTTP 500)" in err
    assert "boom" in err


def test_dataset_versions_empty(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    with mock.patch(
        "dagnam._core.client.DagnamClient.list_dataset_versions",
        return_value={"items": [], "next_cursor": None},
    ):
        run_cli(["dataset", "versions", "ds-1"])
    assert "No dataset versions found" in capsys.readouterr().out


def test_dataset_versions_with_rows(
    run_cli: CliRunner,
    capsys: StrCapture,
    monkeypatch: PytestMonkeyPatch,
    dataset_version_factory: Callable[..., dict[str, object]],
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    v1 = dataset_version_factory(version_number=1, created_at="2026-01-01T00:00:00Z")
    v2 = dataset_version_factory(
        version_number=2,
        id="c2d3e4f5-6a7b-4c8d-9e0f-1a2b3c4d5e6f",
        created_at="2026-02-01T00:00:00Z",
        num_samples=150,
    )
    with mock.patch(
        "dagnam._core.client.DagnamClient.list_dataset_versions",
        return_value={"items": [v1, v2], "next_cursor": None},
    ):
        run_cli(["dataset", "versions", "ds-1"])
    out = capsys.readouterr().out
    # The rendered table must surface the real addressable identifiers ---
    # version_number and id --- not just exit cleanly on a fabricated shape.
    assert str(v1["version_number"]) in out
    assert str(v2["version_number"]) in out
    assert str(v1["id"]) in out
    assert str(v2["id"]) in out


def test_dataset_versions_json(
    run_cli: CliRunner,
    capsys: StrCapture,
    monkeypatch: PytestMonkeyPatch,
    dataset_version_factory: Callable[..., dict[str, object]],
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    version = dataset_version_factory()
    versions = mock.Mock(return_value={"items": [version], "next_cursor": None})
    with mock.patch("dagnam._core.client.DagnamClient") as client:
        client.return_value.list_dataset_versions = versions
        run_cli(["dataset", "versions", "ds-1", "--json"])
    versions.assert_called_once_with("ds-1")
    assert json.loads(capsys.readouterr().out) == {"items": [version], "next_cursor": None}


def test_dataset_versions_apierror_exits(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    from dagnam._core.exceptions import APIError

    with mock.patch(
        "dagnam._core.client.DagnamClient.list_dataset_versions",
        side_effect=APIError(500, "boom"),
    ):
        assert run_cli(["dataset", "versions", "ds-1"]) == 1
    err = capsys.readouterr().err
    assert "Error: the Dagnam API had an internal error (HTTP 500)" in err
    assert "boom" in err


def _no_roles_version(monkeypatch: PytestMonkeyPatch) -> None:
    """``dataset info`` reads the dataset too, for the roles version."""
    monkeypatch.setattr("dagnam._core.client.DagnamClient.get_dataset", lambda _self, _id: {})


def test_dataset_info(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    _no_roles_version(monkeypatch)
    with mock.patch(
        "dagnam._core.client.DagnamClient.get_dataset_meta",
        return_value={
            "id": "ds-1",
            "schema": {"col1": "int"},
            "class_names": ["a", "b"],
        },
    ):
        run_cli(["dataset", "info", "ds-1"])
    out = capsys.readouterr().out
    assert "id: ds-1" in out
    assert "col1: int" in out
    assert "class_names: a, b" in out


def test_dataset_info_redacts_signed_download_url_by_default(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    _no_roles_version(monkeypatch)
    with mock.patch(
        "dagnam._core.client.DagnamClient.get_dataset_meta",
        return_value={
            "id": "ds-1",
            "download_url": "https://signed.example/file?token=secret",
        },
    ):
        run_cli(["dataset", "info", "ds-1"])

    out = capsys.readouterr().out
    assert "download_url: <redacted>" in out
    assert "token=secret" not in out


def test_dataset_info_apierror_exits(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    from dagnam._core.exceptions import APIError

    _no_roles_version(monkeypatch)
    with mock.patch(
        "dagnam._core.client.DagnamClient.get_dataset_meta",
        side_effect=APIError(500, "boom"),
    ):
        assert run_cli(["dataset", "info", "ds-1"]) == 1
    err = capsys.readouterr().err
    assert "Error: the Dagnam API had an internal error (HTTP 500)" in err
    assert "boom" in err


def test_dataset_download(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    with mock.patch("dagnam.load_dataset", return_value=None):
        run_cli(["dataset", "download", "ds-1"])
    assert "downloaded" in capsys.readouterr().out


def test_dataset_download_passes_output_dir_to_loader(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    output_dir = tmp_path / "downloads"
    with mock.patch("dagnam.load_dataset", return_value=None) as load_dataset:
        run_cli(["dataset", "download", "ds-1", "--output-dir", str(output_dir)])

    load_dataset.assert_called_once_with("ds-1", cache_dir=str(output_dir), show_progress=False)
    assert str(output_dir / "ds-1") in capsys.readouterr().out


def test_dataset_download_no_progress_passes_loader_flag(
    run_cli: CliRunner, monkeypatch: PytestMonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    output_dir = tmp_path / "downloads"
    with mock.patch("dagnam.load_dataset", return_value=None) as load_dataset:
        run_cli(["dataset", "download", "ds-1", "--output-dir", str(output_dir), "--no-progress"])

    load_dataset.assert_called_once_with("ds-1", cache_dir=str(output_dir), show_progress=False)


def test_dataset_download_apierror_exits(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    from dagnam._core.exceptions import APIError

    with mock.patch("dagnam.load_dataset", side_effect=APIError(500, "boom")):
        assert run_cli(["dataset", "download", "ds-1"]) == 1
    err = capsys.readouterr().err
    assert "Error: the Dagnam API had an internal error (HTTP 500)" in err
    assert "boom" in err


def test_dataset_info_writes_output_file(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    output = tmp_path / "ds.json"
    _no_roles_version(monkeypatch)
    with mock.patch(
        "dagnam._core.client.DagnamClient.get_dataset_meta",
        return_value={"id": "ds-1", "name": "Iris"},
    ):
        run_cli(["dataset", "info", "ds-1", "--output", str(output)])
    assert json.loads(output.read_text(encoding="utf-8"))["id"] == "ds-1"


def test_dataset_info_json_mode(
    run_cli: CliRunner, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    _no_roles_version(monkeypatch)
    with mock.patch(
        "dagnam._core.client.DagnamClient.get_dataset_meta",
        return_value={"id": "ds-1", "name": "Iris"},
    ):
        run_cli(["dataset", "info", "ds-1", "--json"])
    assert json.loads(capsys.readouterr().out) == {"id": "ds-1", "name": "Iris"}


# ---------------------------------------------------------------- upload / import-url


def test_dataset_upload(run_cli: CliRunner, capsys: StrCapture, tmp_path: Path) -> None:
    data_file = tmp_path / "data.csv"
    data_file.write_text("a,b\n1,2\n")
    with mock.patch("dagnam.datasets.upload") as m:
        m.return_value.wait.return_value.result.return_value = {"id": "ds1", "name": "my-ds"}
        assert (
            run_cli(
                [
                    "dataset",
                    "upload",
                    str(data_file),
                    "--name",
                    "my-ds",
                    "--type",
                    "tabular",
                    "--format",
                    "csv",
                ]
            )
            == 0
        )
    m.assert_called_once_with(
        str(data_file),
        "my-ds",
        "tabular",
        "csv",
        description=None,
        visibility="private",
        license=None,
    )
    assert json.loads(capsys.readouterr().out)["id"] == "ds1"


def test_dataset_upload_takes_the_json_flag_and_prints_the_same(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    data_file = tmp_path / "data.csv"
    data_file.write_text("a\n1\n")
    args = ["dataset", "upload", str(data_file), "--type", "tabular", "--format", "csv"]
    with mock.patch("dagnam.datasets.upload") as m:
        m.return_value.wait.return_value.result.return_value = {"id": "ds1"}
        assert run_cli(args) == 0
        plain = capsys.readouterr().out
        assert run_cli([*args, "--json"]) == 0
    assert capsys.readouterr().out == plain
    assert json.loads(plain) == {"id": "ds1"}


def test_dataset_upload_name_defaults_to_stem(run_cli: CliRunner, tmp_path: Path) -> None:
    data_file = tmp_path / "iris.csv"
    data_file.write_text("x\n")
    with mock.patch("dagnam.datasets.upload") as m:
        m.return_value.wait.return_value.result.return_value = {}
        run_cli(["dataset", "upload", str(data_file), "--type", "tabular", "--format", "csv"])
    assert m.call_args.args[1] == "iris"


def test_dataset_upload_missing_file_exits_1(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    with mock.patch("dagnam.datasets.upload") as m, pytest.raises(SystemExit) as exc_info:
        run_cli(
            [
                "dataset",
                "upload",
                str(tmp_path / "nope.csv"),
                "--type",
                "tabular",
                "--format",
                "csv",
            ]
        )
    assert exc_info.value.code == 1
    m.assert_not_called()
    assert "No such file" in capsys.readouterr().err


def test_dataset_import_url_waits_for_task(run_cli: CliRunner, capsys: StrCapture) -> None:
    op = mock.MagicMock()
    op.wait.return_value.result.return_value = {"id": "ds9", "status": "completed"}
    with mock.patch("dagnam.datasets.upload_from_url", return_value=op) as m:
        assert (
            run_cli(
                [
                    "dataset",
                    "import-url",
                    "https://x.test/d.parquet",
                    "--name",
                    "remote",
                    "--type",
                    "tabular",
                    "--format",
                    "parquet",
                ]
            )
            == 0
        )
    m.assert_called_once_with(
        "https://x.test/d.parquet",
        "remote",
        "tabular",
        "parquet",
        description=None,
        visibility="private",
    )
    op.wait.assert_called_once()
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


def test_dataset_import_url_no_wait_prints_task(run_cli: CliRunner, capsys: StrCapture) -> None:
    op = mock.MagicMock()
    op.initial.return_value = {"task_id": "t1", "status": "pending"}
    with mock.patch("dagnam.datasets.upload_from_url", return_value=op):
        assert (
            run_cli(
                [
                    "dataset",
                    "import-url",
                    "https://x.test/d.csv",
                    "--name",
                    "remote",
                    "--type",
                    "tabular",
                    "--format",
                    "csv",
                    "--no-wait",
                ]
            )
            == 0
        )
    op.wait.assert_not_called()
    assert json.loads(capsys.readouterr().out)["task_id"] == "t1"


def test_dataset_upload_no_wait_prints_the_initial_answer(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    data_file = tmp_path / "d.csv"
    data_file.write_text("x\n")
    with mock.patch("dagnam.datasets.upload") as upload:
        upload.return_value.initial.return_value = {"id": "d"}
        run_cli(
            [
                "dataset",
                "upload",
                str(data_file),
                "--type",
                "tabular",
                "--format",
                "csv",
                "--no-wait",
            ]
        )
    upload.return_value.wait.assert_not_called()
    assert json.loads(capsys.readouterr().out) == {"id": "d"}
