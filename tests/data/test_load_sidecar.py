"""Server mode reads a sidecar's ``root`` and ``files``, and ``file_path`` when there are none."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.data._plan_helpers import A

from dagnam import load_dataset

META = {"id": A, "name": "d", "format": "csv", "dataset_type": "tabular"}
COUNTS = {"num_samples": 1, "num_classes": 1}


def _sidecar(meta_dir: Path, **extra: object) -> None:
    (meta_dir / f"{A}.meta.json").write_text(
        json.dumps({**META, **COUNTS, **extra}), encoding="utf-8"
    )


def test_root_and_files_win_over_file_path(server_mode: Path) -> None:
    root = server_mode / "root"
    root.mkdir()
    (root / "data.csv").write_text("x\n1\n", encoding="utf-8")
    _sidecar(
        server_mode,
        root=str(root),
        files=[{"path": "data.csv", "bytes": 4, "sha256": None}],
        file_path="/nowhere/data.csv",
    )
    dataset = load_dataset(A)
    assert dataset.data_dir == root
    assert dataset.to_polars()["x"].to_list() == [1]


@pytest.mark.parametrize("extra", [{}, {"root": "", "files": [1]}, {"files": []}])
def test_file_path_is_read_without_a_root_and_files(
    server_mode: Path, extra: dict[str, object]
) -> None:
    (server_mode / "data.csv").write_text("x\n1\n", encoding="utf-8")
    _sidecar(server_mode, file_path=str(server_mode / "data.csv"), **extra)
    assert load_dataset(A).data_dir == server_mode


@pytest.mark.parametrize("path", ["../outside.csv", "/etc/hosts", "", 3])
def test_a_listed_path_must_stay_inside_the_root(server_mode: Path, path: object) -> None:
    _sidecar(server_mode, root=str(server_mode / "root"), files=[{"path": path}])
    with pytest.raises(ValueError, match="Unsafe"):
        load_dataset(A)


def test_a_listed_file_that_is_not_there(server_mode: Path) -> None:
    _sidecar(server_mode, root=str(server_mode), files=[{"path": "data.csv"}])
    with pytest.raises(FileNotFoundError, match=r"data\.csv"):
        load_dataset(A)


def test_a_files_entry_that_is_not_an_object(server_mode: Path) -> None:
    _sidecar(server_mode, root=str(server_mode), files=["data.csv"])
    with pytest.raises(ValueError, match="Unsafe"):
        load_dataset(A)
