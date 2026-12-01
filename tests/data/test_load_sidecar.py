"""Server mode reads exactly the files a sidecar lists, and ``file_path`` when it lists none."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

from PIL import Image
import pytest
from tests.data._plan_helpers import A, plan, source, write_sidecar

from dagnam import DagnamError, load_dataset, load_sources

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
    assert dataset.data_dir != root
    assert dataset.to_polars()["x"].to_list() == [1]


@pytest.mark.parametrize("extra", [{}, {"root": "", "files": [1]}, {"files": []}])
def test_file_path_is_read_without_a_root_and_files(
    server_mode: Path, extra: dict[str, object]
) -> None:
    (server_mode / "data.csv").write_text("x\n1\n", encoding="utf-8")
    _sidecar(server_mode, file_path=str(server_mode / "data.csv"), **extra)
    assert load_dataset(A).data_dir == server_mode


@pytest.mark.parametrize(
    "path",
    [
        "../outside.csv",
        "/etc/hosts",
        "",
        3,
        "C:x",
        "C:/x",
        "\\\\host\\share\\x",
        "\\x",
    ],
)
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


def test_only_the_listed_data_file_is_read(server_mode: Path) -> None:
    root = server_mode / "root"
    root.mkdir()
    (root / "a_unlisted.csv").write_text("x\n666\n", encoding="utf-8")
    (root / "b.csv").write_text("x\n1\n", encoding="utf-8")
    write_sidecar(server_mode, A, root, ["b.csv"])
    dataset = load_dataset(A)
    # The directory, not just the rows: which of two files a glob finds first is not fixed.
    assert [path.name for path in dataset.data_dir.iterdir()] == ["b.csv"]
    assert dataset.to_polars()["x"].to_list() == [1]


@pytest.mark.parametrize(
    ("fmt", "names"), [("csv", ["a.csv", "b.CSV"]), ("json", ["a.json", "b.jsonl"])]
)
def test_two_listed_data_files_are_refused_rather_than_one_ignored(
    server_mode: Path, fmt: str, names: list[str]
) -> None:
    for name in names:
        (server_mode / name).write_text("x\n1\n", encoding="utf-8")
    write_sidecar(server_mode, A, server_mode, names, format=fmt)
    with pytest.raises(ValueError, match="more than one data file"):
        load_dataset(A)


def test_a_media_dataset_may_list_many_files_of_its_format(server_mode: Path) -> None:
    names = ["cat/0.wav", "cat/1.wav"]
    for name in names:
        (server_mode / "root" / name).parent.mkdir(parents=True, exist_ok=True)
        (server_mode / "root" / name).write_bytes(b"x")
    write_sidecar(server_mode, A, server_mode / "root", names, format="wav", dataset_type="audio")
    assert sorted(p.name for p in (load_dataset(A).data_dir / "cat").iterdir()) == [
        "0.wav",
        "1.wav",
    ]


def test_a_folder_dataset_holds_only_the_listed_files(server_mode: Path) -> None:
    root = server_mode / "root"
    for name in ("cat/0.png", "cat/unlisted.png", "eel/unlisted.png", "_extracted/dog/old.png"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(root / name)
    write_sidecar(server_mode, A, root, ["cat/0.png"], format="image_folder", dataset_type="image")
    data_dir = load_dataset(A).data_dir
    found = sorted(p.relative_to(data_dir).as_posix() for p in data_dir.rglob("*") if p.is_file())
    assert found == ["cat/0.png"]


def test_a_listed_archive_is_not_extracted_beside_the_platforms_files(server_mode: Path) -> None:
    root = server_mode / "root"
    root.mkdir()
    Image.new("RGB", (4, 4)).save(server_mode / "one.png")
    with zipfile.ZipFile(root / "data.zip", "w") as archive:
        archive.write(server_mode / "one.png", "cat/0.png")
    write_sidecar(server_mode, A, root, ["data.zip"], format="image_folder", dataset_type="image")
    pool = load_sources(
        plan(source(0, A, split={"method": "random", "shares": {"train": 1}}, roles=["training"]))
    )
    loader: Any = pool.to_pytorch_loader(num_workers=0, image_size=(4, 4), batch_size=1)
    assert len(loader.dataset) == 1
    assert sorted(p.name for p in root.iterdir()) == ["data.zip"]


def test_a_listed_path_may_not_leave_the_root_through_a_linked_folder(server_mode: Path) -> None:
    root, outside = server_mode / "root", server_mode / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "data.csv").write_text("x\n666\n", encoding="utf-8")
    (root / "inner").symlink_to(outside, target_is_directory=True)
    write_sidecar(server_mode, A, root, ["inner/data.csv"])
    with pytest.raises(ValueError, match="Unsafe"):
        load_dataset(A)


def test_the_root_itself_may_be_a_link(server_mode: Path) -> None:
    (server_mode / "real").mkdir()
    (server_mode / "real" / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (server_mode / "root").symlink_to(server_mode / "real", target_is_directory=True)
    write_sidecar(server_mode, A, server_mode / "root", ["data.csv"])
    assert load_dataset(A).to_polars()["x"].to_list() == [1]


def test_loading_again_reuses_the_folder_of_links(server_mode: Path) -> None:
    for name in ("a.wav", "b.wav"):
        (server_mode / name).write_bytes(b"x")
    meta: dict[str, object] = {"format": "wav", "dataset_type": "audio"}
    write_sidecar(server_mode, A, server_mode, ["a.wav"], **meta)
    first = load_dataset(A).data_dir
    assert load_dataset(A).data_dir == first
    write_sidecar(server_mode, A, server_mode, ["a.wav", "b.wav"], **meta)
    other = load_dataset(A).data_dir
    assert other != first
    assert sorted(path.name for path in other.iterdir()) == ["a.wav", "b.wav"]


def test_links_that_cannot_be_made_say_why(
    server_mode: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, target: Path, target_is_directory: bool = False) -> None:
        raise OSError("a required privilege is not held")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    (server_mode / "data.csv").write_text("x\n1\n", encoding="utf-8")
    write_sidecar(server_mode, A, server_mode, ["data.csv"])
    with pytest.raises(DagnamError, match=r"privilege is not held.*symbolic links"):
        load_dataset(A)


def test_a_second_load_does_not_train_on_half_an_archive(
    server_mode: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = server_mode / "root"
    root.mkdir()
    with zipfile.ZipFile(root / "data.zip", "w") as archive:
        for name in ("cat/0.png", "cat/1.png"):
            archive.writestr(name, "x")
    write_sidecar(server_mode, A, root, ["data.zip"], format="image_folder", dataset_type="image")
    entry = source(0, A, split={"method": "random", "shares": {"train": 1}}, roles=["training"])

    def disk_full(*_: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(shutil, "copyfileobj", disk_full)
        with pytest.raises(OSError, match="disk full"):
            load_sources(plan(entry))
    loader: Any = load_sources(plan(entry)).to_pytorch_loader(num_workers=0)
    assert len(loader.dataset) == 2
