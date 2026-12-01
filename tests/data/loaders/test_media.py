"""Coverage for dagnam.data.loaders.media: folder discovery and splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from dagnam.data.loaders import archive, media
from dagnam.data.loaders.media import (
    discover_class_folders,
    resolve_split_dir,
    select_split_indices,
    split_indices,
)

# ---------------------------------------------------------------- moved to ``archive``


def test_the_names_that_moved_to_archive_are_still_here() -> None:
    assert media.ensure_extracted is archive.ensure_extracted
    assert media.safe_extract_zip is archive.safe_extract_zip
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = media.no_such_name  # pyright: ignore[reportAttributeAccessIssue] -- the point of the test


# ---------------------------------------------------------------- discover_class_folders


def test_discover_class_folders_missing_root(tmp_path: Path) -> None:
    layout = discover_class_folders(tmp_path / "does-not-exist")
    assert layout.class_names == []
    assert not layout.has_explicit_splits


def test_discover_class_folders_unsplit_layout(tmp_path: Path) -> None:
    (tmp_path / "cat").mkdir()
    (tmp_path / "cat" / "a.jpg").write_bytes(b"x")
    (tmp_path / "dog").mkdir()
    (tmp_path / "dog" / "b.jpg").write_bytes(b"x")
    # An empty dir at root shouldn't count as a class
    (tmp_path / "empty").mkdir()
    layout = discover_class_folders(tmp_path)
    assert layout.has_explicit_splits is False
    assert layout.class_names == ["cat", "dog"]


def test_discover_class_folders_split_layout(tmp_path: Path) -> None:
    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            (d / "x.jpg").write_bytes(b"x")
    layout = discover_class_folders(tmp_path)
    assert layout.has_explicit_splits is True
    assert layout.splits == ["train", "val"]
    assert layout.class_names == ["cat", "dog"]


def test_discover_class_folders_split_dirs_without_classes_fall_through(tmp_path: Path) -> None:
    # train/ exists but is empty — falls back to unsplit detection on root subdirs.
    (tmp_path / "train").mkdir()
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "x.txt").write_bytes(b"x")
    layout = discover_class_folders(tmp_path)
    assert layout.has_explicit_splits is False
    assert layout.class_names == ["alpha"]


# ---------------------------------------------------------------- split_indices


def test_split_indices_partitions_completely() -> None:
    train, val, test = split_indices(100, val_ratio=0.2, test_ratio=0.1, seed=0)
    assert len(train) + len(val) + len(test) == 100
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)


# ---------------------------------------------------------------- resolve_split_dir


def test_resolve_split_dir_direct_match(tmp_path: Path) -> None:
    assert resolve_split_dir(tmp_path, "train", ["train", "val"]) == tmp_path / "train"


def test_resolve_split_dir_aliases(tmp_path: Path) -> None:
    assert resolve_split_dir(tmp_path, "val", ["train", "validation"]) == tmp_path / "validation"
    assert resolve_split_dir(tmp_path, "validation", ["train", "val"]) == tmp_path / "val"
    assert resolve_split_dir(tmp_path, "test", ["train", "dev"]) == tmp_path / "dev"


def test_resolve_split_dir_fallback_to_train(tmp_path: Path) -> None:
    assert resolve_split_dir(tmp_path, "val", ["train"]) == tmp_path / "train"


def test_resolve_split_dir_raises_when_no_match(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No directory found"):
        resolve_split_dir(tmp_path, "val", ["other"])


# ---------------------------------------------------------------- select_split_indices


def test_select_split_indices_partitions_disjointly() -> None:
    train = select_split_indices(100, "train", val_ratio=0.1, test_ratio=0.1, seed=42)
    val = select_split_indices(100, "val", val_ratio=0.1, test_ratio=0.1, seed=42)
    test = select_split_indices(100, "test", val_ratio=0.1, test_ratio=0.1, seed=42)
    assert len(train) == 80
    assert len(val) == 10
    assert len(test) == 10
    assert set(train) | set(val) | set(test) == set(range(100))
    assert not (set(train) & set(val))
    assert not (set(val) & set(test))


def test_select_split_indices_deterministic_by_seed() -> None:
    assert select_split_indices(50, "train", seed=7) == select_split_indices(50, "train", seed=7)
    assert select_split_indices(50, "train", seed=7) != select_split_indices(50, "train", seed=8)
