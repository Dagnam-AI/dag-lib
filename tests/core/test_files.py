"""``dagnam._core.files``: writes that follow no link and leave no half file."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from dagnam._core import files


def test_the_new_content_takes_the_old_files_place(tmp_path: Path) -> None:
    dest = tmp_path / "a"
    dest.write_bytes(b"old")
    files.write_bytes(dest, b"new")
    assert dest.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


def test_a_write_that_fails_leaves_the_file_as_it_was(tmp_path: Path) -> None:
    dest = tmp_path / "a"
    dest.write_bytes(b"old")

    def half() -> None:
        with files.replacing(dest) as handle:
            handle.write(b"ha")
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        half()
    assert dest.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks and POSIX modes")
def test_a_link_at_the_destination_is_replaced_not_followed(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.write_bytes(b"mine")
    dest = tmp_path / "a"
    dest.symlink_to(other)
    files.write_bytes(dest, b"new", mode=0o600)
    assert other.read_bytes() == b"mine"
    assert not dest.is_symlink()
    assert (dest.read_bytes(), dest.stat().st_mode & 0o777) == (b"new", 0o600)


def test_only_a_plain_file_with_one_name_is_resumed(tmp_path: Path) -> None:
    partial = tmp_path / "a.part"
    assert files.resume_size(partial) == 0
    partial.write_bytes(b"abc")
    assert files.resume_size(partial) == 3
    os.link(partial, tmp_path / "second")
    assert files.resume_size(partial) == 0
    assert files.resume_size(tmp_path) == 0


def test_a_partial_is_created_then_appended_to(tmp_path: Path) -> None:
    partial = tmp_path / "a.part"
    for chunk in (b"ab", b"cd"):
        with files.open_partial(partial) as handle:
            handle.write(chunk)
    assert partial.read_bytes() == b"abcd"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks")
@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_a_link_is_not_appended_to(tmp_path: Path, kind: str) -> None:
    other = tmp_path / "other"
    other.write_bytes(b"mine")
    partial = tmp_path / "a.part"
    if kind == "symbolic":
        partial.symlink_to(other)
    else:
        os.link(other, partial)
    with pytest.raises(OSError, match=r"link|plain"):
        files.open_partial(partial)
    assert other.read_bytes() == b"mine"
