"""Coverage for dagnam.data.loaders.archive: extraction, completeness and safety."""

from __future__ import annotations

import io
from pathlib import Path
import shutil
import tarfile
from typing import IO
from unittest.mock import MagicMock
import zipfile

import pytest

from dagnam._core.exceptions import DagnamError
from dagnam.data.loaders.archive import (
    _MAX_ARCHIVE_MEMBERS,
    _safe_extract_tar,
    _validate_archive_size,
    ensure_extracted,
    safe_extract_zip,
)

# ---------------------------------------------------------------- ensure_extracted


def test_ensure_extracted_no_archive_returns_data_dir(tmp_path: Path) -> None:
    assert ensure_extracted(tmp_path) == tmp_path


def test_ensure_extracted_already_extracted(tmp_path: Path) -> None:
    e = tmp_path / "_extracted"
    e.mkdir()
    (e / "data").write_bytes(b"x")
    assert ensure_extracted(tmp_path) == e


def test_ensure_extracted_zip_with_single_top_level_dir(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("root/file.txt", "hi")
        zf.writestr("root/sub/file2.txt", "hi")
    result = ensure_extracted(tmp_path)
    assert result.name == "root"
    assert (result / "file.txt").read_text() == "hi"


def test_ensure_extracted_zip_multiple_top_level(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a/x.txt", "a")
        zf.writestr("b/y.txt", "b")
    result = ensure_extracted(tmp_path)
    assert result == tmp_path / "_extracted"


def test_ensure_extracted_tar(tmp_path: Path) -> None:
    archive = tmp_path / "data.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        data = b"hello"
        info = tarfile.TarInfo(name="root/file.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    result = ensure_extracted(tmp_path)
    assert (result / "file.txt").read_text() == "hello"


@pytest.mark.parametrize(
    ("members", "root"),
    [
        (["pets/cat/0.png", "pets/dog/0.png"], "_extracted/pets"),
        (["pets/train/cat/0.png"], "_extracted/pets"),
        (["pets/cat/0.png"], "_extracted/pets"),
        (["root/file.txt"], "_extracted/root"),
        (["cat/0.png", "dog/0.png"], "_extracted"),
        # One class and no wrapper: the folder is the class, not something to step into.
        (["cat/0.png", "cat/1.PNG"], "_extracted"),
        (["dog/0.wav"], "_extracted"),
    ],
)
def test_ensure_extracted_answers_the_same_root_on_every_call(
    tmp_path: Path, members: list[str], root: str
) -> None:
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
        for member in members:
            zf.writestr(member, "x")
    assert [ensure_extracted(tmp_path) for _ in range(2)] == [tmp_path / root] * 2


def test_ensure_extracted_unknown_archive_returns_data_dir(tmp_path: Path) -> None:
    # File matches the glob but is neither zip nor tar.
    (tmp_path / "stray.zip").write_bytes(b"not really a zip")
    assert ensure_extracted(tmp_path) == tmp_path


def _two_classes(data_dir: Path) -> None:
    with zipfile.ZipFile(data_dir / "data.zip", "w") as zf:
        zf.writestr("cat/0.png", "x")
        zf.writestr("dog/0.png", "x")


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.png"))


def test_an_extraction_that_failed_part_way_is_done_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_classes(tmp_path)
    copy = shutil.copyfileobj
    calls: list[int] = []

    def fail_on_the_second(source: IO[bytes], target: IO[bytes]) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        copy(source, target)

    monkeypatch.setattr(shutil, "copyfileobj", fail_on_the_second)
    with pytest.raises(OSError, match="disk full"):
        ensure_extracted(tmp_path)
    assert _names(tmp_path) == [".dagnam-extract.lock", "data.zip"]
    assert _files(ensure_extracted(tmp_path)) == ["cat/0.png", "dog/0.png"]


def test_a_part_left_by_an_earlier_run_is_not_taken_for_the_whole(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    (tmp_path / "_extracted" / "cat").mkdir(parents=True)
    (tmp_path / "_extracted" / "cat" / "0.png").write_bytes(b"x")
    assert _files(ensure_extracted(tmp_path)) == ["cat/0.png", "dog/0.png"]


@pytest.mark.parametrize("finished", [True, False])
def test_only_another_finished_extraction_excuses_a_failed_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    _two_classes(tmp_path)
    rename = Path.rename

    def lose(staging: Path, target: Path) -> Path:
        if finished:  # another process put its own complete folder there first
            shutil.copytree(staging, target)
            return rename(staging, target)  # fails: the target is not empty
        raise OSError("cannot rename")

    monkeypatch.setattr(Path, "rename", lose)
    if finished:
        assert _files(ensure_extracted(tmp_path)) == ["cat/0.png", "dog/0.png"]
    else:
        with pytest.raises(DagnamError, match="cannot rename"):
            ensure_extracted(tmp_path)
    assert not list(tmp_path.glob("_extracting-*"))


def test_an_extraction_another_process_finished_meanwhile_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_classes(tmp_path)
    copy = shutil.copyfileobj

    def after_the_other_one(source: IO[bytes], target: IO[bytes]) -> None:
        monkeypatch.setattr(shutil, "copyfileobj", copy)
        # One that does not take the lock, such as on a filesystem shared between hosts.
        theirs = tmp_path / "_extracted"
        theirs.mkdir()
        (theirs / "theirs.png").touch()
        (theirs / ".dagnam-complete").touch()
        copy(source, target)

    monkeypatch.setattr(shutil, "copyfileobj", after_the_other_one)
    assert "theirs.png" in _files(ensure_extracted(tmp_path))


def test_a_folder_another_process_finishes_before_it_is_moved_aside_is_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_classes(tmp_path)
    destination = tmp_path / "_extracted"
    (destination / "cat").mkdir(parents=True)
    rename = Path.rename

    def finished_meanwhile(source: Path, target: Path) -> Path:
        if source == destination:
            (source / "theirs.png").touch()
            (source / ".dagnam-complete").touch()
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", finished_meanwhile)
    assert "theirs.png" in _files(ensure_extracted(tmp_path))
    assert not list(tmp_path.glob("_stale-*"))


def test_the_extraction_folder_is_never_deleted_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_classes(tmp_path)
    (tmp_path / "_extracted" / "cat").mkdir(parents=True)
    (tmp_path / "_extracted" / "cat" / "0.png").write_bytes(b"x")
    spy = MagicMock(side_effect=shutil.rmtree)
    monkeypatch.setattr(shutil, "rmtree", spy)
    assert _files(ensure_extracted(tmp_path)) == ["cat/0.png", "dog/0.png"]
    assert tmp_path / "_extracted" not in [Path(call.args[0]) for call in spy.call_args_list]


# ---------------------------------------------------------------- archive safety


def test_validate_archive_size_too_many_members() -> None:
    with pytest.raises(ValueError, match="too many"):
        _validate_archive_size(
            (1 for _ in range(_MAX_ARCHIVE_MEMBERS + 1)), _MAX_ARCHIVE_MEMBERS + 1
        )


def test_validate_archive_size_too_large() -> None:
    big = 10 * 1024 * 1024 * 1024  # 10 GB single member
    with pytest.raises(ValueError, match="too large"):
        _validate_archive_size((big,), 1)


def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("../escape.txt", "evil")
    with zipfile.ZipFile(archive_path, "r") as zf:
        with pytest.raises(ValueError, match="Unsafe archive member path"):
            safe_extract_zip(zf, tmp_path / "out")


def test_safe_extract_tar_rejects_symlink_member(tmp_path: Path) -> None:
    archive_path = tmp_path / "evil.tar"
    with tarfile.open(archive_path, "w") as tf:
        info = tarfile.TarInfo(name="link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with tarfile.open(archive_path, "r") as tf:
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(ValueError, match="Unsafe archive member link"):
            _safe_extract_tar(tf, out)


def test_safe_extract_tar_rejects_special_member(tmp_path: Path) -> None:
    archive_path = tmp_path / "weird.tar"
    with tarfile.open(archive_path, "w") as tf:
        info = tarfile.TarInfo(name="fifo")
        info.type = tarfile.FIFOTYPE
        tf.addfile(info)
    with tarfile.open(archive_path, "r") as tf:
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(ValueError, match="Unsafe archive member type"):
            _safe_extract_tar(tf, out)


# ---------------------------------------------------------------- safe extract directory members


def test_safe_extract_zip_creates_directory_members(tmp_path: Path) -> None:
    """Explicit directory entries are created and skipped (no file copy)."""
    archive_path = tmp_path / "dirs.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("sub/", "")  # explicit directory entry
        zf.writestr("sub/file.txt", "hi")
    out = tmp_path / "out"
    with zipfile.ZipFile(archive_path, "r") as zf:
        safe_extract_zip(zf, out)
    assert (out / "sub").is_dir()
    assert (out / "sub" / "file.txt").read_text() == "hi"


def test_safe_extract_tar_creates_directory_members(tmp_path: Path) -> None:
    """Tar directory members are created and skipped before file members."""
    archive_path = tmp_path / "dirs.tar"
    with tarfile.open(archive_path, "w") as tf:
        dir_info = tarfile.TarInfo(name="sub")
        dir_info.type = tarfile.DIRTYPE
        tf.addfile(dir_info)
        data = b"hello"
        file_info = tarfile.TarInfo(name="sub/file.txt")
        file_info.size = len(data)
        tf.addfile(file_info, io.BytesIO(data))
    out = tmp_path / "out"
    out.mkdir()
    with tarfile.open(archive_path, "r") as tf:
        _safe_extract_tar(tf, out)
    assert (out / "sub").is_dir()
    assert (out / "sub" / "file.txt").read_text() == "hello"


def test_safe_extract_tar_raises_when_extractfile_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A file member that yields no stream from extractfile is rejected."""
    archive_path = tmp_path / "data.tar"
    with tarfile.open(archive_path, "w") as tf:
        data = b"content"
        info = tarfile.TarInfo(name="file.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    out = tmp_path / "out"
    out.mkdir()
    with tarfile.open(archive_path, "r") as tf:
        monkeypatch.setattr(tf, "extractfile", lambda _member: None)
        with pytest.raises(ValueError, match="Unable to extract archive member"):
            _safe_extract_tar(tf, out)


def test_safe_extract_zip_rejects_symlink_member(tmp_path: Path) -> None:
    """A zip entry whose external_attr marks it a symlink is rejected."""
    import stat

    archive_path = tmp_path / "link.zip"
    info = zipfile.ZipInfo("link")
    # Encode the symlink file-type bits in the high 16 bits of external_attr.
    info.external_attr = stat.S_IFLNK << 16
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr(info, "/etc/passwd")
    out = tmp_path / "out"
    with zipfile.ZipFile(archive_path, "r") as zf:
        with pytest.raises(ValueError, match="Unsafe archive member link"):
            safe_extract_zip(zf, out)
