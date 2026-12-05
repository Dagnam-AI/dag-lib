"""``archive`` under pressure: races, killed runs, and sizes that are not as declared."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import struct
import tarfile
import threading
from typing import IO
import zipfile

import filelock
import pytest

from dagnam._core.exceptions import DagnamError
from dagnam.data.loaders import archive as archive_module
from dagnam.data.loaders.archive import ensure_extracted, extract_once, safe_extract_zip
from dagnam.data.loaders.system.decoders import _helpers
from dagnam.data.loaders.system.decoders._helpers import safe_extract_tar
from dagnam.data.loaders.system.decoders.base import DecodeError


def _two_classes(data_dir: Path) -> None:
    with zipfile.ZipFile(data_dir / "data.zip", "w") as zf:
        zf.writestr("cat/0.png", "x")
        zf.writestr("dog/0.png", "x")


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.png"))


# ---------------------------------------------------------------- publish races


@pytest.mark.parametrize("republished", [True, False])
def test_putting_a_finished_folder_back_can_lose_to_yet_another_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, republished: bool
) -> None:
    """The put-back rename fails: no bare OSError, and a finished folder is still used."""
    _two_classes(tmp_path)
    destination = tmp_path / "_extracted"
    (destination / "cat").mkdir(parents=True)
    rename = Path.rename

    def contested(source: Path, target: Path) -> Path:
        if source == destination:
            (source / ".dagnam-complete").touch()
        if source.name.startswith("_stale-"):
            if republished:
                shutil.copytree(source, target)
            raise OSError("busy")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", contested)
    ensure_extracted(tmp_path)
    assert (destination / ".dagnam-complete").exists()


def test_losing_every_publish_race_is_a_dagnam_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_classes(tmp_path)
    destination = tmp_path / "_extracted"
    rename = Path.rename

    def others_keep_leaving_parts(source: Path, target: Path) -> Path:
        if target == destination:
            (destination / "part").mkdir(parents=True)
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", others_keep_leaving_parts)
    with pytest.raises(DagnamError, match="Could not move the extracted files"):
        ensure_extracted(tmp_path)
    assert not list(tmp_path.glob("_extracting-*"))


def test_a_last_publish_beaten_by_a_finished_folder_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_classes(tmp_path)
    destination = tmp_path / "_extracted"
    rename = Path.rename
    attempts: list[Path] = []

    def finished_on_the_last_try(source: Path, target: Path) -> Path:
        if target == destination:
            attempts.append(source)
            (destination / "part").mkdir(parents=True, exist_ok=True)
            if len(attempts) == 4:
                (destination / ".dagnam-complete").touch()
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", finished_on_the_last_try)
    ensure_extracted(tmp_path)
    assert len(attempts) == 4


def test_archives_are_taken_in_name_order_whatever_the_filesystem_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("a", "b"):
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as zf:
            zf.writestr(f"{name}.txt", "x")
    glob = Path.glob

    def backwards(folder: Path, pattern: str) -> list[Path]:
        return sorted(glob(folder, pattern), reverse=True)

    monkeypatch.setattr(Path, "glob", backwards)
    assert (ensure_extracted(tmp_path) / "a.txt").exists()


# ---------------------------------------------------------------- leftovers of killed runs


def _die_mid_extraction(data_dir: str) -> None:
    """Run in a child process: extract, and be killed after the first member."""
    copy = shutil.copyfileobj

    def die(source: IO[bytes], target: IO[bytes]) -> None:
        copy(source, target)
        os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))

    shutil.copyfileobj = die
    ensure_extracted(Path(data_dir))


def _kill_an_extraction(data_dir: Path) -> None:
    child = multiprocessing.get_context("spawn").Process(
        target=_die_mid_extraction, args=(str(data_dir),)
    )
    child.start()
    child.join(120)
    assert child.exitcode == -getattr(signal, "SIGKILL", signal.SIGTERM)
    assert list(data_dir.glob("_extracting-*"))


def test_the_next_run_removes_what_a_killed_run_left(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    _kill_an_extraction(tmp_path)
    (tmp_path / f"_stale-{'0' * 32}" / "cat").mkdir(parents=True)  # killed before its removal
    assert _files(ensure_extracted(tmp_path)) == ["cat/0.png", "dog/0.png"]
    assert _names(tmp_path) == [".dagnam-extract.lock", "_extracted", "data.zip"]


def test_leftovers_are_removed_when_the_extraction_is_already_there(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    ensure_extracted(tmp_path)
    leftover = tmp_path / f"_extracting-{'a' * 32}"
    leftover.mkdir()
    ensure_extracted(tmp_path)
    assert not leftover.exists()
    leftover.mkdir()
    extract_once(tmp_path / "_extracted", lambda _: pytest.fail("already extracted"))
    assert not leftover.exists()


def test_a_live_extractions_folder_is_left_alone(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    ensure_extracted(tmp_path)
    theirs = tmp_path / f"_extracting-{'b' * 32}"
    theirs.mkdir()
    # Another process holds the lock for as long as it extracts.
    with filelock.FileLock(str(tmp_path / ".dagnam-extract.lock")):
        ensure_extracted(tmp_path)
        assert theirs.exists()


def test_only_the_extraction_folders_own_leftovers_are_removed(tmp_path: Path) -> None:
    data_dir, outside = tmp_path / "data", tmp_path / "outside"
    data_dir.mkdir()
    outside.mkdir()
    (outside / "keep").touch()
    (data_dir / "_extracting-my-notes").mkdir()  # not a name this module makes
    link = data_dir / f"_stale-{'c' * 32}"
    link.symlink_to(outside, target_is_directory=True)
    _two_classes(data_dir)
    ensure_extracted(data_dir)
    assert (outside / "keep").exists()
    assert (data_dir / "_extracting-my-notes").exists()
    assert link.is_symlink()


def test_two_threads_extracting_one_archive_extract_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_classes(tmp_path)
    copy = shutil.copyfileobj
    copied: list[int] = []
    inside, go = threading.Event(), threading.Event()

    def slow(source: IO[bytes], target: IO[bytes]) -> None:
        copied.append(1)
        inside.set()
        assert go.wait(30)
        copy(source, target)

    monkeypatch.setattr(shutil, "copyfileobj", slow)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(ensure_extracted, tmp_path)
        assert inside.wait(30)
        second = pool.submit(ensure_extracted, tmp_path)
        go.set()
        assert first.result(30) == second.result(30)
    assert len(copied) == 2  # the two members, once each


# ---------------------------------------------------------------- sizes that are not as declared


def _understate(archive: Path, declared: int) -> None:
    """Rewrite the uncompressed size in both headers of a one-member zip."""
    raw = bytearray(archive.read_bytes())
    struct.pack_into("<I", raw, raw.index(b"PK\x03\x04") + 22, declared)
    struct.pack_into("<I", raw, raw.index(b"PK\x01\x02") + 24, declared)
    archive.write_bytes(raw)


def _lying_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.bin", b"x" * 100_000)
    _understate(path, 10)


def test_a_lying_zip_header_is_refused_and_leaves_no_extraction(tmp_path: Path) -> None:
    _lying_zip(tmp_path / "data.zip")
    with pytest.raises(zipfile.BadZipFile):
        ensure_extracted(tmp_path)
    assert _names(tmp_path) == [".dagnam-extract.lock", "data.zip"]


def test_a_refused_zip_leaves_the_callers_folder_as_it_was(tmp_path: Path) -> None:
    _lying_zip(tmp_path / "bad.zip")
    out = tmp_path / "out"
    out.mkdir()
    (out / "big.bin").write_text("mine")
    with zipfile.ZipFile(tmp_path / "bad.zip") as zf, pytest.raises(zipfile.BadZipFile):
        safe_extract_zip(zf, out)
    assert _names(out) == ["big.bin"]
    assert (out / "big.bin").read_text() == "mine"


def test_safe_extract_zip_adds_to_a_folder_that_has_files(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as zf:
        zf.writestr(".env.example", "new")
        zf.writestr("sub/file.txt", "new")
    out = tmp_path / "out"
    (out / "sub").mkdir(parents=True)
    (out / "sub" / "mine.txt").write_text("mine")
    (out / "sub" / "file.txt").write_text("old")
    with zipfile.ZipFile(tmp_path / "a.zip") as zf:
        safe_extract_zip(zf, out)
    assert _names(out) == [".env.example", "sub"]
    assert (out / "sub" / "file.txt").read_text() == "new"
    assert (out / "sub" / "mine.txt").read_text() == "mine"


class _SaysSmall:
    """A reader that declares one byte per member and then gives eight."""

    def infolist(self) -> list[zipfile.ZipInfo]:
        members = [zipfile.ZipInfo("a.bin"), zipfile.ZipInfo("b.bin")]
        for member in members:
            member.file_size = 1
        return members

    def open(self, _member: zipfile.ZipInfo, _mode: str) -> io.BytesIO:
        return io.BytesIO(b"x" * 8)


def test_zip_limit_counts_the_bytes_written_over_all_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archive_module, "_MAX_ARCHIVE_UNCOMPRESSED_BYTES", 12)
    with pytest.raises(ValueError, match="too large"):
        safe_extract_zip(_SaysSmall(), tmp_path)  # type: ignore[arg-type]
    assert not list(tmp_path.iterdir())


def test_tar_limit_counts_the_bytes_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with tarfile.open(tmp_path / "data.tar", "w") as tf:
        info = tarfile.TarInfo("a.bin")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    monkeypatch.setattr(archive_module, "_MAX_ARCHIVE_UNCOMPRESSED_BYTES", 4)
    monkeypatch.setattr(tarfile.TarFile, "extractfile", lambda *_: io.BytesIO(b"x" * 8))
    with pytest.raises(ValueError, match="too large"):
        ensure_extracted(tmp_path)
    assert _names(tmp_path) == [".dagnam-extract.lock", "data.tar"]


def test_tar_member_limit_stops_the_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with tarfile.open(tmp_path / "data.tar", "w") as tf:
        for i in range(50):
            tf.addfile(tarfile.TarInfo(f"{i}.txt"))
    read: list[tarfile.TarInfo] = []
    following = tarfile.TarFile.next

    def counting(self: tarfile.TarFile) -> tarfile.TarInfo | None:
        member = following(self)
        if member is not None:
            read.append(member)
        return member

    monkeypatch.setattr(archive_module, "_MAX_ARCHIVE_MEMBERS", 3)
    monkeypatch.setattr(tarfile.TarFile, "next", counting)
    with pytest.raises(ValueError, match="too many members"):
        ensure_extracted(tmp_path)
    assert len(read) < 10


def test_safe_extract_tar_counts_a_link_copied_for_want_of_link_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hard link declares no bytes, yet is written as a copy where links cannot be made."""
    tarball = tmp_path / "links.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        info = tarfile.TarInfo("a.bin")
        info.size = 8
        archive.addfile(info, io.BytesIO(b"x" * 8))
        for i in range(3):
            link = tarfile.TarInfo(f"copy{i}.bin")
            link.type = tarfile.LNKTYPE
            link.linkname = "a.bin"
            archive.addfile(link)

    def no_links(*_: object) -> None:
        raise NotImplementedError("no hard links here")

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(_helpers, "_MAX_TAR_UNCOMPRESSED_BYTES", 20)
    with pytest.raises(DecodeError, match="uncompressed size exceeds"):
        safe_extract_tar(tarball, tmp_path / "out")
    assert sum(p.stat().st_size for p in (tmp_path / "out").iterdir()) <= 20


def test_a_name_that_is_inside_only_from_the_destination_writes_nothing_outside(
    tmp_path: Path,
) -> None:
    """Files are written one folder deeper first, where the same ``..`` leads elsewhere."""
    out = tmp_path / "a" / "out"
    out.mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / "evil.zip", "w") as zf:
        zf.writestr("../../a/out/file.txt", "x")
    with zipfile.ZipFile(tmp_path / "evil.zip") as zf:
        with pytest.raises(ValueError, match="Unsafe archive member path"):
            safe_extract_zip(zf, out)
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["a", "evil.zip", "out"]
