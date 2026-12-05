"""``archive`` after trouble: lost publish races, and what killed runs leave."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import threading
from typing import IO
import zipfile

import filelock
import pytest
from tests.data.loaders._archive_helpers import (
    age as _age,
    files as _files,
    names as _names,
    two_classes as _two_classes,
)

from dagnam._core.exceptions import DagnamError
from dagnam.data.loaders import archive as archive_module
from dagnam.data.loaders.archive import ensure_extracted, extract_once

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
    [left] = data_dir.glob("_extracting-*")
    _age(left)


def test_the_next_run_removes_what_a_killed_run_left(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    _kill_an_extraction(tmp_path)
    stale = tmp_path / f"_stale-{'0' * 32}"
    (stale / "cat").mkdir(parents=True)  # killed before its removal
    _age(stale)
    assert _files(ensure_extracted(tmp_path)) == ["cat/0.png", "dog/0.png"]
    assert _names(tmp_path) == [".dagnam-extract.lock", "_extracted", "data.zip"]


def test_leftovers_are_removed_when_the_extraction_is_already_there(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    ensure_extracted(tmp_path)
    leftover = tmp_path / f"_extracting-{'a' * 32}"
    leftover.mkdir()
    ensure_extracted(tmp_path)
    assert leftover.exists()  # too new: it may be someone's whom the lock does not reach
    _age(leftover)
    ensure_extracted(tmp_path)
    assert not leftover.exists()
    leftover.mkdir()
    _age(leftover)
    extract_once(tmp_path / "_extracted", lambda _: pytest.fail("already extracted"))
    assert not leftover.exists()


def test_a_live_extractions_folder_is_left_alone(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    ensure_extracted(tmp_path)
    theirs = tmp_path / f"_extracting-{'b' * 32}"
    theirs.mkdir()
    _age(theirs)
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
    _age(outside)
    _age(data_dir / "_extracting-my-notes")
    os.utime(link, (0, 0), follow_symlinks=False)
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


def test_an_extraction_finished_while_waiting_for_the_lock_is_used(tmp_path: Path) -> None:
    destination = tmp_path / "_extracted"
    held = filelock.FileLock(str(tmp_path / ".dagnam-extract.lock"))
    held.acquire()

    def finish_then_release() -> None:
        destination.mkdir()
        (destination / ".dagnam-complete").touch()
        held.release()

    timer = threading.Timer(0.2, finish_then_release)
    timer.start()
    try:
        extract_once(destination, lambda _: pytest.fail("already extracted"))
    finally:
        timer.join()
    assert (destination / ".dagnam-complete").exists()


# ---------------------------------------------------------------- a rename that is held up


@pytest.mark.parametrize("refusals", [2, 99])
def test_a_rename_something_holds_for_a_moment_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusals: int
) -> None:
    """Windows refuses to rename a folder while a scanner has a file in it open."""
    _two_classes(tmp_path)
    rename = Path.rename
    refused: list[Path] = []
    waits: list[float] = []

    def held(source: Path, target: Path) -> Path:
        if source.name.startswith("_extracting-") and len(refused) < refusals:
            refused.append(source)
            raise PermissionError(errno.EACCES, "in use")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", held)
    monkeypatch.setattr(archive_module.time, "sleep", waits.append)
    if refusals == 2:
        assert _files(ensure_extracted(tmp_path)) == ["cat/0.png", "dog/0.png"]
        assert len(waits) == 2
    else:
        with pytest.raises(DagnamError, match="Could not move"):
            ensure_extracted(tmp_path)
        assert sum(waits) < 10
