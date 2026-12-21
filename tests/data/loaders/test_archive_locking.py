"""``archive`` and its lock: when it excludes nothing, cannot be had, or is waited for."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
import errno
import io
import os
from pathlib import Path
import shutil
import tarfile
import threading
from typing import IO
from unittest.mock import MagicMock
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

# ---------------------------------------------------------------- a lock that excludes nothing


class _NoLock:
    """A lock everybody gets, as ``flock`` can be where a network filesystem imitates it."""

    def __init__(self, lock_file: str, **_: object) -> None:
        self.lock_file = lock_file

    def acquire(self, **_: object) -> AbstractContextManager[None]:
        return nullcontext()

    def release(self) -> None:
        pass

    def __enter__(self) -> None:
        pass

    def __exit__(self, *_: object) -> None:
        pass


_CLASS_FILES = [f"{name}/{i}.png" for name in ("cat", "dog") for i in range(20)]


def _many_files(data_dir: Path, kind: str) -> None:
    if kind == "zip":
        with zipfile.ZipFile(data_dir / "data.zip", "w") as zf:
            for name in _CLASS_FILES:
                zf.writestr(name, "x")
        return
    with tarfile.open(data_dir / "data.tar", "w") as tf:
        for name in _CLASS_FILES:
            info = tarfile.TarInfo(name)
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_no_part_is_published_even_when_the_lock_excludes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The second extractor takes the first's folder for a leftover while it is being filled."""
    _many_files(tmp_path, kind)
    monkeypatch.setattr(filelock, "FileLock", _NoLock)
    # Every caller gets a mutex of its own too, as two processes would.
    mutexes = MagicMock()
    mutexes.setdefault.side_effect = lambda *_: threading.Lock()
    monkeypatch.setattr(archive_module, "_THREAD_LOCKS", mutexes)
    monkeypatch.setattr(archive_module, "_LEFTOVER_MIN_AGE", -60)
    copy = shutil.copyfileobj
    copied: dict[int, int] = {}
    pauses = {
        0: (10, threading.Event(), threading.Event()),
        1: (1, threading.Event(), threading.Event()),
    }

    def paused(source: IO[bytes], target: IO[bytes]) -> None:
        me = threading.get_ident()
        copied[me] = copied.get(me, 0) + 1
        at, inside, go = pauses[list(copied).index(me)]
        if copied[me] == at:
            inside.set()
            assert go.wait(30)
        copy(source, target)

    monkeypatch.setattr(shutil, "copyfileobj", paused)
    destination = tmp_path / "_extracted"
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(ensure_extracted, tmp_path)
        assert pauses[0][1].wait(30)
        second = pool.submit(ensure_extracted, tmp_path)
        assert pauses[1][1].wait(30)
        pauses[0][2].set()
        error = first.exception(30)
        published_by_first = (destination / ".dagnam-complete").exists()
        pauses[1][2].set()
        assert second.result(30) == destination
    assert _files(destination) == sorted(_CLASS_FILES)
    assert not published_by_first
    assert isinstance(error, DagnamError)


def _lose_the_folder(staging: Path) -> None:
    """What a mistaken cleanup does, followed by a writer that makes the folder anew."""
    shutil.rmtree(staging)
    (staging / "part").mkdir(parents=True)


def test_an_extraction_whose_folder_was_taken_is_not_published(tmp_path: Path) -> None:
    destination = tmp_path / "_extracted"
    with pytest.raises(DagnamError, match="removed while"):
        extract_once(destination, _lose_the_folder)
    assert _names(tmp_path) == [".dagnam-extract.lock"]


def test_losing_the_folder_is_no_error_when_someone_else_finished(tmp_path: Path) -> None:
    destination = tmp_path / "_extracted"

    def lose_to_another(staging: Path) -> None:
        _lose_the_folder(staging)
        destination.mkdir()
        (destination / ".dagnam-complete").touch()

    extract_once(destination, lose_to_another)
    assert _names(destination) == [".dagnam-complete"]


def test_a_taken_folder_is_not_made_again_by_the_zip_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _many_files(tmp_path, "zip")
    copy = shutil.copyfileobj

    def taken(source: IO[bytes], target: IO[bytes]) -> None:
        copy(source, target)
        for staging in tmp_path.glob("_extracting-*"):
            staging.rename(tmp_path / "taken")

    monkeypatch.setattr(shutil, "copyfileobj", taken)
    with pytest.raises(DagnamError, match="removed while"):
        ensure_extracted(tmp_path)
    assert not list(tmp_path.glob("_extract*"))


def test_a_leftover_is_moved_away_before_it_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So that its owner, if there is one after all, can no longer publish it."""
    leftover = tmp_path / f"_extracting-{'d' * 32}"
    (leftover / "cat").mkdir(parents=True)
    _age(leftover)
    spy = MagicMock(side_effect=shutil.rmtree)
    monkeypatch.setattr(shutil, "rmtree", spy)
    ensure_extracted(tmp_path)
    removed = [Path(call.args[0]) for call in spy.call_args_list]
    assert len(removed) == 1
    assert removed[0] != leftover
    assert not list(tmp_path.glob("_*"))


# ---------------------------------------------------------------- locks that cannot be had


def _extract_with_an_old_leftover(data_dir: Path) -> Path:
    """Extract in a thread that is given up on, and say what an old leftover became."""
    leftover = data_dir / f"_extracting-{'e' * 32}"
    leftover.mkdir()
    _age(leftover)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            ensure_extracted(data_dir)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(20)
    assert not thread.is_alive(), "waits for ever"
    assert not errors, errors
    assert _files(data_dir / "_extracted") == ["cat/0.png", "dog/0.png"]
    return leftover


@pytest.mark.skipif(os.name != "posix", reason="flock is the POSIX lock")
def test_without_flock_a_lock_file_left_by_another_host_blocks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def no_flock(_fd: int, _operation: int) -> None:
        calls.append(_fd)
        raise OSError(errno.ENOSYS, "no flock on this filesystem")

    # The system call itself, not a filelock internal: its module layout changes between releases.
    monkeypatch.setattr("fcntl.flock", no_flock)
    _two_classes(tmp_path)
    (tmp_path / ".dagnam-extract.lock").write_text("123\nanother-host\n")
    assert _extract_with_an_old_leftover(tmp_path).exists()  # nobody to say it is dead
    assert calls  # the missing system call was really reached


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_another_users_lock_file_does_not_stop_the_extraction(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    lock = tmp_path / ".dagnam-extract.lock"
    lock.touch()
    lock.chmod(0o444)  # as 0644 is to everyone but its owner
    assert _extract_with_an_old_leftover(tmp_path).exists()


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_the_lock_file_can_be_taken_by_every_user(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    old = os.umask(0o077)
    try:
        ensure_extracted(tmp_path)
    finally:
        os.umask(old)
    assert (tmp_path / ".dagnam-extract.lock").stat().st_mode & 0o777 == 0o666


@pytest.mark.parametrize("holder", ["another process", "another thread"])
def test_a_long_wait_says_once_what_it_waits_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: str
) -> None:
    _two_classes(tmp_path)
    said: list[str] = []
    told = threading.Event()

    def say(message: str, *args: object) -> None:
        said.append(message % args)
        told.set()

    monkeypatch.setattr(archive_module, "_QUIET_WAIT", 0.05)
    monkeypatch.setattr(archive_module._LOG, "warning", say)
    lock = tmp_path / ".dagnam-extract.lock"
    release = threading.Event()
    held = threading.Event()

    def hold_in_this_process() -> None:
        with archive_module._extraction_lock(tmp_path, wait=True):
            held.set()
            assert release.wait(30)

    with ThreadPoolExecutor(2) as pool:
        theirs = filelock.FileLock(str(lock))
        if holder == "another process":
            theirs.acquire()
        else:
            pool.submit(hold_in_this_process)
            assert held.wait(30)
        waiting = pool.submit(ensure_extracted, tmp_path)
        assert told.wait(30)
        theirs.release()
        release.set()
        waiting.result(30)
    assert len(said) == 1
    assert str(lock) in said[0]


def test_a_busy_process_is_not_swept_under(tmp_path: Path) -> None:
    _two_classes(tmp_path)
    ensure_extracted(tmp_path)
    leftover = tmp_path / f"_extracting-{'f' * 32}"
    leftover.mkdir()

    def meanwhile(_: Path) -> None:
        _age(leftover)
        ensure_extracted(tmp_path)  # same folder, already extracted: only sweeps
        assert leftover.exists()

    extract_once(tmp_path / "_other", meanwhile)


def test_what_was_finished_while_waiting_for_the_turn_is_not_extracted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "_extracted"

    def another_run_finished(_: Path) -> None:
        """Runs once the lock is ours, before the second look for the marker."""
        destination.mkdir()
        (destination / ".dagnam-complete").touch()

    monkeypatch.setattr(archive_module, "_remove_leftovers", another_run_finished)
    extract_once(destination, lambda _: pytest.fail("extracted again"))
    assert _names(tmp_path) == [".dagnam-extract.lock", "_extracted"]
