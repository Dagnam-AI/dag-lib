"""Archive extraction: checked, bounded, and either complete or not there at all."""

from __future__ import annotations

from collections.abc import Buffer, Callable, Generator, Iterable, Iterator
from contextlib import contextmanager, suppress
import errno
from functools import partial
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
import threading
import time
from typing import IO
from uuid import uuid4
import zipfile

import filelock

from dagnam._core.exceptions import DagnamError
from dagnam.data.loaders.media import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS

_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024
_MAX_ARCHIVE_MEMBERS = 200_000
# Written inside ``_extracted/`` once the whole archive is there.
_COMPLETE = ".dagnam-complete"
#: The table files a table-with-media archive may hold at its top level.
TABLE_SUFFIXES = (".csv", ".tsv", ".jsonl")
#: What the server says of the same archive; the words are the same on purpose.
TABLE_NOT_FOUND = (
    "The archive needs exactly one table file (.csv, .tsv or .jsonl), at its top level or in the "
    "one folder that holds everything."
)
# Held by whoever is extracting beside it; the system frees it when a process dies.
_LOCK = ".dagnam-extract.lock"
# The folders ``extract_once`` makes for itself, and no others.
_LEFTOVER = re.compile(r"_(extracting|stale)-[0-9a-f]{32}")
# Younger leftovers stay: the lock may not reach whoever is filling them.
_LEFTOVER_MIN_AGE = 3600.0
# How long a wait for another extraction goes without saying what it waits on.
_QUIET_WAIT = 5.0
# One turn at a time in this process, whatever the file lock is worth here.
_THREAD_LOCKS: dict[Path, threading.Lock] = {}
_LOG = logging.getLogger(__name__)


def extract_once(destination: Path, extract: Callable[[Path], None]) -> None:
    """Fill ``destination`` with everything ``extract`` writes, unless that is already done.

    ``extract`` writes into a new folder beside ``destination``, which is marked
    complete and renamed into place: a failed or killed run never leaves a part
    there. A folder without the mark (a part, or one from an earlier release) is
    replaced; a marked one is never deleted, so processes extracting at once all
    read a whole folder. Where a lock file works, one process at a time extracts
    beside ``destination`` and a later one removes what a killed one left.
    Nothing here relies on the lock to keep a part from being published.
    ``destination``'s parent must exist.

    Raises:
        DagnamError: the folder being filled was removed, or could not be moved into place.
    """
    parent = destination.parent
    complete = destination / _COMPLETE
    if complete.exists():
        _sweep(parent)
        return
    with _extraction_lock(parent, wait=True) as locked:
        if locked:
            _remove_leftovers(parent)
        if complete.exists():  # done while we waited
            return
        staging = destination.with_name(f"_extracting-{uuid4().hex}")
        staging.mkdir()
        # A folder that was removed, and then made again by a writer, does not have this.
        proof = staging / f".{staging.name}"
        try:
            proof.touch()
            try:
                extract(staging)
            except OSError:
                if proof.exists():
                    raise
            try:
                proof.unlink()
                (staging / _COMPLETE).touch()
            except FileNotFoundError as exc:
                if not complete.exists():
                    raise DagnamError(
                        f"The folder {staging} was removed while files were being extracted "
                        "into it, probably by another run. Try again."
                    ) from exc
            else:
                _publish(staging, destination)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


@contextmanager
def _extraction_lock(parent: Path, *, wait: bool) -> Generator[bool]:
    """Take the turn to extract in ``parent``, and yield whether its lock file is held.

    Without the file (no ``flock`` on this filesystem, or another user's file) the
    turn covers this process only. With ``wait=False`` a busy turn is not waited for.
    """
    path = parent / _LOCK
    mutex = _THREAD_LOCKS.setdefault(parent.resolve(), threading.Lock())
    if not mutex.acquire(blocking=False):
        if not wait:
            yield False
            return
        _wait_saying(lambda seconds: mutex.acquire(timeout=seconds), path)
    try:
        # No soft lock: one left by a killed run on another host would block for ever.
        lock = filelock.FileLock(str(path), mode=0o666, fallback_to_soft=False)
        held = False
        try:
            if wait:
                _wait_saying(partial(_try_lock, lock), path)
                held = True
            else:
                held = _try_lock(lock, 0)
        except OSError as exc:
            _LOG.debug("Extracting without the lock file %s: %s", path, exc)
        try:
            yield held
        finally:
            if held:
                lock.release()
    finally:
        mutex.release()


def _try_lock(lock: filelock.BaseFileLock, seconds: float) -> bool:
    try:
        lock.acquire(timeout=seconds)
    except filelock.Timeout:
        return False
    return True


def _wait_saying(attempt: Callable[[float], bool], path: Path) -> None:
    """Wait for as long as it takes, saying what for if that is more than a moment."""
    if not attempt(_QUIET_WAIT):
        _LOG.warning("Waiting for another extraction to finish (lock file %s)", path)
        attempt(-1)


def _leftovers(parent: Path) -> Iterator[Path]:
    return (path for path in parent.glob("_*") if _LEFTOVER.fullmatch(path.name))


def _remove_leftovers(parent: Path) -> None:
    """Remove what killed runs left in ``parent``. Only call while holding its lock file."""
    cutoff = time.time() - _LEFTOVER_MIN_AGE
    for path in list(_leftovers(parent)):
        with suppress(OSError):  # gone already, or not ours to move
            if path.is_symlink() or path.lstat().st_mtime > cutoff:
                continue
            doomed = parent / f"_stale-{uuid4().hex}"
            path.rename(doomed)  # first, so that an owner after all can no longer publish it
            shutil.rmtree(doomed, ignore_errors=True)


def _sweep(parent: Path) -> None:
    """Remove leftovers, unless someone is extracting now or there is no lock to be had."""
    if any(_leftovers(parent)):
        with _extraction_lock(parent, wait=False) as locked:
            if locked:
                _remove_leftovers(parent)


def _rename(source: Path, destination: Path) -> None:
    """Rename, giving whatever holds a file in the folder open (on Windows) a moment."""
    for pause in (0.1, 0.5, 1.0):
        try:
            source.rename(destination)
            return
        except PermissionError:
            time.sleep(pause)
    source.rename(destination)


def _publish(staging: Path, destination: Path) -> None:
    """Rename ``staging`` to ``destination``, unless a marked folder is already there.

    Nothing is deleted in place: an unmarked folder is first moved aside, and put
    back if another process finished it in between.

    Raises:
        DagnamError: other processes kept getting in the way.
    """
    complete = destination / _COMPLETE
    for _ in range(3):
        if complete.exists():
            return
        try:
            _rename(staging, destination)  # replaces nothing but an empty folder
            return
        except OSError:
            if complete.exists():
                return
        stale = destination.with_name(f"_stale-{uuid4().hex}")
        try:
            destination.rename(stale)
        except OSError:  # gone already, or in use: look again
            continue
        if (stale / _COMPLETE).exists():
            try:
                stale.rename(destination)
            except OSError:  # taken again: look again
                continue
            return
        shutil.rmtree(stale, ignore_errors=True)
    try:
        _rename(staging, destination)
    except OSError as exc:
        if not complete.exists():
            raise DagnamError(
                f"Could not move the extracted files to {destination}: {exc}. "
                "Check that no other program is using that folder, then try again."
            ) from exc


def ensure_extracted(data_dir: Path) -> Path:
    """Extract an archive in data_dir if one exists and return the extraction root.

    Supports .zip, .tar.gz, .tar.bz2, and .tar archives. Extracts into
    a ``_extracted/`` subdirectory to avoid polluting the cache folder.

    Without an archive, returns data_dir itself. The root is the same on the
    first call and on every later one.
    """
    extracted_dir = data_dir / "_extracted"
    _sweep(data_dir)
    if (extracted_dir / _COMPLETE).exists():
        return _extraction_root(extracted_dir)

    # Look for archive files
    archives = sorted(data_dir.glob("*.zip")) + sorted(data_dir.glob("*.tar*"))
    if not archives:
        # Nothing to extract again from, so what is there is used.
        found = extracted_dir.exists() and any(extracted_dir.iterdir())
        return _extraction_root(extracted_dir) if found else data_dir

    archive_path = archives[0]
    if zipfile.is_zipfile(archive_path):
        extract_once(extracted_dir, partial(_extract_zip_file, archive_path))
    elif tarfile.is_tarfile(archive_path):
        extract_once(extracted_dir, partial(_extract_tar_file, archive_path))
    else:
        # Not a recognized archive — just use data_dir
        return data_dir

    return _extraction_root(extracted_dir)


def root_table(data_dir: Path) -> Path | None:
    """The one table file at the top level of the ZIP in ``data_dir``, extracted once.

    ``None`` when ``data_dir`` holds no ZIP. The top level is the archive's own, or
    the one folder that holds every file when there is one (hidden files and
    folders and ``__MACOSX`` do not count): the server's rule. ``ensure_extracted`` steps into
    a lone folder even when files lie beside it, so its answer is not used here.
    The table's rows name pictures by their path from the returned file's ``parent``.

    Raises:
        FileNotFoundError: the top level holds no table file (``.csv``, ``.tsv``
            or ``.jsonl``, not hidden), or more than one.
    """
    if not any(data_dir.glob("*.zip")):
        return None
    ensure_extracted(data_dir)
    top = data_dir / "_extracted"
    if not top.is_dir():
        raise FileNotFoundError(TABLE_NOT_FOUND)
    files = [
        parts
        for parts in (path.relative_to(top).parts for path in top.rglob("*") if path.is_file())
        if parts[0] != "__MACOSX" and not any(part.startswith(".") for part in parts)
    ]
    if len({parts[0] for parts in files}) == 1 and len(files[0]) > 1:
        # One folder holds everything: what compressing a folder makes.
        top = top / files[0][0]
    tables = [
        path
        for path in top.iterdir()
        if path.is_file()
        # Extraction writes no links: a table that is one was put there by something else.
        and not path.is_symlink()
        and not path.name.startswith(".")
        # As the server: such a name is a path from a tool that separates folders that way.
        and "\\" not in path.name
        and path.suffix.lower() in TABLE_SUFFIXES
    ]
    if len(tables) != 1:
        raise FileNotFoundError(TABLE_NOT_FOUND)
    return tables[0]


def _left_out(name: str) -> bool:
    """A hidden file or folder, or what macOS adds at the top: the platform counts none of them."""
    parts = [part for part in name.split("/") if part not in ("", ".", "..")]
    return parts[:1] == ["__MACOSX"] or any(part.startswith(".") for part in parts)


def _extract_zip_file(path: Path, destination: Path) -> None:
    with zipfile.ZipFile(path, "r") as archive:
        members = _checked_zip_members(archive, destination)
        _write_zip(archive, [m for m in members if not _left_out(m.filename)], destination)


def _extract_tar_file(path: Path, destination: Path) -> None:
    with tarfile.open(path, "r:*") as archive:
        _safe_extract_tar(archive, destination)


def _extraction_root(extracted_dir: Path) -> Path:
    """Step into a single top-level wrapper folder.

    A lone folder holding only images or audio is a class, not a wrapper. Hidden names and
    ``__MACOSX``, which an extraction by an earlier release left there, do not count.
    """
    top_level = [
        d
        for d in extracted_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX"
    ]
    if len(top_level) != 1:
        return extracted_dir
    media = IMAGE_EXTENSIONS | AUDIO_EXTENSIONS
    wraps = any(
        p.is_dir() or p.suffix.lower() not in media
        for p in top_level[0].iterdir()
        if not p.name.startswith(".")
    )
    return top_level[0] if wraps else extracted_dir


def _is_within_directory(base: Path, target: Path) -> bool:
    """Return True when target resolves inside base on Python 3.9+."""
    base_resolved = base.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(base_resolved)
        return True
    except ValueError:
        return False


def _validate_archive_target(destination: Path, member_name: str) -> None:
    target = destination / member_name
    if Path(member_name).is_absolute() or not _is_within_directory(destination, target):
        raise ValueError(f"Unsafe archive member path: {member_name}")


class _CountedWriter:
    """Write an archive's members, refusing the first byte over the limit."""

    def __init__(self) -> None:
        self.written = 0

    def copy(self, source: IO[bytes], target: Path) -> None:
        with open(target, "wb") as out:
            self._out = out
            shutil.copyfileobj(source, self)

    def write(self, data: Buffer) -> int:
        self.written += memoryview(data).nbytes
        _validate_archive_total(self.written)
        return self._out.write(data)


def safe_extract_zip(archive: zipfile.ZipFile, destination: Path) -> None:
    """Add the archive's files to ``destination``; a refused archive changes nothing there."""
    members = _checked_zip_members(archive, destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dagnam-unzip-", dir=destination) as temporary:
        staging = Path(temporary)
        # Again from where the files are written first: ``..`` leads elsewhere from there.
        for member in members:
            _validate_archive_target(staging, member.filename)
        _write_zip(archive, members, staging)
        _move_into(staging, destination)


def _checked_zip_members(archive: zipfile.ZipFile, destination: Path) -> list[zipfile.ZipInfo]:
    members = archive.infolist()
    _validate_archive_size((member.file_size for member in members), len(members))
    for member in members:
        # A name not flagged UTF-8 (macOS "Compress") is UTF-8 where it decodes as that, else
        # cp437: the platform's rule. ``orig_filename``, checked against the member's header, stays.
        if not member.flag_bits & 0x800:
            with suppress(UnicodeError):
                member.filename = member.filename.encode("cp437").decode("utf-8")
        _validate_archive_target(destination, member.filename)
        if _zip_member_is_symlink(member):
            raise ValueError(f"Unsafe archive member link: {member.filename}")
    return members


def _write_zip(archive: zipfile.ZipFile, members: list[zipfile.ZipInfo], root: Path) -> None:
    writer = _CountedWriter()
    for member in members:
        target = root / member.filename
        if member.is_dir():
            _make_folders(root, target)
            continue
        _make_folders(root, target.parent)
        with archive.open(member, "r") as src:
            writer.copy(src, target)


def _make_folders(root: Path, folder: Path) -> None:
    """Make ``folder`` below ``root``, but never ``root``: a folder taken away stays away."""
    for part in folder.relative_to(root).parts:
        root = root / part
        root.mkdir(exist_ok=True)


def _move_into(staging: Path, destination: Path) -> None:
    """Move everything under ``staging`` to the same place under ``destination``."""
    for source in sorted(staging.rglob("*")):  # a folder sorts before what is in it
        target = destination / source.relative_to(staging)
        if source.is_dir():
            target.mkdir(exist_ok=True)
            continue
        if not (target.exists() or target.is_symlink()):
            try:
                os.replace(source, target)
                continue
            except OSError as exc:
                if exc.errno != errno.EXDEV:  # a mount point on the way: copy across it
                    raise
        # An existing file is written into, so it keeps its mode, links and permissions.
        shutil.copyfile(source, target)
        source.unlink()


def _safe_extract_tar(archive: tarfile.TarFile, destination: Path) -> None:
    members: list[tarfile.TarInfo] = []
    declared = 0
    # One header at a time, so that a limit stops the reading too.
    for member in archive:
        members.append(member)
        declared += max(0, member.size)
        _validate_archive_count(len(members))
        _validate_archive_total(declared)
        _validate_archive_target(destination, member.name)
        if member.issym() or member.islnk():
            raise ValueError(f"Unsafe archive member link: {member.name}")
        if not (member.isdir() or member.isfile()):
            raise ValueError(f"Unsafe archive member type: {member.name}")

    writer = _CountedWriter()
    for member in members:
        if _left_out(member.name):
            continue
        target = destination / member.name
        if member.isdir():
            _make_folders(destination, target)
            continue
        src = archive.extractfile(member)
        if src is None:
            raise ValueError(f"Unable to extract archive member: {member.name}")
        _make_folders(destination, target.parent)
        with src:
            writer.copy(src, target)


def _zip_member_is_symlink(member: zipfile.ZipInfo) -> bool:
    file_type = (member.external_attr >> 16) & 0o170000
    return file_type == stat.S_IFLNK


def _validate_archive_size(member_sizes: Iterable[int], member_count: int) -> None:
    _validate_archive_count(member_count)
    total_size = 0
    for size in member_sizes:
        total_size += max(0, int(size or 0))
        _validate_archive_total(total_size)


def _validate_archive_count(member_count: int) -> None:
    if member_count > _MAX_ARCHIVE_MEMBERS:
        raise ValueError(f"Archive has too many members: {member_count}")


def _validate_archive_total(total_size: int) -> None:
    if total_size > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        raise ValueError(
            "Archive is too large after decompression "
            f"({total_size} bytes > {_MAX_ARCHIVE_UNCOMPRESSED_BYTES} bytes)"
        )
