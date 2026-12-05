"""Archive extraction: checked, bounded, and either complete or not there at all."""

from __future__ import annotations

from collections.abc import Buffer, Callable, Iterable, Iterator
from contextlib import suppress
from functools import partial
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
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
# Held by whoever is extracting beside it; the system frees it when a process dies.
_LOCK = ".dagnam-extract.lock"
# The folders ``extract_once`` makes for itself, and no others.
_LEFTOVER = re.compile(r"_(extracting|stale)-[0-9a-f]{32}")


def extract_once(destination: Path, extract: Callable[[Path], None]) -> None:
    """Fill ``destination`` with everything ``extract`` writes, unless that is already done.

    ``extract`` writes into a new folder beside ``destination``, which is marked
    complete and renamed into place: a failed or killed run never leaves a part
    there. A folder without the mark (a part, or one from an earlier release) is
    replaced; a marked one is never deleted, so processes extracting at once all
    read a whole folder. One process at a time extracts beside ``destination``,
    so what a killed one left there is removed by the next. ``destination``'s
    parent must exist.
    """
    parent = destination.parent
    if (destination / _COMPLETE).exists():
        _sweep(parent)
        return
    with _extraction_lock(parent):
        _remove_leftovers(parent)
        if (destination / _COMPLETE).exists():  # done while we waited
            return
        staging = destination.with_name(f"_extracting-{uuid4().hex}")
        staging.mkdir()
        try:
            extract(staging)
            (staging / _COMPLETE).touch()
            _publish(staging, destination)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def _extraction_lock(parent: Path) -> filelock.BaseFileLock:
    return filelock.FileLock(str(parent / _LOCK))


def _leftovers(parent: Path) -> Iterator[Path]:
    return (path for path in parent.glob("_*") if _LEFTOVER.fullmatch(path.name))


def _remove_leftovers(parent: Path) -> None:
    """Remove what killed runs left in ``parent``. Only call while holding its lock."""
    for path in list(_leftovers(parent)):
        shutil.rmtree(path, ignore_errors=True)  # refuses a symlink, and follows none


def _sweep(parent: Path) -> None:
    """Remove leftovers, unless someone is extracting now or the folder cannot be written."""
    if not any(_leftovers(parent)):
        return
    # ``filelock.Timeout`` is an ``OSError`` too.
    with suppress(OSError), _extraction_lock(parent).acquire(blocking=False):
        _remove_leftovers(parent)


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
            staging.rename(destination)  # replaces nothing but an empty folder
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
        staging.rename(destination)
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


def _extract_zip_file(path: Path, destination: Path) -> None:
    with zipfile.ZipFile(path, "r") as archive:
        safe_extract_zip(archive, destination)


def _extract_tar_file(path: Path, destination: Path) -> None:
    with tarfile.open(path, "r:*") as archive:
        _safe_extract_tar(archive, destination)


def _extraction_root(extracted_dir: Path) -> Path:
    """Step into a single top-level wrapper folder.

    A lone folder holding only images or audio is a class, not a wrapper.
    """
    top_level = [d for d in extracted_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if len(top_level) != 1:
        return extracted_dir
    media = IMAGE_EXTENSIONS | AUDIO_EXTENSIONS
    wraps = any(p.is_dir() or p.suffix.lower() not in media for p in top_level[0].iterdir())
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
    members = archive.infolist()
    _validate_archive_size((member.file_size for member in members), len(members))
    for member in members:
        _validate_archive_target(destination, member.filename)
        if _zip_member_is_symlink(member):
            raise ValueError(f"Unsafe archive member link: {member.filename}")

    destination.mkdir(parents=True, exist_ok=True)
    # Inside ``destination``, so that moving into place is a rename on one filesystem.
    with tempfile.TemporaryDirectory(prefix=".dagnam-unzip-", dir=destination) as temporary:
        staging = Path(temporary)
        # Again from where the files are written first: ``..`` leads elsewhere from there.
        for member in members:
            _validate_archive_target(staging, member.filename)
        writer = _CountedWriter()
        for member in members:
            target = staging / member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member, "r") as src:
                writer.copy(src, target)
        _move_into(staging, destination)


def _move_into(staging: Path, destination: Path) -> None:
    """Move everything under ``staging`` to the same place under ``destination``."""
    for source in sorted(staging.rglob("*")):  # a folder sorts before what is in it
        target = destination / source.relative_to(staging)
        if source.is_dir():
            target.mkdir(exist_ok=True)
        else:
            os.replace(source, target)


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
        target = destination / member.name
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        src = archive.extractfile(member)
        if src is None:
            raise ValueError(f"Unable to extract archive member: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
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
