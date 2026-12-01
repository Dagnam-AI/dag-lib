"""Archive extraction: checked, bounded, and either complete or not there at all."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
import shutil
import stat
import tarfile
from uuid import uuid4
import zipfile

from dagnam.data.loaders.media import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS

_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024
_MAX_ARCHIVE_MEMBERS = 200_000
# Written inside ``_extracted/`` once the whole archive is there.
_COMPLETE = ".dagnam-complete"


def extract_once(destination: Path, extract: Callable[[Path], None]) -> None:
    """Fill ``destination`` with everything ``extract`` writes, unless that is already done.

    ``extract`` writes into a new folder beside ``destination``, which is marked
    complete and renamed into place: a failed or killed run never leaves a part
    there. A folder without the mark (a part, or one from an earlier release) is
    replaced; a marked one is never deleted, so processes extracting at once all
    read a whole folder. ``destination``'s parent must exist.
    """
    if (destination / _COMPLETE).exists():
        return
    staging = destination.with_name(f"_extracting-{uuid4().hex}")
    staging.mkdir()
    try:
        extract(staging)
        (staging / _COMPLETE).touch()
        _publish(staging, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _publish(staging: Path, destination: Path) -> None:
    """Rename ``staging`` to ``destination``, unless a marked folder is already there.

    Nothing is deleted in place: an unmarked folder is first moved aside, and put
    back if another process finished it in between.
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
            stale.rename(destination)
            return
        shutil.rmtree(stale, ignore_errors=True)
    staging.rename(destination)


def ensure_extracted(data_dir: Path) -> Path:
    """Extract an archive in data_dir if one exists and return the extraction root.

    Supports .zip, .tar.gz, .tar.bz2, and .tar archives. Extracts into
    a ``_extracted/`` subdirectory to avoid polluting the cache folder.

    Without an archive, returns data_dir itself. The root is the same on the
    first call and on every later one.
    """
    extracted_dir = data_dir / "_extracted"
    if (extracted_dir / _COMPLETE).exists():
        return _extraction_root(extracted_dir)

    # Look for archive files
    archives = list(data_dir.glob("*.zip")) + list(data_dir.glob("*.tar*"))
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


def safe_extract_zip(archive: zipfile.ZipFile, destination: Path) -> None:
    members = archive.infolist()
    _validate_archive_size((member.file_size for member in members), len(members))
    for member in members:
        _validate_archive_target(destination, member.filename)
        if _zip_member_is_symlink(member):
            raise ValueError(f"Unsafe archive member link: {member.filename}")

    for member in members:
        target = destination / member.filename
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member, "r") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)


def _safe_extract_tar(archive: tarfile.TarFile, destination: Path) -> None:
    members = archive.getmembers()
    _validate_archive_size((member.size for member in members), len(members))
    for member in members:
        _validate_archive_target(destination, member.name)
        if member.issym() or member.islnk():
            raise ValueError(f"Unsafe archive member link: {member.name}")
        if not (member.isdir() or member.isfile()):
            raise ValueError(f"Unsafe archive member type: {member.name}")

    for member in members:
        target = destination / member.name
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        src = archive.extractfile(member)
        if src is None:
            raise ValueError(f"Unable to extract archive member: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)


def _zip_member_is_symlink(member: zipfile.ZipInfo) -> bool:
    file_type = (member.external_attr >> 16) & 0o170000
    return file_type == stat.S_IFLNK


def _validate_archive_size(member_sizes: Iterable[int], member_count: int) -> None:
    if member_count > _MAX_ARCHIVE_MEMBERS:
        raise ValueError(f"Archive has too many members: {member_count}")

    total_size = 0
    for size in member_sizes:
        total_size += max(0, int(size or 0))
        if total_size > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise ValueError(
                "Archive is too large after decompression "
                f"({total_size} bytes > {_MAX_ARCHIVE_UNCOMPRESSED_BYTES} bytes)"
            )
