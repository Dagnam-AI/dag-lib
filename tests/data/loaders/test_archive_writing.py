"""``archive`` writing files: sizes that are not as declared, and moving into place."""

from __future__ import annotations

import errno
import io
import os
from pathlib import Path
import struct
import tarfile
import zipfile

import pytest
from tests.data.loaders._archive_helpers import names as _names

from dagnam.data.loaders import archive as archive_module
from dagnam.data.loaders.archive import ensure_extracted, safe_extract_zip
from dagnam.data.loaders.system.decoders import _helpers
from dagnam.data.loaders.system.decoders._helpers import safe_extract_tar
from dagnam.data.loaders.system.decoders.base import DecodeError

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


# ---------------------------------------------------------------- moving into place


def _small_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mnt/new.txt", "new")
        zf.writestr("mnt/old.txt", "new")
        zf.writestr("top.txt", "new")


@pytest.mark.parametrize("code", [errno.EXDEV, errno.EACCES])
def test_a_mount_point_in_the_folder_is_copied_into(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    _small_zip(tmp_path / "a.zip")
    out = tmp_path / "out"
    (out / "mnt").mkdir(parents=True)
    replace = os.replace

    def mounted(source: Path, target: Path) -> None:
        if Path(target).parent.name == "mnt":
            raise OSError(code, os.strerror(code))
        replace(source, target)

    monkeypatch.setattr(os, "replace", mounted)
    with zipfile.ZipFile(tmp_path / "a.zip") as zf:
        if code == errno.EXDEV:
            safe_extract_zip(zf, out)
            assert (out / "mnt" / "new.txt").read_text() == "new"
            assert (out / "top.txt").read_text() == "new"
        else:
            with pytest.raises(PermissionError):
                safe_extract_zip(zf, out)
    assert not list(out.glob(".dagnam-unzip-*"))


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_an_overwritten_file_stays_the_same_file(tmp_path: Path) -> None:
    """Its mode, its other hard links and a link in its place are kept."""
    _small_zip(tmp_path / "a.zip")
    out = tmp_path / "out"
    (out / "mnt").mkdir(parents=True)
    (out / "mnt" / "old.txt").write_text("old")
    (out / "mnt" / "old.txt").chmod(0o750)
    os.link(out / "mnt" / "old.txt", out / "also.txt")
    (out / "real.txt").write_text("old")
    (out / "top.txt").symlink_to(out / "real.txt")
    with zipfile.ZipFile(tmp_path / "a.zip") as zf:
        safe_extract_zip(zf, out)
    assert (out / "mnt" / "old.txt").stat().st_mode & 0o777 == 0o750
    assert (out / "also.txt").read_text() == "new"
    assert (out / "top.txt").is_symlink()
    assert (out / "real.txt").read_text() == "new"
