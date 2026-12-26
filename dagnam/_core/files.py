"""Write a file without following a link, and without leaving half of it under its name.

Every download and every file that holds a secret is written through here.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import secrets
import stat
from typing import BinaryIO

_BINARY = getattr(os, "O_BINARY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)  # Windows has none: ``open_partial`` checks first
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)  # a pipe under the name must not hang the open


def temp_beside(dest: Path, suffix: str) -> Path:
    """An unused name in ``dest``'s folder that nobody can guess or plant beforehand."""
    return dest.with_name(f".dagnam-{secrets.token_hex(16)}{suffix}")


@contextmanager
def replacing(dest: Path, *, mode: int = 0o666) -> Generator[BinaryIO]:
    """Yield a new file that takes ``dest``'s place only if the block completes.

    A link at ``dest`` is replaced, never written through. ``mode`` is cut by the umask.
    """
    temp = temp_beside(dest, ".tmp")
    descriptor = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY, mode)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            yield handle
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def write_bytes(dest: Path, data: bytes, *, mode: int = 0o666) -> None:
    """Put ``data`` at ``dest`` whole, or leave ``dest`` as it was."""
    with replacing(dest, mode=mode) as handle:
        handle.write(data)


def resume_size(partial: Path) -> int:
    """The bytes of ``partial`` a download may carry on from.

    0 unless it is a plain file with this one name: what a link or a second name points at is
    someone else's file.
    """
    try:
        status = os.lstat(partial)
    except FileNotFoundError:
        return 0
    return status.st_size if stat.S_ISREG(status.st_mode) and status.st_nlink == 1 else 0


def open_partial(partial: Path) -> BinaryIO:
    """Open a resumable partial to append to it, creating it; refuse anything but a plain file."""
    if os.path.islink(partial):
        raise OSError(errno.ELOOP, "Refusing to write through a link", str(partial))
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | _NOFOLLOW | _NONBLOCK | _BINARY
    descriptor = os.open(partial, flags, 0o666)
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise OSError(errno.EPERM, "Not a plain file", str(partial))
        return os.fdopen(descriptor, "ab")
    except BaseException:
        os.close(descriptor)
        raise
