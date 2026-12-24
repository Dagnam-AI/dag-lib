"""A table's picture column: each cell is the path of a picture stored beside the table.

The server checked every path when it analysed the archive. The checks are made
again here, because the files a loader meets may not be the ones the server saw
(a local folder, a cache another program wrote to): a cell is a plain relative
path to a file that is not hidden, that file is inside the dataset's folder once
links are followed, and only the listed picture formats are decoded. A refusal
names the row and the column, never the cell: a run's log is read by more people
than the table.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
import os
from pathlib import Path
from typing import TYPE_CHECKING, cast
import unicodedata

from dagnam.data.loaders.system.column_store import Column
from dagnam.data.loaders.system.decoders._helpers import read_rgb, safe_subpath
from dagnam.data.loaders.system.decoders.base import DecodeError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

#: The file endings a picture cell may have: the server's list, in its order.
PICTURE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")
#: The formats Pillow may try for such a file. Nothing else is decoded, whatever the name says.
PICTURE_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF")
_PATH_MAX_BYTES = 4096


def _plain(cell: str) -> bool:
    """Whether ``cell`` is a plain relative path, by the server's rule."""
    # In bytes, as the server counts and looks: a colon second in any name is a drive letter.
    return (
        len(cell.encode(errors="replace")) <= _PATH_MAX_BYTES
        # Cc is a control character; Cs is half a surrogate pair, which names no file.
        and not any(ch == "\\" or unicodedata.category(ch) in ("Cc", "Cs") for ch in cell)
        and all(
            name not in ("", ".", "..") and name.encode(errors="replace")[1:2] != b":"
            for name in cell.split("/")
        )
    )


def _picture_path(root: Path, cell: object, row: int, column: str) -> Path:
    """The one file ``cell`` names under ``root``."""
    where = f"Row {row} of column {column!r}"
    if not isinstance(cell, str) or not _plain(cell) or not cell.lower().endswith(PICTURE_SUFFIXES):
        raise DecodeError(f"{where} does not hold a plain relative path to a picture.")
    # Hidden files do not count in the archive, so no cell names one. A ``__MACOSX`` folder is not
    # looked for: the server leaves it out at the archive's root only, and accepts one further down.
    if not cell.split("/")[-1].startswith("."):
        # A ZIP made on macOS holds UTF-8 names without saying so; an earlier dagnam extracted
        # them as cp437, and a folder it filled is still read.
        for spelling in (cell, cell.encode().decode("cp437")):
            try:
                path = safe_subpath(root, spelling)
            except DecodeError:
                # Its message holds the cell.
                raise DecodeError(f"{where} names a path that escapes dataset directory.") from None
            # Not Path.is_file, which raises for a name longer than the file system takes.
            if os.path.isfile(path):
                return path
    raise DecodeError(f"{where} names a picture the archive does not hold.")


def picture_paths(root: Path, cells: Sequence[object], *, column: str) -> list[Path]:
    """The file each cell of a picture column names under ``root``, in row order.

    Raises:
        DecodeError: a cell is not a plain relative path to a picture, the file
            it names is not there or is hidden, or it lies outside ``root``.
            Rows are counted from 1, as the platform counts them.
    """
    found: dict[str, Path] = {}
    paths: list[Path] = []
    for row, cell in enumerate(cells, start=1):
        # Many rows may name one picture: each path is checked once.
        path = found.get(cell) if isinstance(cell, str) else None
        if path is None:
            path = _picture_path(root, cell, row, column)
            found[cast("str", cell)] = path
        paths.append(path)
    return paths


def read_picture(path: Path) -> npt.NDArray[np.uint8]:
    """Decode one picture as RGB, trying only :data:`PICTURE_FORMATS`.

    Raises:
        DecodeError: the file cannot be read, is not one of those formats, is
            damaged, or is too large to decode safely.
    """
    try:
        return read_rgb(path, formats=PICTURE_FORMATS)
    except (DecodeError, MemoryError):
        # The pixel limit's own refusal, and a machine out of memory: neither is a damaged file.
        raise
    except Exception as exc:
        # Pillow's readers raise many types for damaged bytes (OSError, EOFError, IndexError,
        # SyntaxError, struct.error among them). Its message holds the file's name: not chained.
        if isinstance(exc, OSError) and exc.errno is not None:
            # Gone or unreadable since the column was built. Its damaged-bytes errors have no
            # errno, and ``strerror`` names no file.
            raise DecodeError(f"The file could not be read ({os.strerror(exc.errno)}).") from None
        raise DecodeError(
            "The file is not a picture this dagnam reads (JPEG, PNG, WebP, BMP or GIF)."
        ) from None


def _read_row(path: Path, *, rows: dict[Path, int], column: str) -> npt.NDArray[np.uint8]:
    """:func:`read_picture`, saying which row asked. At module level so that it can be pickled."""
    try:
        return read_picture(path)
    except DecodeError as exc:
        raise DecodeError(f"Row {rows[path]} of column {column!r}: {exc}") from None


def picture_column(root: Path, cells: Sequence[object], *, column: str) -> Column:
    """A lazy column of the pictures ``cells`` name: checked now, decoded when a row is asked for."""
    paths = picture_paths(root, cells, column=column)
    rows: dict[Path, int] = {}
    for row, path in enumerate(paths, start=1):
        rows.setdefault(path, row)
    return Column.lazy(paths, partial(_read_row, rows=rows, column=column))
