"""Builders and probes shared by the archive tests."""

from __future__ import annotations

import os
from pathlib import Path
import zipfile


def two_classes(data_dir: Path) -> None:
    with zipfile.ZipFile(data_dir / "data.zip", "w") as zf:
        zf.writestr("cat/0.png", "x")
        zf.writestr("dog/0.png", "x")


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.png"))


def age(folder: Path) -> None:
    """Make a folder look as if nothing was added to it for a long time."""
    os.utime(folder, (0, 0))
