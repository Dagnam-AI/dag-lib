"""Format decoder protocol for descriptor-driven system datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from dagnam._core.exceptions import DagnamError
from dagnam.data.loaders.system.column_store import ColumnStore


class DecodeError(DagnamError):
    """Raised when a declared system-dataset format cannot be decoded."""


class SplitNotDeclaredError(DecodeError):
    """Raised for a ``val`` or ``test`` part that the dataset's layout does not name."""

    def __init__(self, split: str) -> None:
        super().__init__(f"the dataset has no {split} split of its own")


class FormatDecoder(Protocol):
    """Decode one artifact format into a ColumnStore split."""

    def decode(
        self,
        artifact_dir: Path,
        layout: dict[str, object],
        split: str,
    ) -> ColumnStore: ...
