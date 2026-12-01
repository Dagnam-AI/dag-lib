"""Fixtures shared by the data tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

import dagnam.training as training


@pytest.fixture
def server_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Load datasets from sidecars, and write the metrics log into the test's directory.

    Returns the sidecar directory; the log is ``metrics.jsonl`` beside it.
    """
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    monkeypatch.setenv("DAGNAM_INTERNAL", "1")
    monkeypatch.setenv("DAGNAM_META_DIR", str(meta_dir))
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(tmp_path / "metrics.jsonl"))
    training._reset()
    yield meta_dir
    training._close_file()
    monkeypatch.delenv("DAGNAM_METRICS_PATH")
    training._reset()
