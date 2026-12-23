"""Fixtures shared by the agent integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: PytestMonkeyPatch) -> Path:
    """A temporary home, with nothing pointing the harnesses anywhere else."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return tmp_path
