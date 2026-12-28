"""Exporting a checkpoint and asking for a run archive."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from dagnam._core.client import DagnamClient
from dagnam.resources import training_exports


def test_each_call_delegates_with_text_ids() -> None:
    client = MagicMock(spec=DagnamClient)
    training_exports.continue_quote("j1", client=client)
    client.get_continue_quote.assert_called_once_with("j1")
    training_exports.export_checkpoint("j1", "c1", rate_id="r1", client=client)
    client.export_checkpoint.assert_called_once_with(
        "j1", "c1", rate_id="r1", max_duration_seconds=None, idempotency_key=None
    )
    training_exports.request_run_archive("j1", client=client)
    client.request_run_archive.assert_called_once_with("j1", None)
    training_exports.request_run_archive("j1", ["code"], client=client)
    client.request_run_archive.assert_called_with("j1", ["code"])


def test_the_archive_is_read_and_saved_under_a_safe_name(tmp_path: Path) -> None:
    client = MagicMock(spec=DagnamClient)
    training_exports.get_run_archive("j1", client=client)
    client.get_run_archive.assert_called_once_with("j1")
    training_exports.download_run_archive("../j1", tmp_path, client=client)
    job, dest = client.download_run_archive.call_args.args
    assert job == "../j1"
    assert dest.parent == tmp_path
