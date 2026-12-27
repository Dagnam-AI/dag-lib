"""Exporting a checkpoint and asking for a run archive."""

from __future__ import annotations

from unittest.mock import MagicMock

from dagnam._core.client import DagnamClient
from dagnam.resources import training_exports


def test_each_call_delegates_with_text_ids() -> None:
    client = MagicMock(spec=DagnamClient)
    training_exports.continue_quote("j1", client=client)
    client.get_continue_quote.assert_called_once_with("j1")
    training_exports.export_checkpoint("j1", "c1", rate_id="r1", client=client)
    client.export_checkpoint.assert_called_once_with(
        "j1", "c1", rate_id="r1", max_duration_seconds=None
    )
    training_exports.request_run_archive("j1", client=client)
    client.request_run_archive.assert_called_once_with("j1")
