"""What ``audit cancel`` and ``audit delete`` print about a receipt."""

from __future__ import annotations

from pathlib import Path

import pytest

from dagnam._types import JsonObject
from dagnam.cli.audit_receipt import finish, render_receipt, unknown_note

RECEIPT: JsonObject = {
    "audit_status": "deleted",
    "entries": [
        {"kind": "deployment", "id": "dep-1", "status": "deleted", "was_serving": True},
        {"kind": "dataset", "id": "ds-1", "status": "kept", "code": "in_use_elsewhere"},
    ],
}


def test_the_table_names_each_row_and_where_the_receipt_is() -> None:
    text = render_receipt(RECEIPT, Path("deleted.json"))
    assert "deployment dep-1: deleted (was serving)" in text
    assert "dataset ds-1: kept [in_use_elsewhere]" in text
    assert text.endswith("Receipt: deleted.json")


def test_a_kept_row_is_counted_and_fails_nothing() -> None:
    assert finish(RECEIPT, "delete") == (0, 0, 1, 0)


def test_unknown_rows_are_said_on_stderr_only_when_there_are_any(
    capsys: pytest.CaptureFixture[str],
) -> None:
    unknown_note(0)
    assert capsys.readouterr().err == ""
    unknown_note(1)
    assert "1 receipt row has a status" in capsys.readouterr().err
