"""CLI ``playground``."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture


def test_list_get_and_delete(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        list_sessions=mock.Mock(return_value={"items": [{"id": "s1"}], "next_cursor": None}),
        get_session=mock.Mock(return_value={"id": "s1"}),
        delete_session=mock.Mock(return_value=None),
    )
    with mock.patch("dagnam.playground", fake):
        run_cli(["playground", "list", "--deployment-id", "d1", "--mine", "--limit", "5"])
        assert "s1" in capsys.readouterr().out
        run_cli(["playground", "get", "s1"])
        assert json.loads(capsys.readouterr().out) == {"id": "s1"}
        run_cli(["playground", "delete", "s1"])
        assert "s1" in capsys.readouterr().out
    fake.list_sessions.assert_called_once_with(deployment_id="d1", mine=True, limit=5, cursor=None)
    fake.get_session.assert_called_once_with("s1")
    fake.delete_session.assert_called_once_with("s1")


def test_without_mine_the_list_shows_everyones(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(list_sessions=mock.Mock(return_value={"items": []}))
    with mock.patch("dagnam.playground", fake):
        run_cli(["playground", "list"])
    assert fake.list_sessions.call_args.kwargs["mine"] is None


PAGE = {
    "items": [
        {
            "id": "11111111-2222-3333-4444-555555555555",
            "title": "greeting",
            "deployment_id": "d1",
            "deployment_name": "support-bot",
            "visibility": "staff",
            "creator_name": None,
            "state": {"prompt": "a member's saved words"},
        },
        {"id": "s2", "title": "bare", "deployment_id": "d-unnamed", "visibility": "private"},
    ],
    "next_cursor": "c2",
}


def test_the_list_is_a_summary_without_the_saved_state(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    saved = tmp_path / "sessions.json"
    fake = SimpleNamespace(list_sessions=mock.Mock(return_value=PAGE))
    with mock.patch("dagnam.playground", fake):
        run_cli(["playground", "list", "--output", str(saved)])
        shown = capsys.readouterr().out
        run_cli(["playground", "list", "--json"])
        raw = capsys.readouterr().out
    for word in ("greeting", "support-bot", "staff", "d-unnamed", "Next page: --cursor c2"):
        assert word in shown
    assert "saved words" not in shown
    assert json.loads(raw) == PAGE
    assert json.loads(saved.read_text(encoding="utf-8")) == PAGE


def test_an_empty_list_says_so(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(list_sessions=mock.Mock(return_value={"items": [], "next_cursor": None}))
    with mock.patch("dagnam.playground", fake):
        run_cli(["playground", "list"])
    assert capsys.readouterr().out.strip() == "No sessions found."
