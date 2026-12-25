"""CLI ``playground``."""

from __future__ import annotations

import json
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
        assert json.loads(capsys.readouterr().out)["items"] == [{"id": "s1"}]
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
