"""CLI ``projects shares``."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture


def test_share_links_are_listed_and_revoked(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        list_shares=mock.Mock(return_value={"items": [{"id": "s1"}], "next_cursor": None}),
        revoke_share=mock.Mock(return_value=None),
    )
    with mock.patch("dagnam.projects", fake):
        run_cli(["projects", "shares", "list", "p1"])
        assert json.loads(capsys.readouterr().out)["items"] == [{"id": "s1"}]
        run_cli(["projects", "shares", "revoke", "p1", "s1"])
        assert "s1" in capsys.readouterr().out
    fake.list_shares.assert_called_once_with("p1")
    fake.revoke_share.assert_called_once_with("p1", "s1")
