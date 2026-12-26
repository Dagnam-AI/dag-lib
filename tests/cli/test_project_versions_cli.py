"""CLI paging of project lists, and the deleted/undelete commands."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture


def test_list_with_a_cursor(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        list=mock.Mock(return_value={"items": [{"id": "p1"}], "total": 2, "next_cursor": "n"})
    )
    with mock.patch("dagnam.projects", fake):
        run_cli(["projects", "list", "--cursor", "c", "--json"])
    assert json.loads(capsys.readouterr().out)["next_cursor"] == "n"
    assert fake.list.call_args.kwargs["cursor"] == "c"


def test_list_all_reads_every_page(run_cli: CliRunner, capsys: StrCapture) -> None:
    pages = [
        {"items": [{"id": "p1"}], "next_cursor": "n"},
        {"items": [{"id": "p2"}], "next_cursor": None},
    ]
    fake = SimpleNamespace(list=mock.Mock(side_effect=pages))
    with mock.patch("dagnam.projects", fake):
        run_cli(["projects", "list", "--all", "--json"])
    assert [i["id"] for i in json.loads(capsys.readouterr().out)["items"]] == ["p1", "p2"]


def test_versions_list_all(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        list_versions=mock.Mock(return_value={"items": [{"id": "v1"}], "next_cursor": None})
    )
    with mock.patch("dagnam.projects", fake):
        run_cli(["projects", "versions", "list", "p1", "--all"])
    assert "v1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [["projects", "list"], ["projects", "deleted"], ["projects", "versions", "list", "p1"]],
    ids=["list", "deleted", "versions"],
)
def test_page_is_rejected(run_cli: CliRunner, command: list[str]) -> None:
    with pytest.raises(SystemExit):
        run_cli([*command, "--page", "2"])


@pytest.mark.parametrize(
    ("items", "shown"),
    [([], "No deleted projects."), ([{"id": "p1", "live_share_links": 2}], "p1")],
    ids=["none", "one"],
)
def test_deleted(
    run_cli: CliRunner, capsys: StrCapture, items: list[dict[str, object]], shown: str
) -> None:
    fake = SimpleNamespace(list_deleted=mock.Mock(return_value={"items": items, "total": 1}))
    with mock.patch("dagnam.projects", fake):
        run_cli(["projects", "deleted"])
    assert shown in capsys.readouterr().out


@pytest.mark.parametrize(
    ("flags", "revoke"),
    [([], None), (["--revoke-share-links"], True), (["--keep-share-links"], False)],
    ids=["neither", "revoke", "keep"],
)
def test_undelete(run_cli: CliRunner, flags: list[str], revoke: bool | None) -> None:
    fake = SimpleNamespace(restore=mock.Mock(return_value={"id": "p1"}))
    with mock.patch("dagnam.projects", fake):
        run_cli(["projects", "undelete", "p1", *flags])
    fake.restore.assert_called_once_with("p1", revoke_share_links=revoke)


def test_update_can_clear_the_description(run_cli: CliRunner) -> None:
    with mock.patch("dagnam.projects.update", return_value={}) as update:
        run_cli(["projects", "update", "p1", "--clear-description"])
    update.assert_called_once_with("p1", clear_description=True)
