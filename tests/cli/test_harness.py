"""CLI ``deployments harness-config``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from dagnam.resources import harness

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture

PAGE = {"items": [{"capabilities": {"tools": True, "context_window": 32768}}]}
ARGS = ["deployments", "harness-config", "dep-1", "--tool", "claude-code"]


def test_only_the_revisions_route_is_called(run_cli: CliRunner, capsys: StrCapture) -> None:
    with mock.patch("dagnam.deployments") as fake:
        fake.revisions.return_value = PAGE
        assert run_cli(ARGS) == 0
    assert [name for name, _, _ in fake.method_calls] == ["revisions"]
    assert "ANTHROPIC_BASE_URL" in capsys.readouterr().out


def test_the_key_never_appears_in_output(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(harness.KEY_VARIABLE, "dk-planted")
    with mock.patch("dagnam.deployments.revisions", return_value=PAGE):
        run_cli([*ARGS, "--out", str(tmp_path)])
    captured = capsys.readouterr()
    written = (tmp_path / "claude-code.env").read_text(encoding="utf-8")
    assert "dk-planted" not in captured.out + captured.err + written


def test_existing_files_need_overwrite(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    target = tmp_path / "claude-code.env"
    target.write_text("mine", encoding="utf-8")
    with mock.patch("dagnam.deployments.revisions", return_value=PAGE):
        with pytest.raises(SystemExit):
            run_cli([*ARGS, "--out", str(tmp_path)])
        assert target.read_text(encoding="utf-8") == "mine"
        run_cli([*ARGS, "--out", str(tmp_path), "--overwrite"])
    assert "ANTHROPIC" in target.read_text(encoding="utf-8")


def test_a_deployment_with_no_revision_is_refused(run_cli: CliRunner) -> None:
    with (
        mock.patch("dagnam.deployments.revisions", return_value={"items": []}),
        pytest.raises(SystemExit),
    ):
        run_cli(ARGS)


def test_codex_names_the_catalog_where_it_is_written(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    with (
        mock.patch("dagnam.deployments.revisions", return_value=PAGE),
        mock.patch("dagnam.resources.harness.bundled_codex_entry", return_value={}),
    ):
        run_cli([*ARGS[:-1], "codex", "--out", str(tmp_path)])
    text = (tmp_path / "config.toml").read_text(encoding="utf-8")
    assert str(tmp_path.resolve() / "model_catalog.json") in text
    assert "CODEX_HOME=" in capsys.readouterr().out


def test_the_revision_being_served_is_read_not_the_newest(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    newest = {"capabilities": {"tools": False}}
    served = {"is_active": True, "capabilities": {"tools": True}}
    with mock.patch("dagnam.deployments.revisions", return_value={"items": [newest, served]}):
        assert run_cli(ARGS) == 0
    assert "ANTHROPIC_BASE_URL" in capsys.readouterr().out


def test_the_served_revision_is_found_past_the_first_page(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    pages = {
        None: {"items": [{"capabilities": {"tools": False}}], "next_cursor": "c"},
        "c": {"items": [{"is_active": True, "capabilities": {"tools": True}}]},
    }

    def revisions(_deployment_id: str, *, cursor: str | None = None) -> object:
        return pages[cursor]

    with mock.patch("dagnam.deployments.revisions", side_effect=revisions) as listed:
        assert run_cli(ARGS) == 0
    assert listed.call_count == 2
    assert "ANTHROPIC_BASE_URL" in capsys.readouterr().out
