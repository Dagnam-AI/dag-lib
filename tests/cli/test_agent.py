"""Tests for the `dagnam agent` CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from dagnam._agent import install as install_mod
from dagnam.cli import agent as agent_cli

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, StrCapture


def _ns(**kw: object) -> argparse.Namespace:
    return argparse.Namespace(**kw)


def _record_installs(monkeypatch: PytestMonkeyPatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def fake(h: str, *, method: str = "copy") -> install_mod.InstallResult:
        calls.append((h, method))
        return install_mod.InstallResult(harness=h, skill_dest=Path(h), method=method)

    monkeypatch.setattr(install_mod, "install_harness", fake)
    return calls


# --- install ----------------------------------------------------------------


def test_install_all_flag_skips_prompt_and_installs_detected(
    monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude", "codex"])
    calls = _record_installs(monkeypatch)
    agent_cli.cmd_agent_install(_ns(all=True, yes=True, claude=False, codex=False, symlink=False))
    assert [h for h, _ in calls] == ["claude", "codex"]
    assert "Installed" in capsys.readouterr().out


def test_install_explicit_claude_flag_uses_chosen(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude", "codex"])
    calls = _record_installs(monkeypatch)
    agent_cli.cmd_agent_install(_ns(all=False, yes=True, claude=True, codex=False, symlink=False))
    assert [h for h, _ in calls] == ["claude"]  # honored the flag, did not auto-detect


def test_install_prompt_accepted_with_symlink(
    monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude"])
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    calls = _record_installs(monkeypatch)
    agent_cli.cmd_agent_install(_ns(all=False, yes=False, claude=False, codex=False, symlink=True))
    assert calls == [("claude", "symlink")]
    assert "Installed" in capsys.readouterr().out


def test_install_declined_at_prompt_installs_nothing(
    monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude"])
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    calls = _record_installs(monkeypatch)
    agent_cli.cmd_agent_install(_ns(all=False, yes=False, claude=False, codex=False, symlink=False))
    assert calls == []
    assert "Aborted" in capsys.readouterr().out


def test_install_no_harness_detected_errors(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: [])
    with pytest.raises(SystemExit):
        agent_cli.cmd_agent_install(
            _ns(all=False, yes=True, claude=False, codex=False, symlink=False)
        )


def test_install_names_every_file_and_says_codex_must_trust_the_hook(
    monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["codex"])
    _record_installs(monkeypatch)
    agent_cli.cmd_agent_install(_ns(all=True, yes=True, claude=False, codex=False, symlink=False))
    out = capsys.readouterr().out
    assert str(install_mod.plan_for("codex").extra_dests[0]) in out
    assert "until you trust it" in out


def test_install_says_when_the_runner_was_not_placed(
    monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude"])

    def no_runner(harness: str, *, method: str = "copy") -> install_mod.InstallResult:
        return install_mod.InstallResult(
            harness=harness, skill_dest=Path(harness), method=method, runner_error="denied"
        )

    monkeypatch.setattr(install_mod, "install_harness", no_runner)
    agent_cli.cmd_agent_install(_ns(all=True, yes=True, claude=False, codex=False, symlink=False))
    out = capsys.readouterr().out
    assert "The dagnam-runner subagent was not installed: denied\n" in out
    assert "Installed the Dagnam skill for: claude" in out


def test_install_reports_a_guard_it_could_not_add(
    monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude"])

    def refuse(harness: str, *, method: str = "copy") -> None:
        raise ValueError("the guard was not added")

    monkeypatch.setattr(install_mod, "install_harness", refuse)
    with pytest.raises(SystemExit):
        agent_cli.cmd_agent_install(
            _ns(all=True, yes=True, claude=False, codex=False, symlink=False)
        )
    captured = capsys.readouterr()
    assert "the guard was not added" in captured.err
    assert "Installed" not in captured.out


@pytest.mark.parametrize("failure", [ValueError("unreadable"), PermissionError("read-only")])
def test_install_says_what_was_installed_before_a_refusal(
    failure: Exception, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude", "codex"])

    def second_fails(harness: str, *, method: str = "copy") -> install_mod.InstallResult:
        if harness == "codex":
            raise failure
        return install_mod.InstallResult(harness=harness, skill_dest=Path(harness), method=method)

    monkeypatch.setattr(install_mod, "install_harness", second_fails)
    with pytest.raises(SystemExit):
        agent_cli.cmd_agent_install(
            _ns(all=True, yes=True, claude=False, codex=False, symlink=False)
        )
    err = capsys.readouterr().err
    assert str(failure) in err
    assert "Already installed for: claude." in err


@pytest.mark.parametrize("failure", [ValueError("unreadable"), PermissionError("read-only")])
def test_uninstall_reports_a_guard_it_could_not_remove(
    failure: Exception, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["claude"])

    def refuse(harness: str) -> None:
        raise failure

    monkeypatch.setattr(install_mod, "uninstall_harness", refuse)
    with pytest.raises(SystemExit):
        agent_cli.cmd_agent_uninstall(_ns(all=True, yes=True, claude=False, codex=False))
    captured = capsys.readouterr()
    assert str(failure) in captured.err
    assert "Removed" not in captured.out


# --- uninstall --------------------------------------------------------------


def _record_uninstalls(monkeypatch: PytestMonkeyPatch) -> list[str]:
    removed: list[str] = []
    monkeypatch.setattr(install_mod, "uninstall_harness", lambda h: removed.append(h) or [])
    return removed


def test_uninstall_all_flag(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["codex"])
    removed = _record_uninstalls(monkeypatch)
    agent_cli.cmd_agent_uninstall(_ns(all=True, yes=True, claude=False, codex=False))
    assert removed == ["codex"]


def test_uninstall_prompt_accepted(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["codex"])
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    removed = _record_uninstalls(monkeypatch)
    agent_cli.cmd_agent_uninstall(_ns(all=False, yes=False, claude=False, codex=False))
    assert removed == ["codex"]


def test_uninstall_declined(monkeypatch: PytestMonkeyPatch, capsys: StrCapture) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: ["codex"])
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    removed = _record_uninstalls(monkeypatch)
    agent_cli.cmd_agent_uninstall(_ns(all=False, yes=False, claude=False, codex=False))
    assert removed == []
    assert "Aborted" in capsys.readouterr().out


def test_uninstall_no_harness_detected_errors(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "detect_harnesses", lambda: [])
    with pytest.raises(SystemExit):
        agent_cli.cmd_agent_uninstall(_ns(all=False, yes=True, claude=False, codex=False))


# --- registration -----------------------------------------------------------


def test_register_agent_wires_subcommand() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    agent_cli.register_agent(sub)
    args = parser.parse_args(["agent", "install", "--all", "--yes"])
    assert args.func is agent_cli.cmd_agent_install
    args2 = parser.parse_args(["agent", "uninstall", "--all", "--yes"])
    assert args2.func is agent_cli.cmd_agent_uninstall
