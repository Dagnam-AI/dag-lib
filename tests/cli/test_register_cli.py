"""CLI ``register`` subcommand: terminal-only account onboarding."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from dagnam.cli import register as register_mod

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, PytestMonkeyPatch, StrCapture


def _prompts(email: str, password: str, confirm: str | None = None):
    answers = iter([email])

    def _input(_prompt: str) -> str:
        return next(answers)

    passwords = iter([password, confirm if confirm is not None else password])

    def _getpass(_prompt: str) -> str:
        return next(passwords)

    return _getpass, _input


def _config_paths(tmp_path: Path, monkeypatch: PytestMonkeyPatch) -> Path:
    config_dir = tmp_path / ".dagnam"
    config_file = config_dir / "config.json"
    monkeypatch.setattr("dagnam._core.config.CONFIG_DIR", config_dir)
    monkeypatch.setattr("dagnam._core.config.CONFIG_FILE", config_file)
    return config_file


# ------------------------------------------------------------- happy path


def test_register_empty_email_aborts(tmp_path: Path, monkeypatch: PytestMonkeyPatch) -> None:
    _config_paths(tmp_path, monkeypatch)
    getpass_func, input_func = _prompts("   ", "Secret123!")
    with pytest.raises(SystemExit):
        register_mod.cmd_register(
            argparse.Namespace(api_url=None), getpass_func=getpass_func, input_func=input_func
        )


def test_register_empty_password_aborts(tmp_path: Path, monkeypatch: PytestMonkeyPatch) -> None:
    _config_paths(tmp_path, monkeypatch)
    getpass_func, input_func = _prompts("a@b.c", "")
    with pytest.raises(SystemExit):
        register_mod.cmd_register(
            argparse.Namespace(api_url=None), getpass_func=getpass_func, input_func=input_func
        )


def test_register_password_mismatch_aborts_without_echoing(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    _config_paths(tmp_path, monkeypatch)
    getpass_func, input_func = _prompts("a@b.c", "Secret123!", "Different456!")
    with pytest.raises(SystemExit):
        register_mod.cmd_register(
            argparse.Namespace(api_url=None), getpass_func=getpass_func, input_func=input_func
        )
    captured = capsys.readouterr()
    assert "Secret123!" not in captured.out + captured.err
    assert "Different456!" not in captured.out + captured.err


# ------------------------------------------------------------- error paths


def test_register_400_email_exists_surfaces_clear_error(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    _config_paths(tmp_path, monkeypatch)
    from dagnam._core.exceptions import APIError

    fake = SimpleNamespace(
        register=mock.Mock(side_effect=APIError(400, "Email already registered"))
    )
    getpass_func, input_func = _prompts("a@b.c", "Secret123!")
    with mock.patch("dagnam.account", fake), pytest.raises(SystemExit):
        register_mod.cmd_register(
            argparse.Namespace(api_url=None), getpass_func=getpass_func, input_func=input_func
        )
    err = capsys.readouterr().err
    assert "Registration failed" in err


def test_register_403_prints_email_verification_guidance(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    _config_paths(tmp_path, monkeypatch)
    from dagnam._core.exceptions import APIError

    fake = SimpleNamespace(register=mock.Mock(side_effect=APIError(403, "verify your email")))
    getpass_func, input_func = _prompts("a@b.c", "Secret123!")
    with mock.patch("dagnam.account", fake), pytest.raises(SystemExit):
        register_mod.cmd_register(
            argparse.Namespace(api_url=None), getpass_func=getpass_func, input_func=input_func
        )
    err = capsys.readouterr().err
    assert "email verification" in err
    assert "dagnam login" in err


def test_register_403_without_verification_surfaces_server_reason(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    _config_paths(tmp_path, monkeypatch)
    from dagnam._core.exceptions import APIError

    # A 403 whose body does NOT name verification (today's real case: a
    # suspended/deleted account failing the login step) must surface the
    # server's actual reason, never the misleading email-verification hint.
    fake = SimpleNamespace(register=mock.Mock(side_effect=APIError(403, "Account suspended")))
    getpass_func, input_func = _prompts("a@b.c", "Secret123!")
    with mock.patch("dagnam.account", fake), pytest.raises(SystemExit):
        register_mod.cmd_register(
            argparse.Namespace(api_url=None), getpass_func=getpass_func, input_func=input_func
        )
    err = capsys.readouterr().err
    assert "Registration failed" in err
    assert "Account suspended" in err
    assert "email verification" not in err


def test_register_401_login_autherror_surfaces_clear_error(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    _config_paths(tmp_path, monkeypatch)
    from dagnam._core.exceptions import AuthError

    fake = SimpleNamespace(register=mock.Mock(side_effect=AuthError("Incorrect email or password")))
    getpass_func, input_func = _prompts("a@b.c", "Secret123!")
    with mock.patch("dagnam.account", fake), pytest.raises(SystemExit):
        register_mod.cmd_register(
            argparse.Namespace(api_url=None), getpass_func=getpass_func, input_func=input_func
        )
    err = capsys.readouterr().err
    assert "Registration failed" in err


def test_register_wires_top_level_command(
    capsys: StrCapture, run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    _config_paths(tmp_path, monkeypatch)
    getpass_func, input_func = _prompts("a@b.c", "Secret123!")
    monkeypatch.setattr("getpass.getpass", getpass_func)
    monkeypatch.setattr("builtins.input", input_func)
    fake = SimpleNamespace(register=mock.Mock(return_value={"id": "1"}))
    with mock.patch("dagnam.account", fake):
        exit_code = run_cli(["register"])
    assert exit_code == 0
    fake.register.assert_called_once_with("a@b.c", "Secret123!", api_url=None)
    out = capsys.readouterr().out
    assert "verify" in out.lower()
    assert "dagnam login" in out
    assert not (tmp_path / ".dagnam" / "config.json").exists()
