"""CLI: ``deployments rotate-key``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest import mock

import pytest

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture

ROTATED = {"key_prefix": "dk_demo", "api_key": "dk_demo_secret"}


@pytest.mark.parametrize(
    ("flags", "revoke", "said"),
    [
        ([], False, "keeps working for 24 hours; any older key no longer works"),
        (["--revoke-previous"], True, "no longer works"),
    ],
)
def test_the_new_key_is_printed_once_with_the_old_keys_fate(
    run_cli: CliRunner, capsys: StrCapture, flags: list[str], revoke: bool, said: str
) -> None:
    with mock.patch("dagnam.deployments.rotate_key", return_value=ROTATED) as rotate:
        assert run_cli(["deployments", "rotate-key", "d1", *flags]) == 0
    rotate.assert_called_once_with("d1", revoke_previous=revoke)
    out = capsys.readouterr().out
    assert out.count("dk_demo_secret") == 1
    assert said in out


def test_json_prints_the_answer(run_cli: CliRunner, capsys: StrCapture) -> None:
    with mock.patch("dagnam.deployments.rotate_key", return_value=ROTATED):
        run_cli(["deployments", "rotate-key", "d1", "--json"])
    assert json.loads(capsys.readouterr().out) == ROTATED


def test_help_says_only_one_previous_key_is_kept(run_cli: CliRunner, capsys: StrCapture) -> None:
    with pytest.raises(SystemExit):
        run_cli(["deployments", "rotate-key", "--help"])
    assert "Only one previous key is kept" in " ".join(capsys.readouterr().out.split())
