"""Unit tests for dagnam.cli module."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import requests_mock
from typing_extensions import override

from dagnam._core import update_notice
from dagnam._core.update_notice import HEADER
from dagnam.cli import build_parser, human_size, main
from dagnam.cli.common import format_ascii_art, resolve_version

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, StrCapture


class TestMainNoArgs:
    """Running with no arguments prints the banner help and exits 0."""

    def test_prints_banner_and_exits_zero(self, capsys: StrCapture) -> None:
        with mock.patch("sys.argv", ["dagnam"]):
            assert main() == 0
        out = capsys.readouterr().out
        assert format_ascii_art() in out
        assert "Commands:" in out


class TestHumanSize:
    def test_bytes(self) -> None:
        assert human_size(500) == "500.0 B"

    def test_kilobytes(self) -> None:
        assert human_size(2048) == "2.0 KB"

    def test_megabytes(self) -> None:
        assert human_size(5 * 1024 * 1024) == "5.0 MB"

    def test_zero(self) -> None:
        assert human_size(0) == "0.0 B"


class TestLogin:
    def test_creates_config_file(self, tmp_path: Path, monkeypatch: PytestMonkeyPatch) -> None:
        config_dir = tmp_path / ".dagnam"
        config_file = config_dir / "config.json"

        monkeypatch.setattr("getpass.getpass", lambda _: "test-key-123")
        monkeypatch.setattr("dagnam._core.config.CONFIG_DIR", config_dir)
        monkeypatch.setattr("dagnam._core.config.CONFIG_FILE", config_file)
        monkeypatch.setattr("sys.argv", ["dagnam", "login", "--key"])

        # Mock the client so it doesn't actually hit the network
        with mock.patch("dagnam._core.client.DagnamClient.get_account_standing"):
            main()

        assert "api_key" not in json.loads(config_file.read_text())
        stored = json.loads((config_dir / "credentials.json").read_text())
        assert stored[0] == "key"
        assert "test-key-123" in stored[1]

    def test_empty_key_exits(self, monkeypatch: PytestMonkeyPatch) -> None:
        monkeypatch.setattr("getpass.getpass", lambda _: "  ")
        monkeypatch.setattr("sys.argv", ["dagnam", "login", "--key"])

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1


class TestCacheList:
    def test_empty_cache(
        self, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        empty_dir = tmp_path / "datasets"
        empty_dir.mkdir()
        monkeypatch.setattr("dagnam.data.cache.DEFAULT_CACHE_DIR", empty_dir)
        monkeypatch.setattr("sys.argv", ["dagnam", "cache", "list"])
        main()
        assert "empty" in capsys.readouterr().out.lower()

    def test_nonexistent_cache_dir(
        self, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        monkeypatch.setattr("dagnam.data.cache.DEFAULT_CACHE_DIR", tmp_path / "nope")
        monkeypatch.setattr("sys.argv", ["dagnam", "cache", "list"])
        main()
        assert "empty" in capsys.readouterr().out.lower()

    def test_lists_cached_dataset(
        self, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        cache = tmp_path / "datasets"
        ds_dir = cache / "ds-abc"
        ds_dir.mkdir(parents=True)
        (ds_dir / "meta.json").write_text(json.dumps({"name": "Test DS"}))
        (ds_dir / "data.csv").write_text("a,b\n1,2\n")

        monkeypatch.setattr("dagnam.data.cache.DEFAULT_CACHE_DIR", cache)
        monkeypatch.setattr("sys.argv", ["dagnam", "cache", "list"])
        main()
        out = capsys.readouterr().out
        assert "ds-abc" in out
        assert "Test DS" in out


class TestCacheClear:
    def test_empty_cache(
        self, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        monkeypatch.setattr("dagnam.data.cache.DEFAULT_CACHE_DIR", tmp_path / "nope")
        monkeypatch.setattr("sys.argv", ["dagnam", "cache", "clear"])
        main()
        assert "already empty" in capsys.readouterr().out.lower()

    def test_clears_cache(
        self, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        cache = tmp_path / "datasets"
        ds_dir = cache / "ds-abc"
        ds_dir.mkdir(parents=True)
        (ds_dir / "data.csv").write_text("a,b\n1,2\n")

        monkeypatch.setattr("dagnam.data.cache.DEFAULT_CACHE_DIR", cache)
        monkeypatch.setattr("sys.argv", ["dagnam", "cache", "clear"])
        main()
        assert not cache.exists()
        assert "freed" in capsys.readouterr().out.lower()


class TestVersionFlag:
    def test_long_flag(self, monkeypatch: PytestMonkeyPatch, capsys: StrCapture) -> None:
        monkeypatch.setattr("sys.argv", ["dagnam", "--version"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 0
        out = capsys.readouterr().out
        assert format_ascii_art() in out
        assert f"dagnam {resolve_version()}" in out  # version string present

    def test_short_flag(self, monkeypatch: PytestMonkeyPatch, capsys: StrCapture) -> None:
        monkeypatch.setattr("sys.argv", ["dagnam", "-v"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 0
        out = capsys.readouterr().out
        assert format_ascii_art() in out
        assert f"dagnam {resolve_version()}" in out  # version string present


class TestBuildParser:
    def test_parser_has_subcommands(self) -> None:
        parser = build_parser()
        # Smoke test: parsing known commands shouldn't raise
        args = parser.parse_args(["cache", "clear"])
        assert args.command == "cache"
        assert args.cache_command == "clear"

    def test_dataset_download_requires_id(self) -> None:
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["dataset", "download"])


def test_keys_command_is_gone(capsys: StrCapture) -> None:
    """Key management lives in the web app: its routes accept only a browser session."""
    with mock.patch("sys.argv", ["dagnam", "keys", "--help"]), pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "unknown command 'keys'" in capsys.readouterr().err


def test_account_command_is_gone(capsys: StrCapture) -> None:
    """Settings, security and data routes accept only a browser session: use the web app."""
    with mock.patch("sys.argv", ["dagnam", "account", "--help"]), pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "unknown command 'account'" in capsys.readouterr().err


class _Terminal(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


class TestUpdateNotice:
    """The line comes last, on a terminal's stderr, and changes nothing else."""

    def _usage(
        self,
        monkeypatch: PytestMonkeyPatch,
        capsys: StrCapture,
        headers: dict[str, str],
        status: int = 200,
        *,
        stderr_open: bool = True,
    ) -> tuple[int, str, str]:
        monkeypatch.setenv("DAGNAM_API_KEY", "made-up-key")
        monkeypatch.setenv("DAGNAM_API_URL", "https://api.test")
        stderr = _Terminal()
        # Python leaves ``sys.stderr`` as ``None`` when descriptor 2 is closed (``2>&-``).
        monkeypatch.setattr("sys.stderr", stderr if stderr_open else None)
        with (
            mock.patch.object(update_notice, "_latest", None),
            mock.patch.object(update_notice, "installed_version", return_value="1.2.0"),
            requests_mock.Mocker() as server,
        ):
            server.get(
                re.compile("https://api.test/"), json={}, headers=headers, status_code=status
            )
            code = main(["usage", "--json"])
        return code, capsys.readouterr().out, stderr.getvalue()

    def test_nothing_is_printed_to_stdout_ever(
        self, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        plain = self._usage(monkeypatch, capsys, {})
        noticed = self._usage(monkeypatch, capsys, {HEADER: "1.3.0"})
        assert noticed[:2] == plain[:2]
        assert plain[2] == ""
        assert noticed[2].startswith("A newer dagnam is available: 1.3.0 (installed: 1.2.0).")
        assert noticed[2].count("\n") == 1

    def test_the_exit_code_is_unchanged_by_the_notice(
        self, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        code, _, err = self._usage(monkeypatch, capsys, {HEADER: "1.3.0"}, status=403)
        assert code == 1
        assert err.rstrip("\n").splitlines()[-1].startswith("A newer dagnam is available")

    def test_no_stderr_leaves_the_command_as_it_was(
        self, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        plain = self._usage(monkeypatch, capsys, {}, stderr_open=False)
        noticed = self._usage(monkeypatch, capsys, {HEADER: "1.3.0"}, stderr_open=False)
        assert noticed == plain
        assert noticed[0] == 0

    def test_a_command_that_exits_by_itself_still_says_it(
        self, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
    ) -> None:
        def leave(_args: object) -> None:
            update_notice.note({HEADER: "1.3.0"})
            sys.exit(3)

        monkeypatch.setattr("dagnam.cli.account.cmd_usage", leave)
        with pytest.raises(SystemExit) as left:
            self._usage(monkeypatch, capsys, {})
        assert left.value.code == 3
        assert isinstance(sys.stderr, _Terminal)
        assert sys.stderr.getvalue().startswith("A newer dagnam is available: 1.3.0 ")
