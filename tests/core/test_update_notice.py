"""The one line that says a newer version exists: who sees it, and how rarely."""

from __future__ import annotations

from collections.abc import Iterator
import io
from pathlib import Path
from unittest import mock

import pytest
import requests_mock as rm_module
from tests.typing_helpers import StrCapture
from typing_extensions import override

from dagnam._core import update_notice
from dagnam._core.client import DagnamClient

NOW = 1_000_000.0
NEWER = {update_notice.HEADER: "1.3.0"}
LINE = (
    "A newer dagnam is available: 1.3.0 (installed: 1.2.0). "
    "Upgrade with: pip install --upgrade dagnam\n"
)


class Terminal(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def installed() -> Iterator[mock.MagicMock]:
    """A process that has heard nothing yet, on a made-up installed version."""
    with (
        mock.patch.object(update_notice, "_latest", None),
        mock.patch.object(update_notice, "installed_version", return_value="1.2.0") as version,
    ):
        yield version


def _emit(stamp: Path, stream: io.StringIO | None = None, now: float = NOW) -> str:
    stream = Terminal() if stream is None else stream
    wrote = update_notice.emit(stream, now=now, stamp=stamp)
    assert wrote == bool(stream.getvalue())
    return stream.getvalue()


def test_an_older_installed_version_gets_one_line_on_stderr(tmp_path: Path) -> None:
    update_notice.note(NEWER)
    stamp = tmp_path / "update-notice"
    assert _emit(stamp) == LINE
    assert stamp.exists()


def test_the_highest_version_seen_is_remembered() -> None:
    for latest in ("1.3.0", "1.10.0", "1.4.0"):
        update_notice.note({update_notice.HEADER: latest})
    assert "available: 1.10.0 " in (update_notice.line("1.2.0") or "")


@pytest.mark.parametrize(
    "value",
    ["latest", "0.1", "<script>", "1.3.0\x1b[2J", "1.3.0rc1", "9" * 4096, "1.1.9", "1.2.0", ""],
)
def test_a_malformed_or_lower_header_is_ignored(tmp_path: Path, value: str) -> None:
    update_notice.note({update_notice.HEADER: value})
    assert _emit(tmp_path / "stamp") == ""
    assert not (tmp_path / "stamp").exists()


def test_no_header_says_nothing() -> None:
    update_notice.note({})
    assert update_notice.line("1.2.0") is None


@pytest.mark.parametrize(
    ("installed_as", "is_older"),
    [
        ("1.3.0rc1", True),
        ("1.3.0.dev1", True),
        ("1.3.0a2", True),
        ("1.3.0b1", True),
        ("1.3.0", False),
        ("1.3.0.post1", False),
        ("1.3.0+local", False),
        ("1.4.0rc1", False),
        ("unknown", False),
    ],
)
def test_a_release_candidate_is_older_than_its_release(installed_as: str, is_older: bool) -> None:
    update_notice.note(NEWER)
    assert (update_notice.line(installed_as) is not None) is is_older


def test_not_a_terminal_prints_nothing(tmp_path: Path) -> None:
    update_notice.note(NEWER)
    assert _emit(tmp_path / "stamp", io.StringIO()) == ""
    assert not (tmp_path / "stamp").exists()


def test_the_opt_out_prints_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    update_notice.note(NEWER)
    monkeypatch.setenv(update_notice.OPT_OUT, "1")
    assert _emit(tmp_path / "stamp") == ""


def test_a_second_command_within_a_day_prints_nothing(tmp_path: Path) -> None:
    update_notice.note(NEWER)
    stamp = tmp_path / "stamp"
    assert _emit(stamp) == LINE
    assert _emit(stamp, now=NOW + 86_399) == ""
    assert _emit(stamp, now=NOW + 86_400) == LINE


def test_a_stamp_from_the_future_does_not_silence_the_notice(tmp_path: Path) -> None:
    update_notice.note(NEWER)
    stamp = tmp_path / "stamp"
    assert _emit(stamp, now=NOW + 1_000_000) == LINE
    assert _emit(stamp) == LINE


def test_an_unwritable_stamp_never_fails_the_command(tmp_path: Path) -> None:
    update_notice.note(NEWER)
    stamp = tmp_path / "missing" / "stamp"  # nothing makes this folder, so it is never written
    assert _emit(stamp) == LINE
    assert _emit(stamp) == LINE


@pytest.mark.parametrize("error", [BrokenPipeError(), ValueError("closed file")])
def test_a_broken_stderr_never_fails_the_command(tmp_path: Path, error: Exception) -> None:
    update_notice.note(NEWER)
    stream = Terminal()
    with mock.patch.object(stream, "write", side_effect=error):
        assert _emit(tmp_path / "stamp", stream) == ""
    assert not (tmp_path / "stamp").exists()


def test_importing_and_calling_the_package_prints_nothing(
    capsys: StrCapture, isolated_home: Path
) -> None:
    with rm_module.Mocker() as server:
        server.get("https://api.test/v2/entitlements/me", json={}, headers=NEWER)
        DagnamClient("https://api.test", "k").get_entitlements()
    assert update_notice.line("1.2.0") is not None  # it was heard
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")
    assert not list(isolated_home.rglob("update-notice"))


def test_no_stderr_at_all_writes_nowhere(tmp_path: Path, capsys: StrCapture) -> None:
    update_notice.note(NEWER)
    assert update_notice.emit(None, now=NOW, stamp=tmp_path / "stamp") is False
    assert capsys.readouterr().out == ""


def test_a_settings_folder_that_is_refused_gets_no_stamp(tmp_path: Path) -> None:
    update_notice.note(NEWER)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(elsewhere, target_is_directory=True)
    with mock.patch("dagnam._core.config.CONFIG_DIR", linked):
        assert _emit(linked / "stamp") == LINE
    assert not list(elsewhere.iterdir())
