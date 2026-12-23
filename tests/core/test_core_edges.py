"""Small branches of the shared core: retries, odd input and best-effort reads."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from dagnam._core import config, credential_store
from dagnam._core.exceptions import ResponseError, TrainingJobNotFoundError
from dagnam._core.metrics_uploader import run_upload_loop
from dagnam._core.run_wire import signed_parts
from dagnam._core.sse import parse_raw_event
from dagnam.data.cache import get_cache_dir, verify_cached

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch


def test_a_part_without_a_url_is_refused() -> None:
    with pytest.raises(ResponseError, match="exactly one of a PUT or parts"):
        signed_parts({"parts": [{"part_number": 1}]})


def test_an_event_whose_data_is_a_bare_number_stays_text() -> None:
    assert parse_raw_event(SimpleNamespace(event="x", data="3")).data == "3"


def test_a_replace_windows_keeps_refusing_is_raised_after_five_tries(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / ".dagnam")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    replace = mock.Mock(side_effect=PermissionError("open elsewhere"))
    monkeypatch.setattr("os.replace", replace)
    with pytest.raises(PermissionError):
        config.atomic_write(tmp_path / ".dagnam" / "c.json", "{}")
    assert replace.call_count == 5
    assert list((tmp_path / ".dagnam").iterdir()) == []


@pytest.mark.parametrize("failures", [1, 6])
def test_the_windows_lock_asks_six_times(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, failures: int
) -> None:
    calls: list[int] = []

    def locking(_fd: int, mode: int, _size: int) -> None:
        calls.append(mode)
        if mode == 1 and calls.count(1) <= failures:
            raise OSError("busy")

    api = SimpleNamespace(locking=locking, LK_LOCK=1, LK_UNLCK=0)
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / ".dagnam")
    monkeypatch.setattr(credential_store, "windows", True)
    monkeypatch.setattr(credential_store, "import_module", lambda _name: api)
    if failures == 6:
        with pytest.raises(OSError, match="busy"), credential_store.lock():
            pass
        assert calls == [1] * 6
    else:
        with credential_store.lock():
            pass
        assert calls == [1, 1, 0]


def test_a_cache_without_its_record_is_not_a_hit(tmp_path: Path) -> None:
    folder = get_cache_dir("d", tmp_path)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".checksum").write_text("abc", encoding="utf-8")
    (folder / "metadata.json").write_text("{}", encoding="utf-8")
    assert verify_cached("d", "abc", base_dir=tmp_path) is False


def test_a_run_that_takes_no_heartbeat_is_not_asked_again(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setattr("dagnam._core.metrics_uploader.HEARTBEAT_SECONDS", 0.0)
    monkeypatch.setattr("dagnam._core.metrics_uploader.time.sleep", lambda _s: None)
    sink = mock.Mock()
    sink.send.side_effect = TrainingJobNotFoundError("run")
    turns = iter([True, True, False])
    run_upload_loop(
        path=tmp_path / "m.jsonl", job_id="run", sink=sink, should_continue=lambda: next(turns)
    )
    assert sink.send.call_count == 1
