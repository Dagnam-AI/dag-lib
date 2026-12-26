"""``attach``: what happens to the command, the heartbeats and the run's ending."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import override
from unittest import mock

import pytest

from dagnam._core.exceptions import AuthError
from dagnam.training_attach import run_training_attach

Events = list[dict[str, object]]


class _Process:
    """A command that stays running for ``polls`` polls, then exits with ``code``."""

    def __init__(self, *, code: int = 0, polls: int = 1, on_poll: Callable[[], object]) -> None:
        self.code = code
        self.polls = polls
        self.on_poll = on_poll
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        if self.polls == 0:
            return self.code
        self.polls -= 1
        self.on_poll()
        return None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float | None = None) -> int:
        return self.code


class _Client:
    def __init__(self, refusal: Exception | None = None) -> None:
        self.refusal = refusal
        self.batches: list[Events] = []
        self.endings: list[str] = []
        self.exit_codes: list[int] = []

    def upload_training_events(self, _job_id: str, events: Events) -> None:
        self.batches.append(list(events))
        if self.refusal is not None:
            raise self.refusal

    def end_run(self, _job_id: str, *, status: str, exit_code: int = 1) -> None:
        self.endings.append(status)
        self.exit_codes.append(exit_code)


def _metric_writer(path: Path) -> Callable[[], object]:
    return lambda: path.write_text(json.dumps({"type": "metric", "step": 1}) + "\n")


def _interrupt(path: Path) -> Callable[[], object]:
    def poll() -> None:
        _metric_writer(path)()
        raise KeyboardInterrupt

    return poll


def _attach(path: Path, monkeypatch: pytest.MonkeyPatch, process: object, client: object) -> int:
    monkeypatch.setattr("subprocess.Popen", lambda _command, env: process)
    return run_training_attach(
        job_id="job-1",
        metrics_path=path,
        command=["python", "train.py"],
        client=client,
        poll_interval=0,
        retry_initial_interval=0,
    )


def test_a_reporting_error_leaves_the_command_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "events.jsonl"
    process = _Process(code=3, polls=5, on_poll=_metric_writer(path))
    client = _Client(AuthError("invalid or expired API key"))

    assert _attach(path, monkeypatch, process, client) == 3

    assert len(client.batches) == 1, "a terminal auth error must not be retried"
    assert not process.terminated
    assert "reporting stopped" in capsys.readouterr().err


def test_a_run_stays_alive_after_reporting_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "events.jsonl"

    class Slow(_Process):
        waits = 0

        @override
        def wait(self, timeout: float | None = None) -> int:
            self.waits += 1
            if self.waits < 3:
                raise subprocess.TimeoutExpired(cmd="train", timeout=timeout or 0)
            return 0

    client = _Client(AuthError("bad batch"))
    assert _attach(path, monkeypatch, Slow(polls=1, on_poll=_metric_writer(path)), client) == 0
    # Two while the command runs, and the one before the ending.
    assert client.batches[1:] == [[{"type": "heartbeat"}]] * 3


@pytest.mark.parametrize(("code", "status"), [(0, "completed"), (7, "failed")])
def test_a_local_run_is_ended_by_the_commands_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, status: str
) -> None:
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    path = tmp_path / "events.jsonl"
    client = _Client()
    process = _Process(code=code, on_poll=_metric_writer(path))

    assert _attach(path, monkeypatch, process, client) == code
    assert client.endings == [status]
    assert client.exit_codes == ([code] if code else [1])  # not sent when it succeeded


def test_inside_the_job_the_platform_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-1")
    path = tmp_path / "events.jsonl"
    client = _Client()

    assert _attach(path, monkeypatch, _Process(on_poll=_metric_writer(path)), client) == 0
    assert client.endings == []


def test_a_quiet_command_sends_a_heartbeat_every_minute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]

    def sleep(_seconds: float) -> None:
        clock[0] += 30

    monkeypatch.setattr(
        "dagnam._core.metrics_uploader.time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep),
    )
    client = _Client()
    process = _Process(polls=5, on_poll=lambda: None)

    assert _attach(tmp_path / "events.jsonl", monkeypatch, process, client) == 0
    # Five polls 30 s apart: a heartbeat at 60 s and at 120 s, and one before the ending.
    assert [[e["type"] for e in batch] for batch in client.batches] == [["heartbeat"]] * 3


def test_ctrl_c_kills_a_command_that_ignores_terminate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "events.jsonl"

    class Stubborn(_Process):
        @override
        def wait(self, timeout: float | None = None) -> int:
            if timeout is not None and not self.killed:
                raise subprocess.TimeoutExpired(cmd="train", timeout=timeout)
            return 0

    process = Stubborn(on_poll=_interrupt(path))
    assert _attach(path, monkeypatch, process, _Client()) == 130
    assert process.terminated
    assert process.killed


@pytest.mark.parametrize("has_wait", [True, False])
def test_ctrl_c_kills_the_windows_process_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_wait: bool
) -> None:
    path = tmp_path / "events.jsonl"
    process = SimpleNamespace(pid=1234, poll=_interrupt(path))
    if has_wait:
        process.wait = lambda: 0
    taskkill = mock.Mock()
    monkeypatch.setattr("dagnam.training_attach.sys.platform", "win32")
    monkeypatch.setattr("dagnam.training_attach.subprocess.run", taskkill)

    assert _attach(path, monkeypatch, process, _Client()) == 130
    taskkill.assert_called_once_with(
        ["taskkill", "/F", "/T", "/PID", "1234"], capture_output=True, check=False
    )


@pytest.mark.parametrize(("replay", "steps"), [(False, [2]), (True, [1, 2])])
def test_what_the_command_writes_before_the_first_read_is_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replay: bool, steps: list[int]
) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(
        '{"type": "metric", "step": 1, "epoch": 1, "metrics": {"loss": 1}}\n', encoding="utf-8"
    )

    def popen(_command: list[str], env: dict[str, str]) -> _Process:
        with path.open("a", encoding="utf-8") as sink:
            sink.write('{"type": "metric", "step": 2, "epoch": 1, "metrics": {"loss": 1}}\n')
        return _Process(polls=0, on_poll=lambda: None)

    monkeypatch.setattr("subprocess.Popen", popen)
    client = _Client()
    run_training_attach(
        job_id="job-1",
        metrics_path=path,
        command=["python", "train.py"],
        replay=replay,
        client=client,
        poll_interval=0,
        retry_initial_interval=0,
    )
    sent = [event for batch in client.batches for event in batch]
    assert [event["step"] for event in sent if event["type"] != "heartbeat"] == steps


def test_a_command_whose_wait_takes_no_timeout_is_still_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "events.jsonl"
    process = _Process(polls=2, on_poll=_interrupt(path))
    waits: list[int] = []

    def wait_without_timeout() -> int:
        waits.append(0)
        return 0

    monkeypatch.setattr(process, "wait", wait_without_timeout)
    assert _attach(path, monkeypatch, process, _Client()) == 130
    assert (process.terminated, waits) == (True, [0])
