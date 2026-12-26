"""A command run by ``training attach`` is reported once, by the attach process, to its job."""

from __future__ import annotations

from collections.abc import Callable
import importlib
from pathlib import Path
from typing import override

import pytest

from dagnam._core.exceptions import APIError, AuthError
from dagnam.training_attach import run_training_attach


class _Done:
    """A command that has already exited."""

    def __init__(self, code: int = 0) -> None:
        self.code = code

    def poll(self) -> int:
        return self.code

    def wait(self, timeout: float | None = None) -> int:
        return self.code


class _Client:
    def __init__(self, refusal: Exception | None = None) -> None:
        self.refusal = refusal

    def upload_training_events(self, _job_id: str, events: list[dict[str, object]]) -> None:
        pass

    def end_run(self, _job_id: str, *, status: str, exit_code: int = 1) -> None:
        if self.refusal is not None:
            raise self.refusal


def _attach(path: Path, client: _Client) -> int:
    return run_training_attach(
        job_id="job-1",
        metrics_path=path,
        command=["python", "train.py"],
        client=client,
        poll_interval=0,
        retry_initial_interval=0,
    )


def test_the_command_is_told_which_job_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    seen: dict[str, str] = {}

    def popen(_command: list[str], env: dict[str, str]) -> _Done:
        seen.update(env)
        return _Done()

    monkeypatch.setattr("subprocess.Popen", popen)

    assert _attach(tmp_path / "events.jsonl", _Client()) == 0

    assert seen["DAGNAM_ATTACH_JOB_ID"] == "job-1"


_ENDED = APIError(409, "This job takes no run token or report.")


@pytest.mark.parametrize(
    ("refusal", "code", "said"),
    [
        (_ENDED, 0, "the run is already marked as ended (exit code 0)"),
        (_ENDED, 3, "the run is already marked as ended (exit code 3)"),
        (AuthError("invalid or expired API key"), 0, "ending was not recorded"),
        (AuthError("invalid or expired API key"), 3, "ending was not recorded"),
    ],
    ids=["already-ended", "already-ended-failing", "not-recorded", "not-recorded-failing"],
)
def test_an_ending_is_reported_missing_only_when_it_is(
    refusal: Exception,
    code: int,
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda _command, env: _Done(code))

    assert _attach(tmp_path / "events.jsonl", _Client(refusal)) == code

    err = capsys.readouterr().err
    assert said in err if said else not err


class _Server(_Client):
    """A local run as the platform keeps it: pending until a report arrives, ended once."""

    def __init__(self) -> None:
        super().__init__()
        self.started = False
        self.status: str | None = None
        self.sent: list[dict[str, object]] = []

    @override
    def upload_training_events(self, _job_id: str, events: list[dict[str, object]]) -> None:
        if self.status is not None:
            raise _ENDED
        self.started = True
        self.sent += events
        endings = {"complete": "completed", "failed": "failed"}
        for event in events:
            self.status = self.status or endings.get(str(event["type"]))

    @override
    def end_run(self, _job_id: str, *, status: str, exit_code: int = 1) -> None:
        if self.status is not None or (status == "completed" and not self.started):
            raise _ENDED
        self.status = status


@pytest.mark.parametrize(
    ("code", "logged", "reported", "status", "types", "said"),
    [
        (0, True, False, "completed", ["log", "heartbeat"], ""),
        (0, False, False, "completed", ["heartbeat"], ""),
        (1, True, False, "failed", ["log"], ""),
        (1, False, False, "failed", [], ""),
        (1, True, True, "failed", ["log", "error", "failed"], "ended (exit code 1)"),
        (0, True, True, "failed", ["log", "error", "failed"], "ended (exit code 0)"),
    ],
    ids=[
        "success",
        "success-without-a-report",
        "died-without-a-report",
        "died-before-any-report",
        "reported-failure",
        "reported-failure-then-success",
    ],
)
def test_an_attached_script_ends_its_run_as_it_exited(
    code: int,
    logged: bool,
    reported: bool,
    status: str,
    types: list[str],
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "metrics.jsonl"
    for name in ("DAGNAM_INTERNAL", "DAGNAM_JOB_ID", "DAGNAM_ATTACH_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    import dagnam.training as training

    importlib.reload(training)
    started: list[object] = []
    at_exit: list[Callable[[], object]] = []
    monkeypatch.setattr(training, "_online_context", lambda: True)
    monkeypatch.setattr(training, "_start_uploader", lambda *args: started.append(args))
    monkeypatch.setattr("atexit.register", at_exit.append)
    monkeypatch.setattr("sys.excepthook", lambda *_args: None)

    def script(_command: list[str], env: dict[str, str]) -> _Done:
        monkeypatch.setenv("DAGNAM_METRICS_PATH", env["DAGNAM_METRICS_PATH"])
        monkeypatch.setenv("DAGNAM_ATTACH_JOB_ID", env["DAGNAM_ATTACH_JOB_ID"])
        training._reset()
        training.init(project_id="proj_1")
        if logged:
            training.report_log("info", "loading data")
        if reported:
            training.report_error("runtime", "it broke")
        for run in at_exit[::-1]:  # the interpreter leaving, cleanly or on a traceback
            run()
        return _Done(code)

    monkeypatch.setattr("subprocess.Popen", script)
    server = _Server()

    assert _attach(path, server) == code

    assert server.status == status
    assert started == []
    assert [event["type"] for event in server.sent] == types
    err = capsys.readouterr().err
    assert said in err if said else not err
    training._reset()


_BUSY = APIError(503, "busy")


class _Flaky(_Server):
    """A server whose next calls fail: each entry refuses one, before or after acting on it."""

    def __init__(self, *, sends: list[Exception] | None = None, ends: list[Exception] | None = None,
                 lost: list[Exception] | None = None) -> None:  # fmt: skip
        super().__init__()
        self.started = True
        self.sends, self.ends, self.lost = sends or [], ends or [], lost or []
        self.calls = 0

    @override
    def upload_training_events(self, _job_id: str, events: list[dict[str, object]]) -> None:
        if self.sends:
            raise self.sends.pop(0)
        super().upload_training_events(_job_id, events)

    @override
    def end_run(self, _job_id: str, *, status: str, exit_code: int = 1) -> None:
        self.calls += 1
        if self.ends:
            raise self.ends.pop(0)
        super().end_run(_job_id, status=status, exit_code=exit_code)
        if self.lost:
            raise self.lost.pop(0)


_REFUSED = APIError(422, "no")


@pytest.mark.parametrize(
    ("server", "code", "status", "calls", "said"),
    [
        (_Flaky(ends=[_BUSY, APIError(429, "slow down")]), 0, "completed", 3, ""),
        (_Flaky(ends=[APIError(0, "timed out")]), 1, "failed", 2, ""),
        (_Flaky(sends=[_BUSY]), 0, "completed", 1, ""),
        (_Flaky(ends=[_BUSY, _BUSY, _BUSY]), 0, None, 3, "ending was not recorded (API error 503"),
        (_Flaky(ends=[_REFUSED]), 0, None, 1, "ending was not recorded (API error 422"),
        (_Flaky(sends=[_REFUSED]), 0, None, 0, "ending was not recorded (API error 422"),
        (_Flaky(lost=[_BUSY]), 0, "completed", 1, "ended (exit code 0)"),
        (_Flaky(lost=[_BUSY]), 1, "failed", 2, "ended (exit code 1)"),
    ],
    ids=[
        "busy-then-taken",
        "timed-out-then-taken",
        "heartbeat-busy",
        "busy-every-time",
        "refused",
        "heartbeat-refused",
        "answer-lost",
        "answer-lost-failing",
    ],
)
def test_an_ending_is_tried_again_only_after_a_passing_failure(
    server: _Flaky,
    code: int,
    status: str | None,
    calls: int,
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda _command, env: _Done(code))

    assert _attach(tmp_path / "events.jsonl", server) == code

    assert (server.status, server.calls) == (status, calls)
    err = capsys.readouterr().err
    assert said in err if said else not err
