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
        (_ENDED, 0, ""),
        (_ENDED, 3, "had already ended, so exit code 3 was not recorded"),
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
    """Ends a run as the platform does: on its first ending, and refuses every later one."""

    def __init__(self) -> None:
        super().__init__()
        self.status: str | None = None
        self.sent: list[dict[str, object]] = []

    @override
    def upload_training_events(self, _job_id: str, events: list[dict[str, object]]) -> None:
        self.sent += events
        endings = {"complete": "completed", "failed": "failed"}
        for event in events:
            self.status = self.status or endings.get(str(event["type"]))

    @override
    def end_run(self, _job_id: str, *, status: str, exit_code: int = 1) -> None:
        if self.status is not None:
            raise _ENDED
        self.status = status


@pytest.mark.parametrize(
    ("code", "reported", "status"),
    [(0, False, "completed"), (1, False, "failed"), (1, True, "failed")],
    ids=["success", "died-without-a-report", "reported-failure"],
)
def test_an_attached_script_ends_its_run_as_it_exited(
    code: int,
    reported: bool,
    status: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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

    def script(_command: list[str], env: dict[str, str]) -> _Done:
        monkeypatch.setenv("DAGNAM_METRICS_PATH", env["DAGNAM_METRICS_PATH"])
        monkeypatch.setenv("DAGNAM_ATTACH_JOB_ID", env["DAGNAM_ATTACH_JOB_ID"])
        training._reset()
        training.init(project_id="proj_1")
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
    assert [event["type"] for event in server.sent] == (
        ["log", "error", "failed"] if reported else ["log"]
    )
    training._reset()
