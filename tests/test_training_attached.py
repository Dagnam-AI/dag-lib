"""A command run by ``training attach`` is reported once, by the attach process, to its job."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import json
from pathlib import Path

import pytest

from dagnam._core.exceptions import APIError, AuthError
from dagnam.training_attach import run_training_attach


class _Done:
    """A command that has already exited."""

    def poll(self) -> int:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0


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


@pytest.mark.parametrize(
    ("refusal", "said"),
    [
        (APIError(409, "This job takes no run token or report."), False),
        (AuthError("invalid or expired API key"), True),
    ],
    ids=["already-ended", "not-recorded"],
)
def test_an_ending_is_reported_missing_only_when_it_is(
    refusal: Exception,
    said: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda _command, env: _Done())

    assert _attach(tmp_path / "events.jsonl", _Client(refusal)) == 0

    assert ("ending was not recorded" in capsys.readouterr().err) is said


@pytest.mark.parametrize("failed", [False, True], ids=["completed", "failed"])
def test_an_attached_script_opens_no_run_and_still_writes_its_ending(
    failed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(path))
    monkeypatch.setenv("DAGNAM_ATTACH_JOB_ID", "job-1")
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    import dagnam.training as training

    importlib.reload(training)
    training._reset()
    started: list[object] = []
    at_exit: list[Callable[[], object]] = []
    monkeypatch.setattr(training, "_online_context", lambda: True)
    monkeypatch.setattr(training, "_start_uploader", lambda *args: started.append(args))
    monkeypatch.setattr("atexit.register", at_exit.append)

    training.init(project_id="proj_1")
    if failed:
        training.report_error("runtime", "it broke")
    for run in at_exit[::-1]:
        run()

    assert started == []
    last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert last["type"] == ("failed" if failed else "complete")
    training._reset()
