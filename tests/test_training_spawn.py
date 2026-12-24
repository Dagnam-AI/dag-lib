"""A multiprocessing child that imports the training script again registers and reports nothing."""

from __future__ import annotations

import importlib
import multiprocessing
import subprocess
import sys

# What a generated script does at module level. A DataLoader worker on macOS or Windows is a
# spawned child: it imports the script again, where ``parent_process()`` is still ``None``.
_SCRIPT = """
import multiprocessing
import sys

import dagnam.training as training


def _uploader(*args):
    with open("registered", "a", encoding="utf-8") as mark:
        mark.write("run\\n")


training._online_context = lambda: True
training._start_uploader = _uploader
training.init(project_id="proj_1")
training.report_log(level="INFO", message="initialized")

if __name__ == "__main__":
    worker = multiprocessing.get_context("spawn").Process(target=print)
    worker.start()
    worker.join()
    sys.exit(worker.exitcode)
"""


def test_a_spawned_worker_registers_and_reports_nothing(tmp_path, monkeypatch):
    script = tmp_path / "train.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(tmp_path / "metrics.jsonl"))
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)

    subprocess.run(  # noqa: S603 - fixed interpreter + literal script, no untrusted input
        [sys.executable, str(script)], cwd=tmp_path, check=True, timeout=60
    )

    assert (tmp_path / "registered").read_text(encoding="utf-8") == "run\n"
    metrics = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8")
    assert metrics.count("initialized") == 1


def test_no_uploader_and_no_event_while_the_script_is_imported_again(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(path))
    import dagnam.training as training

    importlib.reload(training)
    training._reset()
    started: list[object] = []
    monkeypatch.setattr(training, "_online_context", lambda: True)
    monkeypatch.setattr(training, "_start_uploader", lambda *args: started.append(args))
    # What CPython sets on a child while it imports the parent's main module again.
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)

    training.init(project_id="proj_1")
    training.report_log(level="INFO", message="initialized")

    assert started == []
    assert not path.exists() or path.read_text(encoding="utf-8") == ""
    training._reset()
