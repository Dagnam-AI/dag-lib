"""A script that streams its own run and dies on an exception does not end it as completed."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

# A real interpreter: only it shows what runs, and in which order, when a script dies.
_SCRIPT = """
import types

import dagnam.training as training


def stream(*_args):
    thread = types.SimpleNamespace(join=lambda **_kwargs: None, is_alive=lambda: True)
    training._uploader_thread = thread
    training._register_finalize()


training._online_context = lambda: True
training._start_uploader = stream
training.init(project_id="proj_1")
"""

# A script that prints an error it caught through the hook, and goes on.
_HANDED = """
import sys

try:
    raise OSError("retried")
except OSError:
    sys.excepthook(*sys.exc_info())
"""


@pytest.mark.parametrize(
    ("ending", "last"),
    [
        ("pass", "complete"),
        ("raise ValueError('while loading data')", "failed"),
        ("raise KeyboardInterrupt", "failed"),
        ("raise SystemExit(0)", "complete"),
        (_HANDED, "complete"),
    ],
    ids=["clean", "crashed", "interrupted", "left", "hook-called-by-hand"],
)
def test_the_exit_handler_writes_how_the_script_ended(
    ending: str, last: str, tmp_path: Path
) -> None:
    path = tmp_path / "metrics.jsonl"
    env = {name: value for name, value in os.environ.items() if not name.startswith("DAGNAM_")}
    env["DAGNAM_METRICS_PATH"] = str(path)

    done = subprocess.run(  # noqa: S603 -- this interpreter, a script written above
        [sys.executable, "-c", f"{_SCRIPT}{ending}\n"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["type"] for line in lines] == [last], done.stderr
    if "ValueError" in ending:
        assert "ValueError: while loading data" in done.stderr  # still printed
