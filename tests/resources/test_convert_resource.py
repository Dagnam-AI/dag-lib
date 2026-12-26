"""Checkpoint conversion, the calling side. The reading process is a stand-in."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tomllib
from typing import TYPE_CHECKING, Any
import warnings

import pytest

from dagnam.resources.convert import TORCH_FLOOR, convert_checkpoint, convert_to_safetensors

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch


class FakeWorker:
    """What the reading process answers, and how it was started."""

    def __init__(self) -> None:
        self.reply: object = {"tensors": 2, "wrapper": None, "dropped": None}
        self.stdout: bytes | None = None
        self.returncode = 0
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append((command, kwargs))
        (Path(kwargs["cwd"]) / "out.safetensors").write_bytes(b"safe")
        stdout = self.stdout
        if stdout is None:
            stdout = b"noise\n" + json.dumps(self.reply).encode() + b"\n"
        return subprocess.CompletedProcess(command, self.returncode, stdout)


@pytest.fixture
def worker(monkeypatch: PytestMonkeyPatch) -> FakeWorker:
    fake = FakeWorker()
    monkeypatch.setattr("subprocess.run", fake.run)
    return fake


def _checkpoint(tmp_path: Path, name: str = "model.pt") -> Path:
    path = tmp_path / name
    path.write_bytes(b"PK\x03\x04checkpoint")
    return path


@pytest.mark.parametrize("name", ["model.pt", "model.pth", "model.bin", "model.CKPT"])
def test_converts_in_a_new_process_and_moves_the_output(
    tmp_path: Path, worker: FakeWorker, name: str
) -> None:
    source = _checkpoint(tmp_path, name)

    destination, tensors = convert_checkpoint(source)

    assert (destination, tensors) == (source.with_suffix(".safetensors"), 2)
    assert destination.read_bytes() == b"safe"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([name, destination.name])
    command, options = worker.calls[0]
    assert command[:2] == [sys.executable, "-I"]
    assert Path(command[2]).name == "_convert_worker.py"
    assert str(source) not in " ".join(command)
    assert options["stdin"].name == str(source)
    assert options["cwd"] != str(tmp_path)


def test_the_process_gets_an_allow_listed_environment_and_absolute_paths(
    tmp_path: Path, worker: FakeWorker, monkeypatch: PytestMonkeyPatch
) -> None:
    for name in list(os.environ):
        monkeypatch.delenv(name)
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("TMPDIR", "/scratch")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("DAGNAM_API_KEY", "sk_not_for_the_child")
    monkeypatch.setattr(sys, "path", ["", ".", "relative", tmp_path])

    convert_to_safetensors(_checkpoint(tmp_path))

    command, options = worker.calls[0]
    assert options["env"] == {"PATH": "/bin", "TMPDIR": "/scratch", "OMP_NUM_THREADS": "1"}
    assert json.loads(command[3]) == [str(tmp_path)]


def test_dropped_entries_are_warned_about(tmp_path: Path, worker: FakeWorker) -> None:
    worker.reply = {"tensors": 1, "wrapper": "model", "dropped": "'epo\x1bch'"}

    with pytest.warns(UserWarning, match="only 'model' is converted: 'epoch'"):
        convert_to_safetensors(_checkpoint(tmp_path))


def test_nothing_dropped_warns_about_nothing(tmp_path: Path, worker: FakeWorker) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        convert_to_safetensors(_checkpoint(tmp_path))


@pytest.mark.parametrize(
    ("kind", "error", "start"),
    [
        ("ValueError", ValueError, "model.pt: nope"),
        ("MemoryError", MemoryError, "model.pt: nope"),
        ("ImportError", ImportError, "nope"),
    ],
)
def test_what_the_process_reports_is_raised(
    tmp_path: Path, worker: FakeWorker, kind: str, error: type[Exception], start: str
) -> None:
    worker.reply = {"error": kind, "message": "no\x1bpe"}

    with pytest.raises(error, match=f"^{start}"):
        convert_to_safetensors(_checkpoint(tmp_path))

    assert not (tmp_path / "model.safetensors").exists()


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [(-9, b""), (1, b'{"tensors": 1}'), (0, b""), (0, b"junk"), (0, b"[]")],
)
def test_a_process_that_stops_is_refused_with_no_fallback(
    tmp_path: Path, worker: FakeWorker, returncode: int, stdout: bytes
) -> None:
    worker.returncode, worker.stdout = returncode, stdout

    with pytest.raises(ValueError, match="stopped"):
        convert_to_safetensors(_checkpoint(tmp_path))

    assert len(worker.calls) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["model.pt"]


@pytest.mark.parametrize(("attribute", "value"), [("frozen", True), ("executable", "")])
def test_no_interpreter_to_start_is_refused(
    tmp_path: Path,
    worker: FakeWorker,
    monkeypatch: PytestMonkeyPatch,
    attribute: str,
    value: object,
) -> None:
    monkeypatch.setattr(sys, attribute, value, raising=False)

    with pytest.raises(RuntimeError, match="new Python process"):
        convert_to_safetensors(_checkpoint(tmp_path))

    assert worker.calls == []


@pytest.mark.parametrize(
    "content",
    [b"", b"PK", b"\x80\x02legacy pickle", b"\x80\x02legacy pickle" + b"PK\x05\x06" + bytes(18)],
)
def test_a_legacy_non_zip_checkpoint_is_refused_before_anything_is_loaded(
    tmp_path: Path, worker: FakeWorker, content: bytes
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(content)

    with pytest.raises(ValueError, match=r"before torch 1\.6.*re-save"):
        convert_to_safetensors(source)

    assert worker.calls == []


@pytest.mark.parametrize("name", ["model.pkl", "model.pickle", "model.h5", "model.hdf5", "model"])
def test_other_formats_are_refused_before_anything_is_loaded(
    tmp_path: Path, worker: FakeWorker, name: str
) -> None:
    with pytest.raises(ValueError, match=r"\.pt, \.pth, \.bin or \.ckpt"):
        convert_to_safetensors(_checkpoint(tmp_path, name))

    assert worker.calls == []


def test_a_missing_source_is_refused(tmp_path: Path, worker: FakeWorker) -> None:
    with pytest.raises(FileNotFoundError):
        convert_to_safetensors(tmp_path / "absent.pt")

    assert worker.calls == []


def test_existing_destination_needs_overwrite(tmp_path: Path, worker: FakeWorker) -> None:
    source = _checkpoint(tmp_path)
    destination = source.with_suffix(".safetensors")
    destination.write_bytes(b"old")

    with pytest.raises(FileExistsError, match="overwrite"):
        convert_to_safetensors(source)
    assert destination.read_bytes() == b"old"

    convert_to_safetensors(source, overwrite=True)
    assert destination.read_bytes() == b"safe"


def test_the_source_is_never_the_destination(tmp_path: Path, worker: FakeWorker) -> None:
    source = _checkpoint(tmp_path)

    with pytest.raises(ValueError, match="source"):
        convert_to_safetensors(source, source, overwrite=True)

    assert source.read_bytes() == b"PK\x03\x04checkpoint"


def test_the_floor_is_the_one_the_extras_pin() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    extras = pyproject["project"]["optional-dependencies"]
    floor = "torch>=" + ".".join(map(str, TORCH_FLOOR)) + ".0"
    assert floor in extras["convert"]
    assert floor in extras["all"]


@pytest.mark.parametrize(
    ("out", "error"), [("absent/w.safetensors", FileNotFoundError), (".", IsADirectoryError)]
)
def test_an_unusable_destination_is_refused_before_the_load(
    tmp_path: Path, worker: FakeWorker, out: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        convert_to_safetensors(_checkpoint(tmp_path), tmp_path / out, overwrite=True)

    assert worker.calls == []


def test_sigterm_unwinds_and_the_handler_is_put_back(
    tmp_path: Path, worker: FakeWorker, monkeypatch: PytestMonkeyPatch
) -> None:
    def terminated(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        signal.raise_signal(signal.SIGTERM)
        return worker.run(command, **kwargs)

    monkeypatch.setattr("subprocess.run", terminated)
    before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(SystemExit):
            convert_to_safetensors(_checkpoint(tmp_path))
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, before)

    assert [p.name for p in tmp_path.iterdir()] == ["model.pt"]


def test_a_sigterm_handler_of_the_callers_is_left_alone(tmp_path: Path, worker: FakeWorker) -> None:
    def mine(*_args: object) -> None:
        pass

    before = signal.signal(signal.SIGTERM, mine)
    try:
        convert_to_safetensors(_checkpoint(tmp_path))
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, before)


def test_a_file_made_while_converting_is_not_overwritten(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    source = _checkpoint(tmp_path)
    destination = source.with_suffix(".safetensors")
    fake = FakeWorker()

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        destination.write_bytes(b"someone else's")
        return fake.run(command, **kwargs)

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(FileExistsError, match="overwrite"):
        convert_to_safetensors(source)
    assert destination.read_bytes() == b"someone else's"


def test_a_move_that_fails_leaves_no_placeholder(
    tmp_path: Path, worker: FakeWorker, monkeypatch: PytestMonkeyPatch
) -> None:
    source = _checkpoint(tmp_path)

    def refuse(_source: object, _target: object) -> None:
        raise OSError("no space")

    monkeypatch.setattr("os.replace", refuse)
    with pytest.raises(OSError, match="no space"):
        convert_to_safetensors(source)
    assert [p.name for p in tmp_path.iterdir()] == [source.name]
