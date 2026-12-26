"""The reading process's functions, in this process. torch and safetensors are stand-ins."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import sys
from types import ModuleType, SimpleNamespace
from typing import IO, TYPE_CHECKING, Any

import pytest

from dagnam.resources._convert_worker import check_torch_version, convert, main

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.typing_helpers import PytestMonkeyPatch


class FakeTensor:
    layout = "strided"
    is_nested = False
    is_quantized = False
    device = SimpleNamespace(type="cpu")
    dtype = "float32"

    def __init__(self, size: int = 4) -> None:
        self.size = size

    def numel(self) -> int:
        return self.size

    def element_size(self) -> int:
        return 1

    def detach(self) -> FakeTensor:
        return self

    def clone(self, *, memory_format: str) -> FakeTensor:
        assert memory_format == "contiguous"
        return self


@dataclass
class FakeFrameworks:
    """What ``torch.load`` answers (or raises) and what was asked of both modules."""

    loaded: object
    loads: list[dict[str, Any]]
    saved: list[dict[str, Any]]


@pytest.fixture
def frameworks(monkeypatch: PytestMonkeyPatch) -> FakeFrameworks:
    fake = FakeFrameworks(loaded={"weight": FakeTensor()}, loads=[], saved=[])

    def load(handle: IO[bytes], **kwargs: Any) -> object:
        assert handle.tell() == 0
        fake.loads.append(kwargs)
        if isinstance(fake.loaded, Exception):
            raise fake.loaded
        return fake.loaded

    def save_file(tensors: dict[str, Any], path: Path) -> None:
        fake.saved.append(tensors)
        Path(path).write_bytes(b"safe")

    torch = ModuleType("torch")
    torch.__dict__.update(
        load=load,
        Tensor=FakeTensor,
        __version__="2.15.0+cpu",
        strided="strided",
        complex128="complex128",
        contiguous_format="contiguous",
    )
    safetensors = ModuleType("safetensors")
    safetensors_torch = ModuleType("safetensors.torch")
    safetensors_torch.__dict__.update(save_file=save_file)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)
    return fake


@pytest.fixture
def stream(tmp_path: Path) -> Iterator[IO[bytes]]:
    path = tmp_path / "model.pt"
    path.write_bytes(b"PK\x03\x04checkpoint")
    with path.open("rb") as handle:
        handle.read(4)  # as the parent leaves it
        yield handle


def test_loads_weights_only_from_the_start_and_saves(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes]
) -> None:
    reply = convert(stream, tmp_path / "out.safetensors")

    assert reply == {"tensors": 1, "wrapper": None, "dropped": None}
    assert frameworks.loads == [{"map_location": "cpu", "weights_only": True, "mmap": False}]
    assert list(frameworks.saved[0]) == ["weight"]


@pytest.mark.parametrize("wrapper", ["model_state_dict", "state_dict", "model"])
def test_unwraps_a_training_checkpoint_and_names_what_it_drops(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes], wrapper: str
) -> None:
    frameworks.loaded = {"epoch": 3, wrapper: {"a": FakeTensor(), "b": FakeTensor()}}

    reply = convert(stream, tmp_path / "out.safetensors")

    assert reply == {"tensors": 2, "wrapper": wrapper, "dropped": "'epoch'"}


def test_a_checkpoint_with_nothing_else_drops_nothing(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes]
) -> None:
    frameworks.loaded = {"model_state_dict": {"a": FakeTensor()}}

    assert convert(stream, tmp_path / "out.safetensors")["dropped"] is None


def test_the_dropped_names_are_bounded_and_escaped(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes]
) -> None:
    others: dict[object, object] = {"line\nforged" + "x" * 500: 1, ("y" * 500,): 2}
    others.update({f"k{index}": index for index in range(20)})
    frameworks.loaded = {"model": {"a": FakeTensor()}, **others}

    dropped = str(convert(stream, tmp_path / "out.safetensors")["dropped"])

    assert "\n" not in dropped
    assert "yyy" not in dropped
    assert "x" * 81 not in dropped
    assert dropped.endswith("'k8', 12 more")


@pytest.mark.parametrize(
    "error", [pickle.UnpicklingError("unsupported global"), RuntimeError("bad file"), EOFError()]
)
def test_a_file_the_weights_only_loader_refuses_is_refused(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes], error: Exception
) -> None:
    frameworks.loaded = error

    with pytest.raises(ValueError, match="weights-only"):
        convert(stream, tmp_path / "out.safetensors")

    assert frameworks.saved == []
    assert len(frameworks.loads) == 1


@pytest.mark.parametrize(
    "loaded",
    [
        [FakeTensor()],
        {},
        {"epoch": 3},
        {"model": 3},
        {"weights": {"weight": FakeTensor()}},
        {1: FakeTensor()},
    ],
)
def test_anything_but_named_tensors_is_refused(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes], loaded: object
) -> None:
    frameworks.loaded = loaded

    with pytest.raises(ValueError, match="tensors"):
        convert(stream, tmp_path / "out.safetensors")

    assert frameworks.saved == []


def test_tensors_far_larger_than_the_file_are_refused_before_any_copy(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes]
) -> None:
    frameworks.loaded = {"a": FakeTensor(40 * 1024 * 1024), "b": FakeTensor(40 * 1024 * 1024)}

    with pytest.raises(ValueError, match="far more"):
        convert(stream, tmp_path / "out.safetensors")

    assert frameworks.saved == []


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("layout", "sparse"),
        ("is_nested", True),
        ("is_quantized", True),
        ("device", SimpleNamespace(type="meta")),
        ("dtype", "complex128"),
    ],
)
def test_a_tensor_safetensors_cannot_hold_is_named(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes], attribute: str, value: object
) -> None:
    tensor = FakeTensor()
    setattr(tensor, attribute, value)
    frameworks.loaded = {"odd": tensor}

    with pytest.raises(ValueError, match="odd"):
        convert(stream, tmp_path / "out.safetensors")


def test_running_out_of_memory_is_not_reported_as_damage(
    tmp_path: Path, frameworks: FakeFrameworks, stream: IO[bytes]
) -> None:
    frameworks.loaded = RuntimeError("can't allocate memory: you tried to allocate 9 bytes")

    with pytest.raises(MemoryError):
        convert(stream, tmp_path / "out.safetensors")


@pytest.mark.parametrize("missing", ["torch", "safetensors.torch"])
def test_missing_extra_message(
    tmp_path: Path,
    frameworks: FakeFrameworks,
    stream: IO[bytes],
    monkeypatch: PytestMonkeyPatch,
    missing: str,
) -> None:
    monkeypatch.setitem(sys.modules, missing, None)

    with pytest.raises(ImportError, match=r"pip install 'dagnam\[convert\]'"):
        convert(stream, tmp_path / "out.safetensors")


@pytest.mark.parametrize(
    "version",
    ["2.14.1", "2.9.0+cu121", "unknown", "2.15.0a0+git1234", "2.15.0rc1", "2.15.0.dev20260101"],
)
def test_an_old_torch_is_refused(version: str) -> None:
    with pytest.raises(ImportError, match=r"pip install -U 'dagnam\[convert\]'"):
        check_torch_version(version)


@pytest.mark.parametrize("version", ["2.15.0", "2.15.1rc1", "2.16.0.dev20261001", "3.0"])
def test_a_torch_past_the_floor_is_accepted(version: str) -> None:
    check_torch_version(version)


@pytest.mark.parametrize(
    ("loaded", "expected"),
    [
        ({"weight": FakeTensor()}, {"tensors": 1, "wrapper": None, "dropped": None}),
        (EOFError(), {"error": "ValueError"}),
        (RuntimeError("can't allocate memory"), {"error": "MemoryError"}),
        (MemoryError(), {"error": "MemoryError", "message": "there is not enough memory."}),
        (OSError("/x"), {"error": "ValueError", "message": "reading it failed with OSError."}),
    ],
)
def test_main_prints_one_reply(
    tmp_path: Path,
    frameworks: FakeFrameworks,
    stream: IO[bytes],
    monkeypatch: PytestMonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    loaded: object,
    expected: dict[str, object],
) -> None:
    frameworks.loaded = loaded
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", ["worker", json.dumps([str(tmp_path)])])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=stream))

    main()

    assert sys.path == [str(tmp_path)]
    reply = json.loads(capsys.readouterr().out)
    assert {key: reply[key] for key in expected} == expected
