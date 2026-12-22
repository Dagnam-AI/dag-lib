"""Checkpoint conversion. torch and safetensors are stand-ins: the extra is not a test dependency."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest

from dagnam.resources.convert import convert_checkpoint, convert_to_safetensors

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch


class FakeTensor:
    def contiguous(self) -> FakeTensor:
        return self

    def clone(self) -> FakeTensor:
        return self


@dataclass
class FakeFrameworks:
    """What ``torch.load`` answers (or raises) and what was asked of both modules."""

    loaded: object
    loads: list[tuple[Path, dict[str, Any]]]
    saved: list[dict[str, Any]]


@pytest.fixture
def frameworks(monkeypatch: PytestMonkeyPatch) -> FakeFrameworks:
    fake = FakeFrameworks(loaded={"weight": FakeTensor()}, loads=[], saved=[])

    def load(path: Path, **kwargs: Any) -> object:
        fake.loads.append((path, kwargs))
        if isinstance(fake.loaded, Exception):
            raise fake.loaded
        return fake.loaded

    def save_file(tensors: dict[str, Any], path: Path) -> None:
        fake.saved.append(tensors)
        Path(path).write_bytes(b"safe")

    torch = ModuleType("torch")
    torch.__dict__.update(load=load, Tensor=FakeTensor)
    safetensors = ModuleType("safetensors")
    safetensors_torch = ModuleType("safetensors.torch")
    safetensors_torch.__dict__.update(save_file=save_file)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)
    return fake


def _checkpoint(tmp_path: Path, name: str = "model.pt") -> Path:
    path = tmp_path / name
    path.write_bytes(b"checkpoint")
    return path


@pytest.mark.parametrize("name", ["model.pt", "model.pth", "model.bin", "model.CKPT"])
def test_converts_a_state_dict_loading_weights_only(
    tmp_path: Path, frameworks: FakeFrameworks, name: str
) -> None:
    source = _checkpoint(tmp_path, name)

    destination = convert_to_safetensors(source)

    assert destination == source.with_suffix(".safetensors")
    assert destination.read_bytes() == b"safe"
    assert frameworks.loads == [(source, {"map_location": "cpu", "weights_only": True})]
    assert list(frameworks.saved[0]) == ["weight"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([name, destination.name])


def test_unwraps_a_checkpoint_dict_with_state_dict(
    tmp_path: Path, frameworks: FakeFrameworks
) -> None:
    frameworks.loaded = {"epoch": 3, "state_dict": {"a": FakeTensor(), "b": FakeTensor()}}

    destination, tensors = convert_checkpoint(_checkpoint(tmp_path), tmp_path / "out.safetensors")

    assert (destination, tensors) == (tmp_path / "out.safetensors", 2)
    assert list(frameworks.saved[0]) == ["a", "b"]


@pytest.mark.parametrize(
    "error", [pickle.UnpicklingError("unsupported global"), RuntimeError("bad file"), EOFError()]
)
def test_a_file_the_weights_only_loader_refuses_is_refused(
    tmp_path: Path, frameworks: FakeFrameworks, error: Exception
) -> None:
    frameworks.loaded = error

    with pytest.raises(ValueError, match="weights-only"):
        convert_to_safetensors(_checkpoint(tmp_path))

    assert frameworks.saved == []
    assert len(frameworks.loads) == 1


@pytest.mark.parametrize(
    "loaded",
    [
        [FakeTensor()],
        {},
        {"epoch": 3},
        {"model": {"weight": FakeTensor()}},
        {1: FakeTensor()},
    ],
)
def test_anything_but_named_tensors_is_refused(
    tmp_path: Path, frameworks: FakeFrameworks, loaded: object
) -> None:
    frameworks.loaded = loaded

    with pytest.raises(ValueError, match="tensors"):
        convert_to_safetensors(_checkpoint(tmp_path))

    assert frameworks.saved == []


@pytest.mark.parametrize("name", ["model.pkl", "model.pickle", "model.h5", "model.hdf5", "model"])
def test_other_formats_are_refused_before_anything_is_loaded(
    tmp_path: Path, frameworks: FakeFrameworks, name: str
) -> None:
    with pytest.raises(ValueError, match=r"\.pt, \.pth, \.bin or \.ckpt"):
        convert_to_safetensors(_checkpoint(tmp_path, name))

    assert frameworks.loads == []


def test_a_missing_source_is_refused(tmp_path: Path, frameworks: FakeFrameworks) -> None:
    with pytest.raises(FileNotFoundError):
        convert_to_safetensors(tmp_path / "absent.pt")

    assert frameworks.loads == []


def test_existing_destination_needs_overwrite(tmp_path: Path, frameworks: FakeFrameworks) -> None:
    source = _checkpoint(tmp_path)
    destination = source.with_suffix(".safetensors")
    destination.write_bytes(b"old")

    with pytest.raises(FileExistsError, match="overwrite"):
        convert_to_safetensors(source)
    assert destination.read_bytes() == b"old"

    convert_to_safetensors(source, overwrite=True)
    assert destination.read_bytes() == b"safe"


def test_the_source_is_never_the_destination(tmp_path: Path, frameworks: FakeFrameworks) -> None:
    source = _checkpoint(tmp_path)

    with pytest.raises(ValueError, match="source"):
        convert_to_safetensors(source, source, overwrite=True)

    assert source.read_bytes() == b"checkpoint"


@pytest.mark.parametrize("missing", ["torch", "safetensors.torch"])
def test_missing_extra_message(
    tmp_path: Path, frameworks: FakeFrameworks, monkeypatch: PytestMonkeyPatch, missing: str
) -> None:
    monkeypatch.setitem(sys.modules, missing, None)

    with pytest.raises(ImportError, match=r"pip install 'dagnam\[convert\]'"):
        convert_to_safetensors(_checkpoint(tmp_path))


def test_makes_no_request(
    tmp_path: Path, frameworks: FakeFrameworks, monkeypatch: PytestMonkeyPatch
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("conversion must not use the network")

    monkeypatch.setattr("socket.socket.connect", refuse)
    monkeypatch.setattr("socket.getaddrinfo", refuse)

    assert convert_to_safetensors(_checkpoint(tmp_path)).is_file()
