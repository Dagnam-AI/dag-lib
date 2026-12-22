"""Checkpoint conversion. torch and safetensors are stand-ins: the extra is not a test dependency."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import sys
import tomllib
from types import ModuleType, SimpleNamespace
from typing import IO, TYPE_CHECKING, Any
import warnings

import pytest

from dagnam.resources.convert import (
    TORCH_FLOOR,
    convert_checkpoint,
    convert_to_safetensors,
)

if TYPE_CHECKING:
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

    def clone(self, *, memory_format: str) -> FakeTensor:
        assert memory_format == "contiguous"
        return self


@dataclass
class FakeFrameworks:
    """What ``torch.load`` answers (or raises) and what was asked of both modules."""

    loaded: object
    loads: list[tuple[Path, dict[str, Any]]]
    saved: list[dict[str, Any]]
    pickled: bytes = b"N."  # the checkpoint's ``data.pkl``


@pytest.fixture
def frameworks(monkeypatch: PytestMonkeyPatch) -> FakeFrameworks:
    fake = FakeFrameworks(loaded={"weight": FakeTensor()}, loads=[], saved=[])

    def load(handle: IO[bytes], **kwargs: Any) -> object:
        assert handle.tell() == 0
        fake.loads.append((Path(handle.name), kwargs))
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
        _C=SimpleNamespace(
            PyTorchFileReader=lambda _handle: SimpleNamespace(get_record=lambda _name: fake.pickled)
        ),
    )
    safetensors = ModuleType("safetensors")
    safetensors_torch = ModuleType("safetensors.torch")
    safetensors_torch.__dict__.update(save_file=save_file)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)
    return fake


def _checkpoint(tmp_path: Path, name: str = "model.pt") -> Path:
    path = tmp_path / name
    path.write_bytes(b"PK\x03\x04checkpoint")
    return path


@pytest.mark.parametrize("name", ["model.pt", "model.pth", "model.bin", "model.CKPT"])
def test_converts_a_state_dict_loading_weights_only(
    tmp_path: Path, frameworks: FakeFrameworks, name: str
) -> None:
    source = _checkpoint(tmp_path, name)

    destination = convert_to_safetensors(source)

    assert destination == source.with_suffix(".safetensors")
    assert destination.read_bytes() == b"safe"
    options = {"map_location": "cpu", "weights_only": True, "mmap": False}
    assert frameworks.loads == [(source, options)]
    assert list(frameworks.saved[0]) == ["weight"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([name, destination.name])


@pytest.mark.parametrize("wrapper", ["model_state_dict", "state_dict", "model"])
def test_unwraps_a_training_checkpoint_and_names_what_it_drops(
    tmp_path: Path, frameworks: FakeFrameworks, wrapper: str
) -> None:
    frameworks.loaded = {"epoch": 3, wrapper: {"a": FakeTensor(), "b": FakeTensor()}}

    with pytest.warns(UserWarning, match="epoch"):
        destination, tensors = convert_checkpoint(
            _checkpoint(tmp_path), tmp_path / "out.safetensors"
        )

    assert (destination, tensors) == (tmp_path / "out.safetensors", 2)
    assert list(frameworks.saved[0]) == ["a", "b"]


def test_a_checkpoint_with_nothing_else_warns_about_nothing(
    tmp_path: Path, frameworks: FakeFrameworks
) -> None:
    frameworks.loaded = {"model_state_dict": {"a": FakeTensor()}}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        convert_to_safetensors(_checkpoint(tmp_path))

    assert list(frameworks.saved[0]) == ["a"]


def test_the_warning_bounds_and_escapes_the_names_it_repeats(
    tmp_path: Path, frameworks: FakeFrameworks
) -> None:
    others: dict[object, object] = {"line\nforged" + "x" * 500: 1, ("y" * 500,): 2}
    others.update({f"k{index}": index for index in range(20)})
    frameworks.loaded = {"model": {"a": FakeTensor()}, **others}

    with pytest.warns(UserWarning, match="Not written") as caught:
        convert_to_safetensors(_checkpoint(tmp_path))

    message = str(caught[0].message)
    assert "\n" not in message
    assert "yyy" not in message
    assert "x" * 81 not in message
    assert message.endswith("'k8', 12 more")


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
        {"model": 3},
        {"weights": {"weight": FakeTensor()}},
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


@pytest.mark.parametrize(
    "content",
    [b"", b"PK", b"\x80\x02legacy pickle", b"\x80\x02legacy pickle" + b"PK\x05\x06" + bytes(18)],
)
def test_a_legacy_non_zip_checkpoint_is_refused_before_anything_is_loaded(
    tmp_path: Path, frameworks: FakeFrameworks, content: bytes
) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(content)

    with pytest.raises(ValueError, match=r"before torch 1\.6.*re-save"):
        convert_to_safetensors(source)

    assert frameworks.loads == []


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

    assert source.read_bytes() == b"PK\x03\x04checkpoint"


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


@pytest.mark.parametrize(
    "version",
    [
        "2.14.1",
        "2.9.0+cu121",
        "unknown",
        "2.15.0a0+git1234",
        "2.15.0rc1",
        "2.15.0.dev20260101",
    ],
)
def test_an_old_torch_is_refused_before_it_loads_anything(
    tmp_path: Path, frameworks: FakeFrameworks, version: str
) -> None:
    sys.modules["torch"].__dict__["__version__"] = version

    with pytest.raises(ImportError, match=r"pip install -U 'dagnam\[convert\]'"):
        convert_to_safetensors(_checkpoint(tmp_path))

    assert frameworks.loads == []


@pytest.mark.parametrize("version", ["2.15.0", "2.15.1rc1", "2.16.0.dev20261001", "3.0"])
def test_a_torch_past_the_floor_is_accepted(
    tmp_path: Path, frameworks: FakeFrameworks, version: str
) -> None:
    sys.modules["torch"].__dict__["__version__"] = version

    assert convert_to_safetensors(_checkpoint(tmp_path)).is_file()


def test_the_floor_is_the_one_the_extras_pin() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    extras = pyproject["project"]["optional-dependencies"]
    floor = "torch>=" + ".".join(map(str, TORCH_FLOOR)) + ".0"
    assert floor in extras["convert"]
    assert floor in extras["all"]


def test_tensors_far_larger_than_the_file_are_refused_before_any_copy(
    tmp_path: Path, frameworks: FakeFrameworks
) -> None:
    frameworks.loaded = {"a": FakeTensor(40 * 1024 * 1024), "b": FakeTensor(40 * 1024 * 1024)}

    with pytest.raises(ValueError, match="far more"):
        convert_to_safetensors(_checkpoint(tmp_path))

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
    tmp_path: Path, frameworks: FakeFrameworks, attribute: str, value: object
) -> None:
    tensor = FakeTensor()
    setattr(tensor, attribute, value)
    frameworks.loaded = {"odd": tensor}

    with pytest.raises(ValueError, match="odd"):
        convert_to_safetensors(_checkpoint(tmp_path))


def test_running_out_of_memory_is_not_reported_as_damage(
    tmp_path: Path, frameworks: FakeFrameworks
) -> None:
    frameworks.loaded = RuntimeError("can't allocate memory: you tried to allocate 9 bytes")

    with pytest.raises(MemoryError):
        convert_to_safetensors(_checkpoint(tmp_path))


@pytest.mark.parametrize(
    ("out", "error"), [("absent/w.safetensors", FileNotFoundError), (".", IsADirectoryError)]
)
def test_an_unusable_destination_is_refused_before_the_load(
    tmp_path: Path, frameworks: FakeFrameworks, out: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        convert_to_safetensors(_checkpoint(tmp_path), tmp_path / out, overwrite=True)

    assert frameworks.loads == []


_STORAGE = b"ctorch.storage\nUntypedStorage\nq\x01"
# The rest of a persistent id as torch.save writes it: key, device, size, tuple, consume.
_TAIL = b"X\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x04tQ"
_ID = b"(X\x07\x00\x00\x00storage"


@pytest.mark.parametrize(
    "pickled",
    [
        b"ctorch\nTensor\nM\x00\x10\x85R.",
        b"ctorch\nFloatTensor\nM\x00\x10\x85R.",
        b"ctorch.cuda\nFloatTensor\n.",
        b"ctorch.storage\nTypedStorage\n.",
        b"ctorch._utils\n_rebuild_wrapper_subclass\n.",
        _STORAGE + b"M\x00\x10\x85R.",
        _ID + _STORAGE + _TAIL + b"h\x01M\x00\x10\x85R.",  # called through the memo
        _STORAGE + b".",
    ],
)
def test_a_file_that_constructs_tensors_or_storages_is_never_loaded(
    tmp_path: Path, frameworks: FakeFrameworks, pickled: bytes
) -> None:
    frameworks.pickled = pickled

    with pytest.raises(ValueError, match="never written"):
        convert_to_safetensors(_checkpoint(tmp_path))

    assert frameworks.loads == []


@pytest.mark.parametrize(
    "pickled",
    [
        _ID + _STORAGE + _TAIL + b".",
        _ID + _STORAGE + _TAIL + _ID + b"h\x01" + _TAIL + b".",
        b"ctorch\nFloatStorage\nctorch._utils\n_rebuild_tensor_v2\n.",
    ],
)
def test_what_torch_save_writes_is_loaded(
    tmp_path: Path, frameworks: FakeFrameworks, pickled: bytes
) -> None:
    frameworks.pickled = pickled

    convert_to_safetensors(_checkpoint(tmp_path))

    assert len(frameworks.loads) == 1
