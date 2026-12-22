"""Crafted checkpoints against the real loader; skipped where torch or safetensors is missing."""

from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from dagnam.resources.convert import TORCH_FLOOR, convert_to_safetensors

pytest.importorskip("torch", minversion=".".join(map(str, TORCH_FLOOR)))
pytest.importorskip("safetensors.torch")

_COUNT = 16384


# Hand-written protocol 2 opcodes: ``torch.save`` cannot produce these files.
def _global(module: str, name: str) -> bytes:
    return f"c{module}\n{name}\n".encode()


def _text(value: str) -> bytes:
    return b"X" + len(value).to_bytes(4, "little") + value.encode()


def _int(value: int) -> bytes:
    return b"J" + value.to_bytes(4, "little", signed=True)


def _tuple(*items: bytes) -> bytes:
    return b"(" + b"".join(items) + b"t"


_ORDERED_DICT = _global("collections", "OrderedDict") + _tuple() + b"R"


def _view(count: int) -> bytes:
    """Offset, size and stride of a flat tensor."""
    return _int(0) + _tuple(_int(count)) + _tuple(_int(1))


def _stored_args(key: str, count: int) -> bytes:
    """``_rebuild_tensor_v2``'s arguments over the archive record ``data/<key>``."""
    storage = _tuple(
        _text("storage"),
        _global("torch", "FloatStorage"),
        _text(key),
        _text("cpu"),
        _int(count),
    )
    return _tuple(storage + b"Q", _view(count), b"\x89", _ORDERED_DICT)


def _stored(key: str, count: int) -> bytes:
    return _global("torch._utils", "_rebuild_tensor_v2") + _stored_args(key, count) + b"R"


def _grown() -> bytes:
    """An empty tensor, then ``set_()`` and ``set_(itself, 0, (n,), (1,))``: never filled."""
    return _stored("0", 0) + b"q\x05" + b")b" + _tuple(b"h\x05", _view(_COUNT)) + b"b"


def _copied_in() -> bytes:
    """A stored tensor whose ``real`` is set to an unfilled one, which copies it in."""
    return (
        _global("torch._tensor", "_rebuild_from_type_v2")
        + _tuple(
            _global("torch._utils", "_rebuild_tensor_v2"),
            _global("torch", "Tensor"),
            _stored_args("1", _COUNT),
            b"}" + _text("real") + _grown() + b"s",
        )
        + b"R"
    )


def _write(path: Path, tensor: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a/data.pkl", b"\x80\x02}" + _text("w") + tensor + b"s.")
        archive.writestr("a/version", "3\n")
        archive.writestr("a/byteorder", "little")
        archive.writestr("a/data/0", b"")
        archive.writestr("a/data/1", bytes(4 * _COUNT))
    return path


@pytest.mark.parametrize("tensor", [_grown(), _copied_in()], ids=["grown", "copied-in"])
def test_a_file_that_returns_unwritten_memory_is_refused(tmp_path: Path, tensor: bytes) -> None:
    source = _write(tmp_path / "model.pt", tensor)

    with pytest.raises(ValueError, match="never written"):
        convert_to_safetensors(source)

    assert not source.with_suffix(".safetensors").exists()


def test_a_stored_tensor_converts(tmp_path: Path) -> None:
    source = _write(tmp_path / "model.pt", _stored("1", _COUNT))

    assert convert_to_safetensors(source).is_file()
