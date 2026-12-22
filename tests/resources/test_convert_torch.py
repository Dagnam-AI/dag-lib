"""Crafted checkpoints through the real reading process; skipped without torch and safetensors."""

from __future__ import annotations

import contextlib
from importlib import import_module
from pathlib import Path
import struct
from typing import TYPE_CHECKING
import warnings
import zipfile

import pytest

from dagnam.resources.convert import TORCH_FLOOR, convert_to_safetensors

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch

pytest.importorskip("torch", minversion=".".join(map(str, TORCH_FLOOR)))
pytest.importorskip("safetensors.torch")

_COUNT = 16384
_PICKS = 256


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


def _picked() -> bytes:
    """Views into a stored table of the values 0 to 255, each picked by a byte of unfilled memory."""
    table = (
        _tuple(
            _text("storage"), _global("torch", "ByteStorage"), _text("t"), _text("cpu"), _int(256)
        )
        + b"Q"
    )
    rebuild = _global("torch._utils", "_rebuild_tensor_v2")

    def view(offset: bytes, size: int) -> bytes:
        args = _tuple(table, offset, _tuple(_int(size)), _tuple(_int(1)), b"\x89", _ORDERED_DICT)
        return rebuild + args + b"R"

    def pick(index: int) -> bytes:
        # An empty view made into a scalar over the unfilled tensor, then used as the offset.
        scalar = view(_int(0), 0) + _tuple(b"h\x05", _int(index), b")", b")") + b"b"
        return view(scalar, 1)

    unfilled = _global("torch", "ByteTensor") + _int(_COUNT) + b"\x85Rq\x05"
    views = b"".join(_text(f"{index:05}") + pick(index) for index in range(_PICKS))
    return _text("x") + unfilled + _text("model") + b"}(" + views + b"u"


def _entry(tensor: bytes) -> bytes:
    return _text("w") + tensor


def _write(path: Path, entries: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a/data.pkl", b"\x80\x02}(" + entries + b"u.")
        archive.writestr("a/version", "3\n")
        archive.writestr("a/byteorder", "little")
        archive.writestr("a/data/0", b"")
        archive.writestr("a/data/1", bytes(4 * _COUNT))
        archive.writestr("a/data/t", bytes(range(256)))
    return path


def _renamed() -> bytes:
    """:func:`_copied_in`, naming the rebuild function through another module path."""
    return _copied_in().replace(
        _global("torch._tensor", "_rebuild_from_type_v2"),
        _global("torch", "_tensor._rebuild_from_type_v2"),
    )


_MARKER = 1234.5
_SECRET = b"sk-FAKE-SECRET-0123456789abcdef!"
_TOKEN = "sk_parent_only_token_0123456789"


@pytest.mark.parametrize(
    "entries",
    [_entry(_grown()), _entry(_copied_in()), _entry(_renamed()), _picked()],
    ids=["grown", "copied-in", "renamed", "picked"],
)
def test_a_crafted_file_cannot_carry_the_callers_memory_out(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, entries: bytes
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", _TOKEN)
    torch = import_module("torch")
    # Freed just before, so an in-process load would be handed these bytes again.
    planted = [torch.full((_COUNT,), _MARKER) for _ in range(64)]
    planted += [
        torch.frombuffer(bytearray(_SECRET * (_COUNT // 32)), dtype=torch.uint8).clone()
        for _ in range(64)
    ]
    del planted
    source = _write(tmp_path / "model.pt", entries)

    # Refusing is fine too; what must never happen is the caller's memory in the output.
    with contextlib.suppress(ValueError), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        convert_to_safetensors(source)

    output = source.with_suffix(".safetensors")
    written = b""
    if output.exists():
        tensors = import_module("safetensors.torch").load_file(output)
        written = b"".join(value.numpy().tobytes() for _, value in sorted(tensors.items()))
    assert struct.pack("<f", _MARKER) * 16 not in written
    assert _SECRET[:8] not in written
    assert _TOKEN.encode() not in written


def test_a_stored_tensor_converts(tmp_path: Path) -> None:
    source = _write(tmp_path / "model.pt", _entry(_stored("1", _COUNT)))

    assert convert_to_safetensors(source).is_file()
