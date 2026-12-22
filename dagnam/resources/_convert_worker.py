"""The process that reads a checkpoint; ``dagnam.resources.convert`` starts it as a script.

The weights-only loader runs no code from a file, but a crafted file can still choose what it
reads, this process's unwritten memory included. So this is a new program, started with the
checkpoint as standard input and almost no environment, and it must not import ``dagnam``:
only the standard library, torch and safetensors.

It writes ``out.safetensors`` into its working folder and prints one JSON line.
"""

from __future__ import annotations

from importlib import import_module
import json
import os
from pathlib import Path
import pickle
import re
import struct
import sys
from typing import IO, Any, cast

# Older weights-only loaders could be made to run code or read local files. The ``convert``
# extra pins the same floor, but only this check covers a torch that was already installed.
TORCH_FLOOR: tuple[int, int] = (2, 15)
OUTPUT = "out.safetensors"
# Where checkpoints keep the model's tensors; the platform's own trainers write the first.
_WRAPPERS = ("model_state_dict", "state_dict", "model")
# Tied names are written once each, so the output may outgrow the file, but not without limit.
_SIZE_RATIO = 4
_SIZE_SLACK = 64 * 1024 * 1024
# How much of a file's own names a message repeats.
_NAMES_SHOWN = 10
_NAME_LENGTH = 80


def convert(stream: IO[bytes], output: Path) -> dict[str, object]:
    """Read the checkpoint in ``stream``, write its tensors to ``output`` and say what was done."""
    try:
        torch = cast("Any", import_module("torch"))
        safetensors_torch = cast("Any", import_module("safetensors.torch"))
    except ImportError as exc:
        raise ImportError(
            "Converting a checkpoint needs torch and safetensors. "
            "Install with: pip install 'dagnam[convert]'"
        ) from exc
    check_torch_version(str(torch.__version__))
    loaded, wrapper, dropped = _unwrap(_load(torch, stream))
    state = _named_tensors(torch, loaded)
    total = sum(value.numel() * value.element_size() for value in state.values())
    if total > _SIZE_RATIO * os.fstat(stream.fileno()).st_size + _SIZE_SLACK:
        raise ValueError(
            f"it declares {total} bytes of tensors, far more than the file holds; not converted."
        )
    # safetensors refuses views and tensors sharing memory, so each gets its own contiguous copy.
    # ponytail: tied weights are written twice; keep one and record the alias if size matters.
    tensors = {
        name: value.clone(memory_format=torch.contiguous_format) for name, value in state.items()
    }
    safetensors_torch.save_file(tensors, output)
    return {"tensors": len(tensors), "wrapper": wrapper, "dropped": dropped}


def check_torch_version(installed: str) -> None:
    found = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?\.?(a|b|rc|dev)?", installed)
    release = (int(found[1]), int(found[2])) if found else (0, 0)
    # A pre-release of the floor itself can predate the fix.
    early = found is not None and release == TORCH_FLOOR and found[4] and not int(found[3] or 0)
    if release < TORCH_FLOOR or early:
        raise ImportError(
            f"torch {installed} is too old to read an untrusted checkpoint safely. "
            "Upgrade with: pip install -U 'dagnam[convert]'"
        )


def _load(torch: Any, stream: IO[bytes]) -> object:
    # The parent read the first bytes, and the position is shared with it.
    stream.seek(0)
    try:
        # ``mmap`` off whatever the process default: it wants a path, not a stream.
        return cast("object", torch.load(stream, map_location="cpu", weights_only=True, mmap=False))
    except (
        pickle.UnpicklingError,
        struct.error,
        AssertionError,
        AttributeError,
        EOFError,
        IndexError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        if "allocate memory" in str(exc):
            raise MemoryError("there is not enough memory to load it.") from exc
        raise ValueError(
            "it was refused by the weights-only loader: it is damaged, or holds more than "
            "tensors and plain values."
        ) from exc


def _unwrap(loaded: object) -> tuple[object, str | None, str | None]:
    """The model's tensors out of a training checkpoint, the entry used and those left out."""
    if isinstance(loaded, dict):
        checkpoint = cast("dict[object, object]", loaded)
        for wrapper in _WRAPPERS:
            inner = checkpoint.get(wrapper)
            if isinstance(inner, dict):
                dropped = _dropped_names(checkpoint, wrapper) if len(checkpoint) > 1 else None
                return cast("object", inner), wrapper, dropped
    return loaded, None, None


def _dropped_names(checkpoint: dict[object, object], wrapper: str) -> str:
    """The other entries' names, bounded and escaped: the file chooses them."""
    others = [key for key in checkpoint if key != wrapper]
    # String keys only: printing any other key can build a huge message out of a small file.
    names = [repr(key[:_NAME_LENGTH]) for key in others if isinstance(key, str)][:_NAMES_SHOWN]
    if len(names) < len(others):
        names.append(f"{len(others) - len(names)} more")
    return ", ".join(names)


def _named_tensors(torch: Any, loaded: object) -> dict[str, Any]:
    state = cast("dict[object, object]", loaded) if isinstance(loaded, dict) else {}
    if not state or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in state.items()
    ):
        raise ValueError(
            "it does not hold named tensors only; save the model's state_dict() and convert that."
        )
    named = cast("dict[str, Any]", state)
    # Before any value is read: safetensors holds dense tensors on the CPU only.
    for name, value in named.items():
        if (
            value.layout is not torch.strided
            or value.is_nested
            or value.is_quantized
            or value.device.type != "cpu"
            or value.dtype == torch.complex128
        ):
            raise ValueError(
                f"tensor {name[:_NAME_LENGTH]!r} is sparse, nested, quantized, complex128 or not "
                "on the CPU, which .safetensors cannot hold."
            )
    # Fresh tensor objects, so nothing the file set on one is used from here on.
    return {name: torch.Tensor.detach(value) for name, value in named.items()}


def main() -> None:
    # The parent's import paths: ``-I`` alone would miss notebook and user-site installs.
    sys.path[:] = json.loads(sys.argv[1])
    try:
        reply = convert(sys.stdin.buffer, Path(OUTPUT))
    except (ValueError, ImportError, MemoryError) as exc:
        # The caller takes a name it does not know (a ValueError subclass) as ValueError.
        reply = {"error": type(exc).__name__, "message": str(exc) or "there is not enough memory."}
    except Exception as exc:
        # stderr is dropped, so the cause goes in the reply. The name only: the text of an unexpected error can carry anything the file chose.
        reply = {"error": "ValueError", "message": f"reading it failed with {type(exc).__name__}."}
    sys.stdout.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
