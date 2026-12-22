"""Turn a PyTorch checkpoint into ``.safetensors``, locally: no request, no credential.

The platform takes ``.safetensors`` and ``.onnx`` weights only. A checkpoint is a pickle, and
loading a pickle can run code, so it is read with ``torch.load(weights_only=True)`` and nothing
else: what that loader refuses is refused here, with no way round it.

The loader can still hand back memory nobody wrote, which would then be in the file written. So
only the zip format is read (the one before torch 1.6 leaves such memory), a tensor whose storage
can grow is refused (a zip record's cannot; what the loader allocates itself can), and so is a file
that sets ``.real`` or ``.imag`` on a tensor, which copies values into an accepted one. The size of
what is written is bounded by the size of the file read; the memory the load itself takes is not,
since a crafted file can declare more than it holds.
"""

from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import pickle
import pickletools
import re
import struct
from tempfile import TemporaryDirectory
from typing import IO, Any, cast
import warnings

from dagnam._core.text import sanitize_terminal_text

_CHECKPOINT_SUFFIXES = frozenset({".pt", ".pth", ".bin", ".ckpt"})
# Older weights-only loaders could be made to run code or read local files. The ``convert``
# extra pins the same floor, but only this check covers a torch that was already installed.
TORCH_FLOOR: tuple[int, int] = (2, 15)
# Where checkpoints keep the model's tensors; the platform's own trainers write the first.
_WRAPPERS = ("model_state_dict", "state_dict", "model")
# Tied names are written once each, so the output may outgrow the file, but not without limit.
_SIZE_RATIO = 4
_SIZE_SLACK = 64 * 1024 * 1024
# The first bytes by which ``torch.load`` itself picks its zip reader over the legacy one.
_ZIP_MAGIC = b"PK\x03\x04"
# The only rebuild functions that set attributes on a tensor, and the only two attributes whose
# setters copy into its storage.
_STATE_SETTERS = frozenset(
    {
        "torch._tensor _rebuild_from_type_v2",
        "torch._utils _rebuild_parameter_with_state",
    }
)
_COPYING_ATTRIBUTES = frozenset({"real", "imag"})
# How much of a file's own entry names a warning repeats.
_NAMES_SHOWN = 10
_NAME_LENGTH = 80


def convert_to_safetensors(
    src: str | os.PathLike[str],
    dest: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Convert a ``.pt``, ``.pth``, ``.bin`` or ``.ckpt`` state dict to ``.safetensors``.

    Needs ``pip install 'dagnam[convert]'``.

    Args:
        src: the checkpoint: named tensors, or a dict holding them under
            ``model_state_dict``, ``state_dict`` or ``model`` (the first found). Its other
            entries are not written, and a warning names them.
        dest: the file to write. Defaults to ``src`` with the ``.safetensors`` suffix.
        overwrite: replace ``dest`` when it exists.

    Returns:
        The path written.

    Raises:
        ValueError: another format (``.pkl`` and ``.h5`` among them), a checkpoint that is not
            zip-format (saved before torch 1.6), one that could carry memory nobody wrote, a file
            the weights-only loader refuses, contents that are not named dense tensors, or
            tensors far larger together than the file.
        FileExistsError: ``dest`` exists and ``overwrite`` is false.
        ImportError: the ``convert`` extra is not installed, or torch is older than 2.15.

    >>> dagnam.resources.convert.convert_to_safetensors("model.pt")  # doctest: +SKIP
    PosixPath('model.safetensors')
    """
    return convert_checkpoint(src, dest, overwrite=overwrite)[0]


def convert_checkpoint(
    src: str | os.PathLike[str],
    dest: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> tuple[Path, int]:
    """:func:`convert_to_safetensors`, answering the number of tensors written as well."""
    source = Path(src)
    target = Path(dest) if dest is not None else source.with_suffix(".safetensors")
    if source.suffix.lower() not in _CHECKPOINT_SUFFIXES:
        raise ValueError(
            f"{source.name} is not converted: only .pt, .pth, .bin or .ckpt files can be read "
            "without running code from the file. A .pkl file is an arbitrary pickle and an .h5 "
            "file can carry code in its model config; load it yourself, only if you trust it, "
            "and save its tensors with safetensors."
        )
    if not source.is_file():
        raise FileNotFoundError(f"No checkpoint file at {source}")
    # ``samefile``: two spellings of one file on a case-insensitive disk are one file.
    if target.exists() and target.samefile(source):
        raise ValueError("The destination is the source file; choose another path.")
    if target.is_dir():
        raise IsADirectoryError(f"{target} is a directory; name the file to write.")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"No folder {target.parent} to write into.")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True (--overwrite) to replace it.")
    # One handle for the checks and the load, so the path cannot be swapped between them.
    with source.open("rb") as handle:
        # The first bytes, not ``zipfile.is_zipfile``: that accepts a legacy file with a zip appended.
        if handle.read(len(_ZIP_MAGIC)) != _ZIP_MAGIC:
            raise ValueError(
                f"{source.name} is not a zip-format checkpoint: it was saved before torch 1.6, or "
                "is damaged, and is not loaded. If you trust where it came from, re-save it with a "
                "current torch version (torch.load, then torch.save) and convert that file."
            )
        # Imported here: ``import dagnam`` must never need torch.
        try:
            torch = cast("Any", import_module("torch"))
            safetensors_torch = cast("Any", import_module("safetensors.torch"))
        except ImportError as exc:
            raise ImportError(
                "Converting a checkpoint needs torch and safetensors. "
                "Install with: pip install 'dagnam[convert]'"
            ) from exc
        _check_torch_version(str(torch.__version__))
        loaded = _load(torch, handle, source)
        size = os.fstat(handle.fileno()).st_size
    state = _named_tensors(torch, _unwrap(loaded), source)
    total = sum(value.numel() * value.element_size() for value in state.values())
    if total > _SIZE_RATIO * size + _SIZE_SLACK:
        raise ValueError(
            f"{source.name} declares {total} bytes of tensors, far more than the file holds; "
            "not converted."
        )
    # safetensors refuses views and tensors sharing memory, so each gets its own contiguous copy.
    # ponytail: tied weights are written twice; keep one and record the alias if size matters.
    tensors = {
        name: value.clone(memory_format=torch.contiguous_format) for name, value in state.items()
    }
    # Written beside the destination and moved over it, so a failure leaves the old file whole.
    with TemporaryDirectory(dir=target.parent) as scratch:
        partial = Path(scratch) / target.name
        safetensors_torch.save_file(tensors, partial)
        os.replace(partial, target)
    return target, len(tensors)


def _load(torch: Any, handle: IO[bytes], source: Path) -> object:
    """``torch.load(weights_only=True)``, unless the file copies values into its own tensors."""
    try:
        handle.seek(0)
        # torch's own zip reader, so the bytes checked are the bytes it unpickles.
        pickled = cast("bytes", torch._C.PyTorchFileReader(handle).get_record("data.pkl"))
        copies = _copies_into_a_tensor(pickled)
        if not copies:
            handle.seek(0)
            # ``mmap`` off whatever the process default: it wants a path, not a handle.
            return cast(
                "object", torch.load(handle, map_location="cpu", weights_only=True, mmap=False)
            )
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
            raise MemoryError(f"Not enough memory to load {source.name}.") from exc
        raise ValueError(
            f"{source.name} was refused by the weights-only loader: it is damaged, or holds more "
            "than tensors and plain values."
        ) from exc
    raise ValueError(_unwritten(source))


def _unwritten(source: Path) -> str:
    return (
        f"{source.name} could carry memory that was never written, and is not converted. "
        "Save the model's state_dict() and convert that."
    )


def _copies_into_a_tensor(pickled: bytes) -> bool:
    """Whether the pickle sets ``real`` or ``imag`` on a tensor it rebuilds."""
    setter = named = False
    for opcode, arg, _ in pickletools.genops(pickled):
        if opcode.name == "GLOBAL":
            setter = setter or arg in _STATE_SETTERS
        elif isinstance(arg, str):
            named = named or arg in _COPYING_ATTRIBUTES
    return setter and named


def _check_torch_version(installed: str) -> None:
    found = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?\.?(a|b|rc|dev)?", installed)
    release = (int(found[1]), int(found[2])) if found else (0, 0)
    # A pre-release of the floor itself can predate the fix.
    early = found is not None and release == TORCH_FLOOR and found[4] and not int(found[3] or 0)
    if release < TORCH_FLOOR or early:
        raise ImportError(
            f"torch {installed} is too old to read an untrusted checkpoint safely. "
            "Upgrade with: pip install -U 'dagnam[convert]'"
        )


def _unwrap(loaded: object) -> object:
    """The model's tensors out of a training checkpoint, or ``loaded`` as it is."""
    if not isinstance(loaded, dict):
        return loaded
    checkpoint = cast("dict[object, object]", loaded)
    for wrapper in _WRAPPERS:
        inner = checkpoint.get(wrapper)
        if isinstance(inner, dict):
            if len(checkpoint) > 1:
                warnings.warn(
                    f"Not written, only {wrapper!r} is converted: "
                    f"{_dropped_names(checkpoint, wrapper)}",
                    stacklevel=3,
                )
            return cast("object", inner)
    return checkpoint


def _dropped_names(checkpoint: dict[object, object], wrapper: str) -> str:
    """The other entries' names, bounded and escaped: the file chooses them."""
    others = [key for key in checkpoint if key != wrapper]
    # String keys only: printing any other key can build a huge message out of a small file.
    names = [repr(key[:_NAME_LENGTH]) for key in others if isinstance(key, str)][:_NAMES_SHOWN]
    if len(names) < len(others):
        names.append(f"{len(others) - len(names)} more")
    return ", ".join(names)


def _named_tensors(torch: Any, loaded: object, source: Path) -> dict[str, Any]:
    state = cast("dict[object, object]", loaded) if isinstance(loaded, dict) else {}
    if not state or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in state.items()
    ):
        raise ValueError(
            f"{source.name} does not hold named tensors only; save the model's state_dict() and "
            "convert that."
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
                f"{source.name}: tensor {sanitize_terminal_text(name)!r} is sparse, nested, "
                "quantized, complex128 or not on the CPU, which .safetensors cannot hold."
            )
        # Through the classes: the file can set instance attributes that shadow the methods.
        if torch.UntypedStorage.resizable(torch.Tensor.untyped_storage(value)):
            raise ValueError(_unwritten(source))
    # Fresh tensor objects, so nothing the file set on one is used from here on.
    return {name: torch.Tensor.detach(value) for name, value in named.items()}
