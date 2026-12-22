"""Turn a PyTorch checkpoint into ``.safetensors``, locally: no request, no credential.

The platform takes ``.safetensors`` and ``.onnx`` weights only. A checkpoint is a pickle, and
loading a pickle can run code, so it is read with ``torch.load(weights_only=True)`` and nothing
else: what that loader refuses is refused here, with no way round it.
"""

from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from typing import Any, cast

_CHECKPOINT_SUFFIXES = frozenset({".pt", ".pth", ".bin", ".ckpt"})


def convert_to_safetensors(
    src: str | os.PathLike[str],
    dest: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Convert a ``.pt``, ``.pth``, ``.bin`` or ``.ckpt`` state dict to ``.safetensors``.

    Needs ``pip install 'dagnam[convert]'``.

    Args:
        src: the checkpoint: named tensors, or a dict holding them under ``state_dict``.
        dest: the file to write. Defaults to ``src`` with the ``.safetensors`` suffix.
        overwrite: replace ``dest`` when it exists.

    Returns:
        The path written.

    Raises:
        ValueError: another format (``.pkl`` and ``.h5`` among them), a file the weights-only
            loader refuses, or contents that are not named tensors.
        FileExistsError: ``dest`` exists and ``overwrite`` is false.
        ImportError: the ``convert`` extra is not installed.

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
    if target.resolve() == source.resolve():
        raise ValueError("The destination is the source file; choose another path.")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True (--overwrite) to replace it.")
    # Imported here: ``import dagnam`` must never need torch.
    try:
        torch = cast("Any", import_module("torch"))
        safetensors_torch = cast("Any", import_module("safetensors.torch"))
    except ImportError as exc:
        raise ImportError(
            "Converting a checkpoint needs torch and safetensors. "
            "Install with: pip install 'dagnam[convert]'"
        ) from exc
    try:
        loaded: object = torch.load(source, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as exc:
        raise ValueError(
            f"{source.name} was refused by the weights-only loader: it is damaged, or holds more "
            "than tensors and plain values."
        ) from exc
    if isinstance(loaded, dict):
        checkpoint = cast("dict[object, object]", loaded)
        loaded = checkpoint.get("state_dict", checkpoint)
    state = cast("dict[object, object]", loaded) if isinstance(loaded, dict) else {}
    if not state or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in state.items()
    ):
        raise ValueError(
            f"{source.name} does not hold named tensors only; save the model's state_dict() and "
            "convert that."
        )
    # safetensors refuses views and tensors sharing memory, so each gets its own contiguous copy.
    # ponytail: tied weights are written twice; keep one and record the alias if size matters.
    tensors = {name: cast("Any", value).contiguous().clone() for name, value in state.items()}
    # Written beside the destination and moved over it, so a failure leaves the old file whole.
    with TemporaryDirectory(dir=target.parent) as scratch:
        partial = Path(scratch) / target.name
        safetensors_torch.save_file(tensors, partial)
        os.replace(partial, target)
    return target, len(tensors)
