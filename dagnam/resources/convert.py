"""Turn a PyTorch checkpoint into ``.safetensors``, locally: no request, no credential.

The platform takes ``.safetensors`` and ``.onnx`` weights only. A checkpoint is a pickle, and
loading a pickle can run code, so it is read with ``torch.load(weights_only=True)`` and nothing
else: what that loader refuses is refused here, with no way round it.

A crafted file can still choose what that loader reads, memory nobody wrote included. So the file
is read in a separate process, given only a few environment variables (where libraries and
temporary files are, and two thread settings). A crafted checkpoint cannot put your program's
memory or credentials in the output, but it can put this computer's Python install paths there,
which may include your account name. Only the zip format is read; the one
before torch 1.6 is refused. The size of what is written is bounded by the size of the file read;
the memory the load itself takes is not, since a crafted file can declare more than it holds.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from typing import TYPE_CHECKING, Any, cast
import warnings

from dagnam._core.text import sanitize_terminal_text
from dagnam.resources._convert_worker import OUTPUT, TORCH_FLOOR

if TYPE_CHECKING:
    from collections.abc import Generator

__all__ = ["TORCH_FLOOR", "convert_checkpoint", "convert_to_safetensors"]

_CHECKPOINT_SUFFIXES = frozenset({".pt", ".pth", ".bin", ".ckpt"})
# The first bytes by which ``torch.load`` itself picks its zip reader over the legacy one.
_ZIP_MAGIC = b"PK\x03\x04"
_WORKER = Path(__file__).with_name("_convert_worker.py")
# All the environment the reading process gets: what finds libraries and temporary folders, and
# two settings some torch installs need.
_CHILD_ENV = (
    "PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "SYSTEMROOT",
    "TMPDIR",
    "TEMP",
    "TMP",
    "KMP_DUPLICATE_LIB_OK",
    "OMP_NUM_THREADS",
)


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
            zip-format (saved before torch 1.6), a file the weights-only loader refuses, contents
            that are not named dense tensors, tensors far larger together than the file, or the
            process reading it stopped.
        FileExistsError: ``dest`` exists and ``overwrite`` is false.
        ImportError: the ``convert`` extra is not installed, or torch is older than 2.15.
        MemoryError: the file did not fit in memory.
        RuntimeError: there is no Python interpreter to start, as in a frozen application.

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
    if not sys.executable or getattr(sys, "frozen", False):
        raise RuntimeError(
            "Converting a checkpoint starts a new Python process, which this packaged application "
            "cannot. Run dagnam convert-to-safetensors from a Python installation."
        )
    # The output is written beside the destination and moved over it, so a failure leaves the old
    # file whole.
    with (
        _unwinding_on_sigterm(),
        source.open("rb") as handle,
        TemporaryDirectory(dir=target.parent) as scratch,
    ):
        # The first bytes, not ``zipfile.is_zipfile``: that accepts a legacy file with a zip appended.
        if handle.read(len(_ZIP_MAGIC)) != _ZIP_MAGIC:
            raise ValueError(
                f"{source.name} is not a zip-format checkpoint: it was saved before torch 1.6, or "
                "is damaged, and is not loaded. If you trust where it came from, re-save it with a "
                "current torch version (torch.load, then torch.save) and convert that file."
            )
        # A new program, never a fork and never this process: see the module docstring. It gets
        # the open file, so the path cannot be swapped, and never the path itself.
        done = subprocess.run(  # noqa: S603 - this interpreter and our own script, no shell
            [
                sys.executable,
                "-I",
                str(_WORKER),
                # Relative entries would import a ``torch.py`` from the current folder.
                # ``str``: some programs put ``Path`` objects on ``sys.path``.
                json.dumps([str(path) for path in sys.path if os.path.isabs(path)]),
            ],
            stdin=handle,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=scratch,
            env={name: os.environ[name] for name in _CHILD_ENV if name in os.environ},
            check=False,
        )
        reply = _reply(done.returncode, done.stdout, source)
        if reply.get("dropped") is not None:
            warnings.warn(
                f"Not written, only {reply.get('wrapper')!r} is converted: "
                f"{sanitize_terminal_text(reply['dropped'])}",
                stacklevel=3,
            )
        _publish(Path(scratch) / OUTPUT, target, overwrite=overwrite)
    return target, reply["tensors"]


def _publish(written: Path, target: Path, *, overwrite: bool) -> None:
    """Move ``written`` to ``target``; without ``overwrite``, never over a file made meanwhile."""
    if overwrite:
        os.replace(written, target)
        return
    # The exclusive create claims the name; a hard link would not work on every file system.
    try:
        os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    except FileExistsError:
        raise FileExistsError(
            f"{target} exists; pass overwrite=True (--overwrite) to replace it."
        ) from None
    try:
        os.replace(written, target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


@contextmanager
def _unwinding_on_sigterm() -> Generator[None]:
    """Make SIGTERM raise, so the reading process is killed and the scratch folder removed.

    Only where nothing else handles it: a handler of the caller's is left alone, and only the
    main thread can set one.
    """
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL
    ):
        yield
        return

    def stop(number: int, _frame: object) -> None:
        raise SystemExit(128 + number)

    signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _reply(returncode: int, output: bytes, source: Path) -> dict[str, Any]:
    """The reading process's last line, raising what it reports."""
    try:
        parsed: object = json.loads(output.splitlines()[-1]) if returncode == 0 else None
    except (IndexError, ValueError):
        parsed = None
    reply = cast("dict[str, Any]", parsed) if isinstance(parsed, dict) else {}
    if "error" in reply:
        kinds = {"ImportError": ImportError, "MemoryError": MemoryError}
        message = sanitize_terminal_text(reply.get("message"))
        if reply["error"] != "ImportError":
            message = f"{source.name}: {message}"
        raise kinds.get(str(reply["error"]), ValueError)(message)
    if not isinstance(reply.get("tensors"), int):
        raise ValueError(
            f"{source.name} was not converted: the process reading it stopped (exit {returncode}). "
            "The file may be damaged, or memory or disk space ran out."
        )
    return reply
