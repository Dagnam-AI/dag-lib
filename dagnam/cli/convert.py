"""``dagnam convert-to-safetensors``: rewrite a PyTorch checkpoint locally."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from dagnam._core.text import sanitize_terminal_text
from dagnam.cli.common import error, print_json
from dagnam.resources import convert

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def cmd_convert(args: argparse.Namespace) -> None:
    try:
        destination, tensors = convert.convert_checkpoint(
            args.src, args.out, overwrite=args.overwrite
        )
    except (ImportError, MemoryError, OSError, RuntimeError, ValueError) as exc:
        # Each says what to do about it; the CLI's fallback would hide the sentence.
        error(sanitize_terminal_text(str(exc)) or type(exc).__name__)
    if args.json:
        print_json({"source": args.src, "destination": str(destination), "tensors": tensors})
    else:
        print(f"Wrote {tensors} tensors to {destination}")


def register_convert(subparsers: SubParsersAction) -> None:
    """Register ``convert-to-safetensors`` on the top-level subparsers."""
    command = subparsers.add_parser(
        "convert-to-safetensors",
        help="Convert a PyTorch checkpoint to .safetensors.",
        description=(
            "Convert a .pt, .pth, .bin or .ckpt state dict to .safetensors, on this machine. "
            "The file is read with torch.load(weights_only=True), in a separate process. A crafted "
            "checkpoint cannot put your program's memory or credentials in the output, but it can "
            "put this computer's Python install paths there, which may include your account name. "
            ".pkl and .h5 are refused, and "
            "so is a checkpoint saved before torch 1.6 (if you trust it, re-save it with a current torch). "
            "Needs: pip install 'dagnam[convert]' (torch 2.15 or newer)."
        ),
    )
    command.add_argument("src", help="Checkpoint to convert.")
    command.add_argument("--out", help="File to write (default: SRC with .safetensors).")
    command.add_argument("--overwrite", action="store_true", help="Replace an existing file.")
    command.add_argument("--json", action="store_true", help="Print the result as JSON.")
    command.set_defaults(func=cmd_convert)
