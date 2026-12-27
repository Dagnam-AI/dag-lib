"""Checkpoint command handlers."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from dagnam.cli.common import (
    add_collection_output_args,
    add_run_start_args,
    confirm_or_abort,
    error,
    human_size,
    print_json,
    print_next_step,
)
from dagnam.cli.presentation import (
    Column,
    emit_result,
    render_table,
    sanitize_terminal_text,
)

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def _numeric_json_value(value: object, default: int = 0) -> int | float:
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        return value
    return default


def cmd_checkpoint_list(args: argparse.Namespace) -> None:
    from dagnam._core.auth import get_api_key, get_api_url
    from dagnam._core.client import DagnamClient

    client = DagnamClient(get_api_url(), get_api_key())
    checkpoints = client.list_checkpoints(args.job_id)

    emit_result(
        checkpoints,
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_render_checkpoints,
    )


def _render_checkpoints(result: object) -> str:
    checkpoints = result if isinstance(result, list) else []
    if not checkpoints:
        return "No checkpoints found."
    rows = [
        {
            **checkpoint,
            "size": human_size(_numeric_json_value(checkpoint.get("size_bytes"))),
        }
        for checkpoint in checkpoints
        if isinstance(checkpoint, dict)
    ]
    return render_table(
        (
            Column("ID", "id", 40),
            Column("Epoch", "epoch", 6, "right"),
            Column("Step", "step", 8, "right"),
            Column("Best", "is_best", 6),
            Column("Final", "is_final", 6),
            Column("Size", "size", 10, "right"),
        ),
        rows,
    )


def cmd_checkpoint_download(args: argparse.Namespace) -> None:
    import dagnam

    checkpoint_id = None if args.checkpoint_id in (None, "latest", "best") else args.checkpoint_id
    prefer_best = args.checkpoint_id == "best"
    if args.output_dir:
        cache_dir = Path(args.output_dir)
        if prefer_best:
            path = dagnam.download_checkpoint(
                args.job_id, checkpoint_id, cache_dir=cache_dir, prefer_best=True
            )
        else:
            path = dagnam.download_checkpoint(args.job_id, checkpoint_id, cache_dir=cache_dir)
    elif prefer_best:
        path = dagnam.download_checkpoint(args.job_id, checkpoint_id, prefer_best=True)
    else:
        path = dagnam.download_checkpoint(args.job_id, checkpoint_id)
    print(str(path))


# The platform's time limit for an export given none.
_DEFAULT_EXPORT_SECONDS = 900


def cmd_checkpoint_export(args: argparse.Namespace) -> None:
    import dagnam

    if not args.yes and not sys.stdin.isatty():
        error("Not started: run this in a terminal to confirm the price, or add --yes.")
    quote = dagnam.continue_quote(args.job_id)
    limit = args.max_duration_seconds
    print(
        sanitize_terminal_text(
            f"{quote.get('display_name')} ({quote.get('class')} x{quote.get('gpu_count')}):"
            f" {quote.get('credits_per_hour')} credits per hour, billed for the time it takes"
            f", at most {_DEFAULT_EXPORT_SECONDS if limit is None else limit} s."
        ),
        file=sys.stderr,
        flush=True,
    )
    rate = quote.get("rate_id")
    if not isinstance(rate, str):
        error("Not started: the platform named no rate for this price.")
    confirm_or_abort("Start this export at the price above?", assume_yes=args.yes)
    try:
        job = dagnam.export_checkpoint(
            args.job_id,
            args.checkpoint_id,
            rate_id=rate,
            max_duration_seconds=limit,
            max_credits=args.max_credits,
            clear_max_credits=args.no_max_credits,
            idempotency_key=args.idempotency_key,
        )
    except dagnam.APIError as exc:
        if exc.code == "idempotency_mismatch":  # the key has a run; the price or a flag moved
            exc.add_note(
                "A run already exists for this idempotency key. Find it with"
                " `dagnam training list` before you start another export."
            )
        raise
    print_json(job)
    print_next_step(f"dagnam training save-model {job.get('id') or '<job-id>'}")


def register_checkpoint(subparsers: SubParsersAction) -> None:
    """Register the ``checkpoint`` command group on the top-level subparsers."""
    checkpoint = subparsers.add_parser(
        "checkpoint",
        help="List, download and export training checkpoints.",
        description="List, download or export checkpoints of a training job.",
    )
    checkpoint_sub = checkpoint.add_subparsers(dest="checkpoint_command", required=True)
    checkpoint_list = checkpoint_sub.add_parser(
        "list", help="List checkpoints.", description="List checkpoints for a job."
    )
    checkpoint_list.add_argument("job_id", help="ID of the training job.")
    add_collection_output_args(checkpoint_list)
    checkpoint_list.set_defaults(func=cmd_checkpoint_list)
    checkpoint_download = checkpoint_sub.add_parser(
        "download", help="Download a checkpoint.", description="Download a job checkpoint."
    )
    checkpoint_download.add_argument("job_id", help="ID of the training job.")
    checkpoint_download.add_argument(
        "checkpoint_id",
        nargs="?",
        default=None,
        help="Checkpoint ID (default: latest).",
    )
    checkpoint_download.add_argument(
        "--output-dir", help="Cache the downloaded checkpoint under this directory."
    )
    checkpoint_download.set_defaults(func=cmd_checkpoint_download)
    checkpoint_export = checkpoint_sub.add_parser(
        "export",
        help="Make a final model from a checkpoint.",
        description=(
            "Start a run that trains nothing and only turns one checkpoint into a final model. "
            "It costs credits: the price is printed and you confirm it first."
        ),
    )
    checkpoint_export.add_argument("job_id", help="ID of the training job.")
    checkpoint_export.add_argument("checkpoint_id", help="ID of the checkpoint.")
    checkpoint_export.add_argument(
        "--max-duration-seconds",
        type=int,
        help=f"Time limit, 1 to 86400 (default: {_DEFAULT_EXPORT_SECONDS}).",
    )
    checkpoint_export.add_argument(
        "--yes", action="store_true", help="Start without asking for confirmation."
    )
    add_run_start_args(checkpoint_export)
    checkpoint_export.set_defaults(func=cmd_checkpoint_export)
