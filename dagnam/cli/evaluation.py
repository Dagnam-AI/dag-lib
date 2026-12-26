"""``dagnam evaluate`` and ``dagnam evaluations``: score a model on the platform."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING, Any

from dagnam._types import JsonObject
from dagnam.cli.common import (
    add_collection_output_args,
    confirm_or_abort,
    error,
    print_json,
    print_next_step,
    write_json_file,
)
from dagnam.cli.presentation import Column, emit_result, render_table, sanitize_terminal_text
from dagnam.resources import foundation
from dagnam.resources.compute import format_option, pick

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def _objects(value: object) -> list[JsonObject]:
    """The objects of a served list; anything else is left out."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _render_scorers(result: object) -> str:
    data: JsonObject = result if isinstance(result, dict) else {}
    offered = _objects(data.get("offered"))
    lines = ["Offered scorers:" if offered else "No scorer can score this model on this split."]
    for row in offered:
        params = ", ".join(
            f"{param.get('name')}={param.get('default')}" for param in _objects(row.get("params"))
        )
        lines.append(f"  {row.get('key')}" + (f"  ({params})" if params else ""))
    refused = _objects(data.get("not_offered"))
    if refused:
        lines.append("Not offered:")
        for row in refused:
            missing = row.get("missing")
            if isinstance(missing, list) and missing:
                why = f"needs {', '.join(map(str, missing))}"
            else:
                why = str(row.get("reason") or "-")
            lines.append(f"  {row.get('key')}  {why}")
    if offered:
        lines.append("To score, add --project ID and --scorer KEY (repeatable).")
    return sanitize_terminal_text("\n".join(lines))


def _number(value: object) -> str:
    return f"{value:.6g}" if isinstance(value, int | float) else "-"


def _render_run(result: object) -> str:
    data: JsonObject = result if isinstance(result, dict) else {}
    head = sanitize_terminal_text(
        f"Evaluation run {data.get('run_id', '-')}\n"
        f"Training job: {data.get('training_job_id', '-')}\n"
        f"Split: {data.get('dataset_split', '-')}"
    )
    rows: list[dict[str, object]] = []
    for item in _objects(data.get("results")):
        low, high = item.get("interval_low"), item.get("interval_high")
        rows.append(
            {
                **item,
                "role": item.get("role") or "-",
                "value": _number(item.get("value")),
                "interval": "-" if low is None else f"{_number(low)} to {_number(high)}",
            }
        )
    skipped = [
        f"  {item.get('key')}  {item.get('reason')}"
        for item in _objects(data.get("scorers_absent"))
    ]
    absent = sanitize_terminal_text("\n".join(["\nNot scored:", *skipped])) if skipped else ""
    if not rows:
        return f"{head}\nNo scores{'' if skipped else ' yet'}.{absent}"
    table = render_table(
        (
            Column("Role", "role", 8),
            Column("Scorer", "scorer_key", 24),
            Column("Value", "value", 12, "right"),
            Column("95% interval", "interval", 26),
            Column("Samples", "sample_count", 10, "right"),
        ),
        rows,
    )
    return f"{head}\n{table}{absent}"


def cmd_evaluate(args: argparse.Namespace) -> None:
    """With no ``--scorer``, list what applies; with some, price, confirm and start."""
    if not args.scorer_keys:
        emit_result(
            foundation.list_scorers(args.subject, args.dataset_version, args.split),
            output=args.output,
            json_stdout=args.json or args.verbose,
            render_human=_render_scorers,
        )
        return
    if not args.project:
        error("Scoring needs --project: the project the run is recorded in.")
    if not args.yes and not sys.stdin.isatty():
        error("Not started: run this in a terminal to confirm the price, or add --yes.")

    request: dict[str, Any] = {
        "project_id": args.project,
        "subject": args.subject,
        "baseline": args.baseline,
        "dataset_version_id": args.dataset_version,
        "dataset_split": args.split,
        "scorer_keys": args.scorer_keys,
        "max_examples": args.max_examples,
        "confirm_resource_warning": args.confirm_resource_warning,
    }
    row = pick(foundation.evaluation_compute_options(**request), None)
    print(sanitize_terminal_text(format_option(row)), file=sys.stderr, flush=True)
    rate = row.get("rate_id")
    if not isinstance(rate, str):
        error("No current rate. Run the command again.")
    confirm_or_abort("Start this evaluation at the price above?", assume_yes=args.yes)
    result = foundation.evaluate(**request, rate_id=rate)
    # Printed first: the run is started and charged, and the write can fail.
    print_json(result)
    if args.output:
        write_json_file(args.output, result)
    print_next_step(f"dagnam evaluations show {result.get('run_id') or '<run-id>'}")


def cmd_evaluations_show(args: argparse.Namespace) -> None:
    emit_result(
        foundation.get_evaluation(args.run_id),
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_render_run,
    )


def cmd_evaluations_predictions(args: argparse.Namespace) -> None:
    print(foundation.download_predictions(args.run_id, args.output_dir))


def register_evaluation(subparsers: SubParsersAction) -> None:
    """Register the ``evaluate`` and ``evaluations`` commands."""
    evaluate = subparsers.add_parser(
        "evaluate",
        help="Score a model on a dataset split.",
        description=(
            "Without --scorer, list the scorers that apply and stop. With --scorer, show the "
            "price, ask, and start the evaluation."
        ),
    )
    subject = evaluate.add_mutually_exclusive_group(required=True)
    for flag, ref, what in (
        ("--version", foundation.VersionRef, "A model version of your registry."),
        ("--catalogue", foundation.CatalogueRef, "A base model of the catalogue."),
        ("--run", foundation.RunRef, "A completed training run of a design."),
    ):
        subject.add_argument(flag, dest="subject", type=ref, metavar="ID", help=what)
    evaluate.add_argument("--dataset-version", required=True, metavar="ID")
    evaluate.add_argument("--split", default="test", help="Dataset split (default: test).")
    evaluate.add_argument(
        "--scorer",
        action="append",
        dest="scorer_keys",
        metavar="KEY",
        help="Scorer to run, such as accuracy@1 (repeatable).",
    )
    evaluate.add_argument("--project", metavar="ID", help="Project of the run; needed to score.")
    evaluate.add_argument(
        "--baseline-version",
        dest="baseline",
        type=foundation.VersionRef,
        metavar="ID",
        help="A second model version to compare with.",
    )
    evaluate.add_argument(
        "--max-examples", type=int, help="Score a random sample of N rows (fixed seed)."
    )
    evaluate.add_argument("--confirm-resource-warning", action="store_true")
    evaluate.add_argument("--yes", action="store_true", help="Start without asking.")
    add_collection_output_args(evaluate)
    evaluate.set_defaults(func=cmd_evaluate)

    evaluations = subparsers.add_parser(
        "evaluations", help="Read evaluation runs.", description="Read evaluation runs."
    )
    commands = evaluations.add_subparsers(dest="evaluations_command", required=True)
    predictions = commands.add_parser(
        "predictions", help="Download a run's predictions (JSON lines)."
    )
    predictions.add_argument("run_id", help="ID of the evaluation run.")
    predictions.add_argument(
        "--output-dir", default=".", help="Directory to save into (default: current directory)."
    )
    predictions.set_defaults(func=cmd_evaluations_predictions)
    show = commands.add_parser("show", help="Show a run and its scores.")
    show.add_argument("run_id", help="ID of the evaluation run.")
    add_collection_output_args(show)
    show.set_defaults(func=cmd_evaluations_show)
