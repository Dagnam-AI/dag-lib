"""Dataset roles, version and run commands."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

import dagnam
from dagnam._core.pagination import iter_items
from dagnam._types import JsonObject
from dagnam.cli.common import error, load_json_arg, print_json

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def _runs(args: argparse.Namespace) -> None:
    def fetch(cursor: str | None) -> JsonObject:
        return dagnam.datasets.runs(args.dataset_id, cursor=cursor)

    print_json(
        {"items": list(iter_items(fetch)), "next_cursor": None} if args.all else fetch(args.cursor)
    )


def _run(args: argparse.Namespace) -> None:
    dataset, version = args.dataset_id, args.version_id
    if args.dataset_command == "reports":

        def fetch(cursor: str | None) -> JsonObject:
            return dagnam.datasets.list_version_reports(dataset, version, cursor=cursor)

        print_json(
            {"items": list(iter_items(fetch)), "next_cursor": None}
            if args.all
            else fetch(args.cursor)
        )
        return
    if args.dataset_command == "scan-pii":
        op = dagnam.datasets.scan_pii(dataset, version)
    else:
        values = load_json_arg(args.values)
        if not isinstance(values, dict):
            error("Expected a JSON object keyed by split name")
        if args.dataset_command == "split-by-ratio":
            ratios: dict[str, float] = {}
            for key, value in values.items():
                if type(value) not in (int, float):
                    error("Ratios must be numbers")
                ratios[str(key)] = float(value)
            print_json(dagnam.datasets.split_by_ratio(dataset, version, ratios, seed=args.seed))
            return
        rows: dict[str, list[int]] = {}
        for key, value in values.items():
            if not isinstance(value, list) or not all(type(i) is int for i in value):
                error("Memberships must be arrays of row numbers")
            rows[str(key)] = list(value)
        op = dagnam.datasets.create_explicit_splits(dataset, version, rows)
    print_json(op.initial() if args.no_wait else op.wait().result())


def _roles(args: argparse.Namespace) -> None:
    column_roles: dict[str, str] = {}
    for item in args.set:
        column, sep, role = item.partition("=")
        if not sep or not column:
            error(f"Invalid --set value {item!r}; expected col=role.")
        column_roles[column] = role
    print_json(
        dagnam.update_dataset_roles(
            args.dataset_id,
            column_roles,
            task_type_hint=args.task_type_hint,
            roles_version=args.roles_version,
        )
    )


def register_operations(commands: SubParsersAction) -> None:
    roles = commands.add_parser(
        "roles",
        help="Set dataset column roles.",
        description="Assign per-column roles (and an optional task-type hint) for a dataset.",
    )
    roles.add_argument("dataset_id", help="ID of the dataset.")
    roles.add_argument(
        "--set",
        action="append",
        required=True,
        metavar="COL=ROLE",
        help="Assign a column role, e.g. --set species=target (repeatable).",
    )
    roles.add_argument("--task-type-hint", help="Optional task-type hint (e.g. classification).")
    roles.add_argument(
        "--roles-version",
        type=int,
        help="The roles_version you looked at (see `dataset info`); a later save refuses yours.",
    )
    roles.set_defaults(func=_roles)
    for name in ("scan-pii", "split-by-ratio", "split-explicit", "reports"):
        command = commands.add_parser(name)
        command.add_argument("dataset_id")
        command.add_argument("version_id")
        if name.startswith("split-"):
            command.add_argument("values", help="Split names and fractions or row arrays as JSON")
        if name == "split-by-ratio":
            command.add_argument("--seed", type=int)
        elif name == "reports":
            group = command.add_mutually_exclusive_group()
            group.add_argument("--cursor")
            group.add_argument("--all", action="store_true")
        else:
            command.add_argument("--no-wait", action="store_true")
        command.set_defaults(func=_run)
    runs = commands.add_parser(
        "runs",
        help="List the training runs that read a dataset.",
        description="List your workspace's training runs that read a dataset, newest first.",
    )
    runs.add_argument("dataset_id", help="ID of the dataset.")
    pages = runs.add_mutually_exclusive_group()
    pages.add_argument("--cursor")
    pages.add_argument("--all", action="store_true")
    runs.set_defaults(func=_runs)
