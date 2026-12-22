"""List workspaces and public plans."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING

import dagnam
from dagnam.cli.presentation import emit_result

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def show_page(args: argparse.Namespace) -> None:
    page = args.fetch()
    emit_result(
        page,
        output=None,
        json_stdout=args.json,
        render_human=lambda value: json.dumps(value, indent=2, ensure_ascii=False),
    )


def register_workspace(subparsers: SubParsersAction) -> None:
    workspace = subparsers.add_parser("workspace", help="Inspect workspace membership.")
    listing = workspace.add_subparsers(required=True).add_parser(
        "list", help="List your workspaces."
    )
    plans = subparsers.add_parser("plans", help="List public plans.")
    for parser, fetch in (
        (listing, lambda: dagnam.account.workspaces()),
        (plans, lambda: dagnam.account.plans()),
    ):
        parser.add_argument("--json", action="store_true")
        parser.set_defaults(func=show_page, fetch=fetch)
