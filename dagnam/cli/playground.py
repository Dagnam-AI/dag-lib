"""The ``playground`` command handlers: saved Playground sessions."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from dagnam.cli.common import print_json
from dagnam.cli.project_versions import add_page_args, read_pages

if TYPE_CHECKING:
    from dagnam._types import JsonObject
    from dagnam.cli.common import SubParsersAction


def cmd_playground_list(args: argparse.Namespace) -> None:
    import dagnam

    def fetch(cursor: str | None) -> JsonObject:
        return dagnam.playground.list_sessions(
            deployment_id=args.deployment_id, mine=args.mine, limit=args.limit, cursor=cursor
        )

    print_json(read_pages(fetch, args))


def cmd_playground_get(args: argparse.Namespace) -> None:
    import dagnam

    print_json(dagnam.playground.get_session(args.session_id))


def cmd_playground_delete(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.playground.delete_session(args.session_id)
    print(f"Deleted session {args.session_id}.")


def register_playground(subparsers: SubParsersAction) -> None:
    """Register the ``playground`` command group on the top-level subparsers."""
    playground = subparsers.add_parser(
        "playground",
        help="Read and delete saved Playground sessions.",
        description="Sessions saved in the Playground against your deployments.",
    )
    sub = playground.add_subparsers(dest="playground_command", required=True)

    listed = sub.add_parser(
        "list", help="List sessions.", description="List the sessions you can read."
    )
    listed.add_argument("--deployment-id", help="Only this deployment's sessions.")
    listed.add_argument(
        "--mine", action="store_const", const=True, help="Only the sessions you saved."
    )
    add_page_args(listed)
    listed.set_defaults(func=cmd_playground_list)

    for name, handler, short_help in (
        ("get", cmd_playground_get, "Show a session."),
        ("delete", cmd_playground_delete, "Delete a session."),
    ):
        command = sub.add_parser(name, help=short_help, description=short_help)
        command.add_argument("session_id", help="ID of the session.")
        command.set_defaults(func=handler)
