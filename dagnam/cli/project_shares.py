"""The ``projects shares`` command handlers."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from dagnam.cli.common import print_json

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def cmd_projects_shares_list(args: argparse.Namespace) -> None:
    import dagnam

    print_json(dagnam.projects.list_shares(args.project_id))


def cmd_projects_shares_revoke(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.projects.revoke_share(args.project_id, args.share_id)
    print(f"Revoked share link {args.share_id}.")


def register_project_shares(project_sub: SubParsersAction) -> None:
    """Register the nested ``projects shares …`` command group."""
    shares = project_sub.add_parser(
        "shares",
        help="List and revoke a project's share links.",
        description="Public links that show a project's architecture to anyone who holds them.",
    )
    shares_sub = shares.add_subparsers(dest="shares_command", required=True)

    listed = shares_sub.add_parser(
        "list", help="List share links.", description="List a project's share links."
    )
    listed.add_argument("project_id", help="ID of the project.")
    listed.set_defaults(func=cmd_projects_shares_list)

    revoke = shares_sub.add_parser(
        "revoke", help="Revoke a share link.", description="Stop a share link working, for good."
    )
    revoke.add_argument("project_id", help="ID of the project.")
    revoke.add_argument("share_id", help="ID of the share link, from 'shares list'.")
    revoke.set_defaults(func=cmd_projects_shares_revoke)
