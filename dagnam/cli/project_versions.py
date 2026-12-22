"""The ``projects versions`` command handlers, and the page flags project lists share."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import TYPE_CHECKING

from dagnam.cli.common import print_json

if TYPE_CHECKING:
    from dagnam._types import JsonObject, JsonValue
    from dagnam.cli.common import SubParsersAction


def read_pages(fetch: Callable[[str | None], JsonObject], args: argparse.Namespace) -> JsonObject:
    """The one page asked for, or every page under ``--all``."""
    import dagnam

    if not args.all:
        return fetch(args.cursor)
    items: list[JsonValue] = [*dagnam.iter_items(fetch)]
    return {"items": items, "total": len(items), "next_cursor": None}


def add_page_args(command: argparse.ArgumentParser) -> None:
    """``--limit``, and ``--cursor`` for one page or ``--all`` for every page."""
    command.add_argument("--limit", type=int, default=20, help="Results per page (default: 20).")
    where = command.add_mutually_exclusive_group()
    where.add_argument("--cursor", help="Start after this next_cursor of an earlier page.")
    where.add_argument("--all", action="store_true", help="Read every page.")


def cmd_projects_versions_list(args: argparse.Namespace) -> None:
    import dagnam

    if args.all:

        def fetch(cursor: str | None) -> JsonObject:
            return dagnam.projects.list_versions(args.project_id, limit=args.limit, cursor=cursor)

        print_json({"items": [*dagnam.iter_items(fetch)], "next_cursor": None})
        return
    result = dagnam.projects.list_versions(args.project_id, limit=args.limit, cursor=args.cursor)
    print_json(result)


def cmd_projects_versions_get(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.get_version(args.project_id, args.version_id)
    print_json(result)


def cmd_projects_versions_compare(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.compare_versions(args.project_id, args.version_a, args.version_b)
    print_json(result)


def cmd_projects_versions_restore(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.restore_version(args.project_id, args.version_id)
    print_json(result)


def cmd_projects_versions_delete(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.projects.delete_version(args.project_id, args.version_id)
    print(f"Deleted version {args.version_id}")


def cmd_projects_versions_latest(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.latest_version(args.project_id)
    print_json(result)


def register_project_versions(project_sub: SubParsersAction) -> None:
    """Register the nested ``projects versions …`` command group."""
    versions = project_sub.add_parser(
        "versions",
        help="Manage project architecture versions.",
        description="List, inspect, compare, restore, and delete project versions.",
    )
    versions_sub = versions.add_subparsers(dest="versions_command", required=True)

    v_list = versions_sub.add_parser(
        "list", help="List versions.", description="List a project's architecture versions."
    )
    v_list.add_argument("project_id", help="ID of the project.")
    add_page_args(v_list)
    v_list.set_defaults(func=cmd_projects_versions_list)

    v_get = versions_sub.add_parser(
        "get", help="Show a version.", description="Show one architecture version."
    )
    v_get.add_argument("project_id", help="ID of the project.")
    v_get.add_argument("version_id", help="ID of the version.")
    v_get.set_defaults(func=cmd_projects_versions_get)

    v_cmp = versions_sub.add_parser(
        "compare", help="Compare two versions.", description="Compare two architecture versions."
    )
    v_cmp.add_argument("project_id", help="ID of the project.")
    v_cmp.add_argument("version_a", help="First version ID.")
    v_cmp.add_argument("version_b", help="Second version ID.")
    v_cmp.set_defaults(func=cmd_projects_versions_compare)

    v_restore = versions_sub.add_parser(
        "restore", help="Restore a version.", description="Restore a project to a prior version."
    )
    v_restore.add_argument("project_id", help="ID of the project.")
    v_restore.add_argument("version_id", help="ID of the version to restore.")
    v_restore.set_defaults(func=cmd_projects_versions_restore)

    v_delete = versions_sub.add_parser(
        "delete", help="Delete a version.", description="Delete one architecture version."
    )
    v_delete.add_argument("project_id", help="ID of the project.")
    v_delete.add_argument("version_id", help="ID of the version to delete.")
    v_delete.set_defaults(func=cmd_projects_versions_delete)

    v_latest = versions_sub.add_parser(
        "latest", help="Show the latest version.", description="Show the current (latest) version."
    )
    v_latest.add_argument("project_id", help="ID of the project.")
    v_latest.set_defaults(func=cmd_projects_versions_latest)
