"""Project command handlers."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from dagnam.cli.common import (
    add_collection_output_args,
    confirm_destructive,
    error,
    format_local,
    load_json_arg,
    print_json,
    print_next_step,
    write_json_file,
)
from dagnam.cli.presentation import Column, emit_result, render_table
from dagnam.cli.project_versions import add_page_args, register_project_versions

if TYPE_CHECKING:
    from dagnam._types import JsonObject, JsonValue
    from dagnam.cli.common import SubParsersAction


def _collection_items(result: object) -> list[object]:
    if isinstance(result, dict):
        items = result.get("items")
        return items if isinstance(items, list) else []
    return result if isinstance(result, list) else []


def _render_projects(result: object) -> str:
    items = _collection_items(result)
    if not items:
        return "No projects found."
    rows: list[dict[str, object]] = []
    for item in items:
        project = item if isinstance(item, dict) else {}
        rows.append(
            {
                **project,
                "title": project.get("title") or project.get("name") or "-",
                "status": project.get("status") or "-",
                "version": project.get("latest_version_number") or "-",
                "updated": format_local(project.get("updated_at")),
            }
        )
    table = render_table(
        (
            Column("ID", "id", 36),
            Column("Title", "title", 32),
            Column("Status", "status", 10),
            Column("Version", "version", 10),
            Column("Updated", "updated", 10),
        ),
        rows,
    )
    return f"{table}\n{_cursor_footer(result)}"


def _print_project_summary_text(result: object) -> str:
    project = result if isinstance(result, dict) else {}
    project_id = project.get("id") or "-"
    title = project.get("title") or project.get("name") or "-"
    return "\n".join(
        (
            f"Project {project_id}",
            f"Title: {title}",
            f"Status: {project.get('status') or '-'}",
            f"Framework: {project.get('framework') or '-'}",
            f"Latest version: {project.get('latest_version_number') or '-'}",
            f"Updated: {format_local(project.get('updated_at'))}",
        )
    )


def _render_architecture(result: object) -> str:
    data = result if isinstance(result, dict) else {}
    version_id = data.get("version_id") or data.get("id")
    version_number = data.get("version_number") or data.get("latest_version_number")
    if version_id is not None:
        return f"Saved architecture version {version_id}."
    if version_number is not None:
        return f"Saved architecture version {version_number}."
    return "Architecture saved."


def _cursor_footer(result: object) -> str:
    data = result if isinstance(result, dict) else {}
    shown = len(_collection_items(data))
    total = data.get("total")
    line = f"Showing {shown} of {total if isinstance(total, int) else shown}"
    cursor = data.get("next_cursor")
    return f"{line}. Next page: --cursor {cursor}" if cursor else line


def _read_pages(fetch: Callable[[str | None], JsonObject], args: argparse.Namespace) -> JsonObject:
    """The one page asked for, or every page under ``--all``."""
    import dagnam

    if not args.all:
        return fetch(args.cursor)
    items: list[JsonValue] = [*dagnam.iter_items(fetch)]
    return {"items": items, "total": len(items), "next_cursor": None}


def cmd_projects_list(args: argparse.Namespace) -> None:
    import dagnam

    def fetch(cursor: str | None) -> JsonObject:
        return dagnam.projects.list(
            framework=args.framework,
            search=args.search,
            limit=args.limit,
            cursor=cursor,
        )

    result = _read_pages(fetch, args)
    emit_result(
        result,
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_render_projects,
    )


def cmd_projects_get(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.get(args.project_id)
    if args.output:
        write_json_file(args.output, result)
    if args.json or args.verbose:
        print_json(result)
    else:
        print(_print_project_summary_text(result))


def cmd_projects_create(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.create(
        title=args.title,
        framework=args.framework,
        description=args.description,
        visibility=args.visibility,
    )
    emit_result(
        result,
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_print_project_summary_text,
    )
    project_id = result.get("id")
    print_next_step(f"dagnam training create {project_id or '<project-id>'} ...")


def cmd_projects_delete(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.projects.delete(args.project_id)
    print(f"Project {args.project_id} deleted.")


def _render_deleted(result: object) -> str:
    items = _collection_items(result)
    if not items:
        return "No deleted projects."
    rows: list[dict[str, object]] = []
    for item in items:
        project = item if isinstance(item, dict) else {}
        rows.append(
            {
                **project,
                "deleted": format_local(project.get("deleted_at")),
                "links": str(project.get("live_share_links") or 0),
            }
        )
    table = render_table(
        (
            Column("ID", "id", 36),
            Column("Title", "title", 32),
            Column("Deleted", "deleted", 10),
            Column("Share links", "links", 11),
        ),
        rows,
    )
    return f"{table}\n{_cursor_footer(result)}"


def cmd_projects_deleted(args: argparse.Namespace) -> None:
    import dagnam

    def fetch(cursor: str | None) -> JsonObject:
        return dagnam.projects.list_deleted(limit=args.limit, cursor=cursor)

    emit_result(
        _read_pages(fetch, args),
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_render_deleted,
    )


def cmd_projects_undelete(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.restore(args.project_id, revoke_share_links=args.revoke_share_links)
    emit_result(
        result,
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_print_project_summary_text,
    )


def cmd_projects_duplicate(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.duplicate(args.project_id, title=args.title)
    emit_result(
        result,
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_print_project_summary_text,
    )


def cmd_projects_architecture(args: argparse.Namespace) -> None:
    """Save a project's architecture (diagram state + config) from JSON inputs."""
    import dagnam
    from dagnam._types import ensure_json_value

    try:
        diagram_state = ensure_json_value(load_json_arg(args.diagram))
        architecture_config = ensure_json_value(load_json_arg(args.config))
    except (OSError, ValueError) as exc:
        error(f"Could not read JSON input: {exc}")

    result = dagnam.projects.save_architecture(
        args.project_id,
        diagram_state,
        architecture_config,
        commit_message=args.message,
    )
    emit_result(
        result,
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_render_architecture,
    )


def cmd_projects_thumbnail(args: argparse.Namespace) -> None:
    import dagnam

    if args.set:
        result = dagnam.upload_project_thumbnail(args.project_id, args.set)
        upload = result.get("upload")
        upload_id = upload.get("id") if isinstance(upload, dict) else None
        print(f"Thumbnail uploaded (upload {upload_id}); the platform is processing it.")
        return
    dest = dagnam.download_project_thumbnail(args.project_id, out=args.out)
    print(f"Saved thumbnail to {dest}")


def cmd_projects_update(args: argparse.Namespace) -> None:
    import dagnam

    fields: dict[str, object] = {}
    if args.title is not None:
        fields["title"] = args.title
    if args.description is not None:
        fields["description"] = args.description
    if args.framework is not None:
        fields["framework"] = args.framework
    if args.visibility is not None:
        fields["visibility"] = args.visibility
    if args.tags is not None:
        fields["tags"] = [tag.strip() for tag in args.tags.split(",") if tag.strip()]
    if args.clear_description:
        fields["clear_description"] = True
    if not fields:
        error(
            "Nothing to update: pass at least one of "
            "--title/--description/--clear-description/--framework/--visibility/--tags."
        )
    # Cast for the dynamic-kwargs forward: pyright otherwise distributes each
    # dict value to update()'s reserved keyword params (client/api_key/api_url).
    result = dagnam.projects.update(args.project_id, **cast("dict[str, Any]", fields))
    print_json(result)


def cmd_projects_bulk_delete(args: argparse.Namespace) -> None:
    import dagnam

    count = len(args.project_ids)
    confirm_destructive(
        f"delete {count}",
        yes=args.yes,
        prompt=(
            f"About to permanently delete {count} project(s): {', '.join(args.project_ids)}\n"
            f"Type 'delete {count}' to continue: "
        ),
    )
    result = dagnam.projects.bulk_delete(args.project_ids)
    print_json(result)


def cmd_projects_link_dataset(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.projects.link_dataset(args.project_id, args.dataset_id, args.role)
    print_json(result)


def cmd_projects_unlink_dataset(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.projects.unlink_dataset(args.project_id, args.dataset_id)
    print(f"Dataset {args.dataset_id} unlinked from project {args.project_id}.")


def register_projects(subparsers: SubParsersAction) -> None:
    """Register the ``projects`` command group on the top-level subparsers."""
    projects = subparsers.add_parser(
        "projects",
        help="Manage projects.",
        description="Create, list, inspect, and delete projects.",
    )
    project_sub = projects.add_subparsers(dest="project_command", required=True)
    project_list = project_sub.add_parser(
        "list", help="List projects.", description="List your projects."
    )
    project_list.add_argument("--framework", help="Filter by framework (e.g. pytorch).")
    project_list.add_argument("--search", help="Filter by title/description substring.")
    add_page_args(project_list)
    add_collection_output_args(project_list)
    project_list.set_defaults(func=cmd_projects_list)
    project_deleted = project_sub.add_parser(
        "deleted", help="List deleted projects.", description="List projects you can restore."
    )
    add_page_args(project_deleted)
    add_collection_output_args(project_deleted)
    project_deleted.set_defaults(func=cmd_projects_deleted)
    project_undelete = project_sub.add_parser(
        "undelete", help="Restore a project.", description="Restore a deleted project."
    )
    project_undelete.add_argument("project_id", help="ID of the deleted project.")
    links = project_undelete.add_mutually_exclusive_group()
    links.add_argument(
        "--revoke-share-links",
        action="store_const",
        const=True,
        dest="revoke_share_links",
        help="Revoke the share links that were live.",
    )
    links.add_argument(
        "--keep-share-links",
        action="store_const",
        const=False,
        dest="revoke_share_links",
        help="Let the share links that were live work again.",
    )
    add_collection_output_args(project_undelete)
    project_undelete.set_defaults(func=cmd_projects_undelete, revoke_share_links=None)
    project_get = project_sub.add_parser(
        "get", help="Show a project.", description="Show details for one project."
    )
    project_get.add_argument("project_id", help="ID of the project.")
    add_collection_output_args(project_get)
    project_get.set_defaults(func=cmd_projects_get)
    project_create = project_sub.add_parser(
        "create", help="Create a project.", description="Create a new project."
    )
    project_create.add_argument("--title", required=True, help="Project title (required).")
    project_create.add_argument(
        "--framework", default="pytorch", help="Framework (default: pytorch)."
    )
    project_create.add_argument("--description", help="Optional project description.")
    project_create.add_argument(
        "--visibility", default="private", help="private or public (default: private)."
    )
    add_collection_output_args(project_create)
    project_create.set_defaults(func=cmd_projects_create)
    project_delete = project_sub.add_parser(
        "delete", help="Delete a project.", description="Delete a project permanently."
    )
    project_delete.add_argument("project_id", help="ID of the project to delete.")
    project_delete.set_defaults(func=cmd_projects_delete)
    project_dup = project_sub.add_parser(
        "duplicate", help="Duplicate a project.", description="Clone an existing project."
    )
    project_dup.add_argument("project_id", help="ID of the project to duplicate.")
    project_dup.add_argument("--title", help="Title for the copy (defaults to a derived name).")
    add_collection_output_args(project_dup)
    project_dup.set_defaults(func=cmd_projects_duplicate)
    project_arch = project_sub.add_parser(
        "architecture",
        help="Save a project's architecture.",
        description=(
            "Save the architecture (diagram state + config) for a project, "
            "creating a new version. Inputs are JSON literals or @path/to/file.json."
        ),
    )
    project_arch.add_argument("project_id", help="ID of the project.")
    project_arch.add_argument(
        "--diagram",
        required=True,
        help="Diagram state as a JSON literal or @path to a JSON file (required).",
    )
    project_arch.add_argument(
        "--config",
        required=True,
        help="Architecture config as a JSON literal or @path to a JSON file (required).",
    )
    project_arch.add_argument("--message", help="Optional commit message for the version.")
    add_collection_output_args(project_arch)
    project_arch.set_defaults(func=cmd_projects_architecture)
    project_thumb = project_sub.add_parser(
        "thumbnail",
        help="Upload or download a project thumbnail.",
        description=(
            "Upload a project thumbnail image with --set PATH, or download the "
            "current thumbnail to --out (default: current dir)."
        ),
    )
    project_thumb.add_argument("project_id", help="ID of the project.")
    project_thumb.add_argument("--set", help="Path to an image file to upload as the thumbnail.")
    project_thumb.add_argument(
        "--out",
        default=".",
        help="Directory to save the downloaded thumbnail (default: current dir).",
    )
    project_thumb.set_defaults(func=cmd_projects_thumbnail)

    project_update = project_sub.add_parser(
        "update", help="Update a project.", description="Update mutable project fields."
    )
    project_update.add_argument("project_id", help="ID of the project.")
    project_update.add_argument("--title", help="New title.")
    described = project_update.add_mutually_exclusive_group()
    described.add_argument("--description", help="New description.")
    described.add_argument(
        "--clear-description", action="store_true", help="Remove the description."
    )
    project_update.add_argument("--framework", help="New framework.")
    project_update.add_argument("--visibility", help="New visibility: public or private.")
    project_update.add_argument("--tags", help="Comma-separated tags (replaces existing).")
    project_update.set_defaults(func=cmd_projects_update)

    project_bulk_delete = project_sub.add_parser(
        "bulk-delete",
        help="Delete multiple projects.",
        description="Permanently delete multiple projects at once.",
    )
    project_bulk_delete.add_argument("project_ids", nargs="+", help="IDs of the projects.")
    project_bulk_delete.add_argument(
        "--yes", action="store_true", help="Skip the typed confirmation prompt."
    )
    project_bulk_delete.set_defaults(func=cmd_projects_bulk_delete)

    project_link = project_sub.add_parser(
        "link-dataset", help="Link a dataset.", description="Link a dataset to a project."
    )
    project_link.add_argument("project_id", help="ID of the project.")
    project_link.add_argument("dataset_id", help="ID of the dataset.")
    project_link.add_argument(
        "--role", required=True, help="Dataset role in the project (e.g. train, validation)."
    )
    project_link.set_defaults(func=cmd_projects_link_dataset)

    project_unlink = project_sub.add_parser(
        "unlink-dataset", help="Unlink a dataset.", description="Unlink a dataset from a project."
    )
    project_unlink.add_argument("project_id", help="ID of the project.")
    project_unlink.add_argument("dataset_id", help="ID of the dataset.")
    project_unlink.set_defaults(func=cmd_projects_unlink_dataset)

    register_project_versions(project_sub)
