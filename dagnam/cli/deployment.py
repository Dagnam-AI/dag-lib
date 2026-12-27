"""Deployment command handlers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from dagnam._core.exceptions import LROTimeoutError
from dagnam._core.files import write_bytes
from dagnam._types import ensure_json_array, ensure_json_object
from dagnam.cli.common import (
    add_collection_output_args,
    error,
    format_local,
    noting_a_used_key,
    print_json,
    print_next_step,
)
from dagnam.cli.deployment_serving import add_kv_cache_arg, register_serving
from dagnam.cli.harness import register_harness
from dagnam.cli.presentation import Column, emit_result, render_table
from dagnam.cli.project_versions import add_page_args, read_pages
from dagnam.resources.compute import format_option

if TYPE_CHECKING:
    from dagnam._core.lro import LongRunningOperation
    from dagnam._types import JsonObject
    from dagnam.cli.common import SubParsersAction


def _collection_items(result: object) -> list[object]:
    if isinstance(result, dict):
        items = result.get("items")
        return items if isinstance(items, list) else []
    return result if isinstance(result, list) else []


def _redact_deployment_secrets(deployment: object) -> object:
    if not isinstance(deployment, dict):
        return deployment
    result = dict(deployment)
    if "api_key" in result:
        result["api_key"] = "<redacted>"
    return result


def _redact_deployment_collection(result: object) -> object:
    if not isinstance(result, dict):
        return result
    sanitized = dict(result)
    items = sanitized.get("items")
    if isinstance(items, list):
        sanitized["items"] = [_redact_deployment_secrets(item) for item in items]
    return sanitized


def _cursor_footer(result: object) -> str:
    data = result if isinstance(result, dict) else {}
    shown = len(_collection_items(data))
    total = data.get("total")
    line = f"Showing {shown} of {total if isinstance(total, int) else shown}"
    cursor = data.get("next_cursor")
    return f"{line}. Next page: --cursor {cursor}" if cursor else line


def _cold_start_line(row: JsonObject) -> str | None:
    """What the platform says starting this choice takes, and whether that is billed."""
    cold = row.get("cold_start_seconds")
    if not isinstance(cold, dict):
        return None
    billed = " and is billed" if cold.get("billed") else ""
    return f"starting takes about {cold.get('low')}-{cold.get('high')} seconds{billed}"


def _render_options(options: JsonObject) -> str:
    lines: list[str] = []
    for item in ensure_json_array(options["options"]):
        row = ensure_json_object(item)
        # A shared serving offer follows on its own lines: the row's figures go before it.
        line, newline, shared = format_option(row).partition("\n")
        cold = _cold_start_line(row) if row.get("selectable") else None
        if row.get("context_window") is not None:
            line += f", {row['context_window']} token window"
        if cold:
            line += f"; {cold}"
        lines.append(f"{line}{newline}{shared}")
    if options.get("nothing_fits"):
        lines.append(f"Nothing fits: {options['nothing_fits']}")
    return "\n".join(lines)


def cmd_deployments_options(args: argparse.Namespace) -> None:
    import dagnam

    options = dagnam.deployments.compute_options(
        args.version_id,
        context_window=args.context_window,
        weight_form=args.weight_form,
        kv_cache=args.kv_cache,
    )
    emit_result(
        options,
        output=args.output,
        json_stdout=args.json,
        render_human=lambda _result: _render_options(options),
    )


def _render_deployments(result: object) -> str:
    items = _collection_items(result)
    if not items:
        return "No deployments found."
    rows: list[dict[str, object]] = []
    for item in items:
        deployment = item if isinstance(item, dict) else {}
        rows.append(
            {
                **deployment,
                "name": deployment.get("name") or deployment.get("title") or "-",
                "status": deployment.get("status") or "-",
                "platform": deployment.get("platform") or "-",
                "updated": format_local(deployment.get("updated_at")),
            }
        )
    table = render_table(
        (
            Column("ID", "id", 36),
            Column("Name", "name", 28),
            Column("Status", "status", 12),
            Column("Platform", "platform", 12),
            Column("Updated", "updated", 10),
        ),
        rows,
    )
    return f"{table}\n{_cursor_footer(result)}"


def cmd_deployments_list(args: argparse.Namespace) -> None:
    import dagnam

    def fetch(cursor: str | None) -> JsonObject:
        return dagnam.deployments.list(
            status=args.status,
            platform=args.platform,
            project_id=args.project_id,
            search=args.search,
            limit=args.limit,
            cursor=cursor,
        )

    result = _redact_deployment_collection(read_pages(fetch, args))
    emit_result(
        result,
        output=args.output,
        json_stdout=args.json or args.verbose,
        render_human=_render_deployments,
    )


def cmd_deployments_get(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.deployments.get(args.deployment_id)
    print_json(_redact_deployment_secrets(result))


def _render_deployed(deployment: JsonObject) -> str:
    return "\n".join(
        [
            f"Deployment {deployment.get('id')} created; it serves once its revision is active.",
            "Store this deployment key now; it will not be shown again:",
            "",
            f"  {deployment.get('api_key')}",
        ]
    )


def _write_private(path: Path, text: str) -> None:
    """Write ``text`` (it holds a one-time key) to a file only its owner can read."""
    # A new file moved over the name: a link there keeps its target, an old file's mode is gone.
    write_bytes(path, text.encode("utf-8"), mode=0o600)


def cmd_deployments_deploy_version(args: argparse.Namespace) -> None:
    import dagnam

    with noting_a_used_key(
        "A deployment already exists for this idempotency key. Find it with"
        " `dagnam deployments list` before you deploy again."
    ):
        deployment = dagnam.deployments.deploy_model_version(
            args.version_id,
            name=args.name,
            project_id=args.project_id,
            gpu=args.gpu,
            context_window=args.context_window,
            warm=args.warm,
            kv_cache=args.kv_cache,
            max_credits=args.max_credits,
            idempotency_key=args.idempotency_key,
        )
    # Printed first: the deployment exists and this is its only key, and the write can fail.
    emit_result(
        deployment,
        output=None,
        json_stdout=args.json,
        render_human=lambda _result: _render_deployed(deployment),
    )
    if args.output is not None:
        _write_private(Path(args.output), json.dumps(deployment, indent=2, default=str) + "\n")
    print_next_step(f"dagnam deployments revisions {deployment.get('id')}")


def cmd_deployments_rotate_key(args: argparse.Namespace) -> None:
    import dagnam

    rotated = dagnam.deployments.rotate_key(
        args.deployment_id, revoke_previous=args.revoke_previous
    )
    fate = (
        "no longer works"
        if args.revoke_previous
        else "keeps working for 24 hours; any older key no longer works"
    )
    emit_result(
        rotated,
        output=None,
        json_stdout=args.json,
        render_human=lambda _result: "\n".join(
            [
                f"Deployment {args.deployment_id} has a new key. The previous key {fate}.",
                "Store the new key now; it will not be shown again:",
                "",
                f"  {rotated.get('api_key')}",
            ]
        ),
    )


def _finished(operation: LongRunningOperation, deployment_id: str) -> object:
    """The operation's result; a wait that runs out does not mean the change failed."""
    try:
        return operation.wait().result()
    except LROTimeoutError as exc:
        error(f"{exc} It may still finish: check `dagnam deployments get {deployment_id}`.")


def cmd_deployments_pause(args: argparse.Namespace) -> None:
    import dagnam

    _finished(dagnam.deployments.pause(args.deployment_id), args.deployment_id)
    print(f"Deployment {args.deployment_id} paused.")


def cmd_deployments_resume(args: argparse.Namespace) -> None:
    import dagnam

    _finished(dagnam.deployments.resume(args.deployment_id), args.deployment_id)
    print(f"Deployment {args.deployment_id} resumed.")


def cmd_deployments_delete(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.deployments.delete(args.deployment_id)
    print(f"Deployment {args.deployment_id} deleted. Its resources are being torn down.")


def cmd_deployments_logs(args: argparse.Namespace) -> None:
    import dagnam

    def fetch(cursor: str | None) -> JsonObject:
        return dagnam.deployments.logs(
            args.deployment_id,
            level=args.level,
            search=args.search,
            limit=args.limit,
            cursor=cursor,
        )

    print_json(read_pages(fetch, args))


def cmd_deployments_revisions(args: argparse.Namespace) -> None:
    import dagnam

    def fetch(cursor: str | None) -> JsonObject:
        return dagnam.deployments.revisions(args.deployment_id, limit=args.limit, cursor=cursor)

    print_json(read_pages(fetch, args))


def cmd_deployments_metrics(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.deployments.metrics(args.deployment_id, time_range=args.time_range)
    print_json(result)


def cmd_deployments_update(args: argparse.Namespace) -> None:
    import dagnam

    if args.name is None and args.max_credits is None and not args.no_max_credits:
        error("Give --name, --max-credits or --no-max-credits.")
    print_json(
        dagnam.deployments.update(
            args.deployment_id,
            name=args.name,
            max_credits=args.max_credits,
            clear_max_credits=args.no_max_credits,
        )
    )


def cmd_deployments_warm(args: argparse.Namespace) -> None:
    import dagnam

    operation = dagnam.deployments.set_warm(args.deployment_id, args.on)
    print_json(_finished(operation, args.deployment_id))


def register_deployments(subparsers: SubParsersAction) -> None:
    """Register the ``deployments`` command group on the top-level subparsers."""
    deployments = subparsers.add_parser(
        "deployments",
        help="Manage model deployments.",
        description="Create, control, and observe deployments.",
    )
    deployment_sub = deployments.add_subparsers(dest="deployment_command", required=True)
    deployment_list = deployment_sub.add_parser(
        "list", help="List deployments.", description="List your deployments."
    )
    deployment_list.add_argument("--status", help="Filter by status.")
    deployment_list.add_argument("--platform", help="Filter by platform.")
    deployment_list.add_argument("--project-id", help="Filter by project ID.")
    deployment_list.add_argument("--search", help="Filter by name substring.")
    add_page_args(deployment_list)
    add_collection_output_args(deployment_list)
    deployment_list.set_defaults(func=cmd_deployments_list)
    deployment_get = deployment_sub.add_parser(
        "get", help="Show a deployment.", description="Show details for one deployment."
    )
    deployment_get.add_argument("deployment_id", help="ID of the deployment.")
    deployment_get.set_defaults(func=cmd_deployments_get)
    deploy_version = deployment_sub.add_parser(
        "deploy-version",
        help="Deploy a model version.",
        description=(
            "Deploy a servable model version from the registry in one call. "
            "Prints the deployment key once."
        ),
    )
    deploy_version.add_argument(
        "version_id", metavar="VERSION_ID", help="ID of the model version to deploy."
    )
    deploy_version.add_argument("--name", required=True, help="Deployment name.")
    deploy_version.add_argument("--project-id", required=True, help="Project for the deployment.")
    deploy_version.add_argument(
        "--gpu",
        metavar="CLASS[:COUNT]",
        help="A choice from 'deployments options' (default: the cheapest that holds the model).",
    )
    deploy_version.add_argument("--context-window", type=int, help="Window to serve, in tokens.")
    deploy_version.add_argument(
        "--warm", action="store_true", help="Keep one container running; it is billed while on."
    )
    add_kv_cache_arg(deploy_version)
    deploy_version.add_argument(
        "--max-credits",
        type=int,
        help="Most this deployment may be charged, in Usage Credits; it pauses before passing it.",
    )
    deploy_version.add_argument(
        "--idempotency-key",
        help="Within 24 hours, re-running with the same key and flags answers the first"
        " deployment (and replaces its key); after that, or once it is deleted, it makes a new,"
        " billable one.",
    )
    deploy_version.add_argument("--json", action="store_true", help="Print raw JSON.")
    deploy_version.add_argument("--output", help="Write the raw JSON to this path.")
    deploy_version.set_defaults(func=cmd_deployments_deploy_version)
    deployment_help = {
        "pause": ("Pause a deployment.", "Pause a running deployment."),
        "resume": ("Resume a deployment.", "Resume a paused deployment."),
        "delete": ("Delete a deployment.", "Delete a deployment permanently."),
        "logs": ("Show deployment logs.", "Fetch logs for a deployment."),
        "metrics": ("Show deployment metrics.", "Fetch metrics for a deployment."),
        "revisions": ("Show revision history.", "List a deployment's revisions, newest first."),
    }
    for command_name, handler in {
        "pause": cmd_deployments_pause,
        "resume": cmd_deployments_resume,
        "delete": cmd_deployments_delete,
        "logs": cmd_deployments_logs,
        "metrics": cmd_deployments_metrics,
        "revisions": cmd_deployments_revisions,
    }.items():
        short_help, long_help = deployment_help[command_name]
        command = deployment_sub.add_parser(command_name, help=short_help, description=long_help)
        command.add_argument("deployment_id", help="ID of the deployment.")
        if command_name == "logs":
            command.add_argument(
                "--level", help="Filter by log level: debug, info, warning, or error."
            )
            command.add_argument("--search", help="Filter by message substring.")
            add_page_args(command)
            command.set_defaults(limit=100)
        if command_name == "metrics":
            command.add_argument(
                "--time-range", default="24h", help="Window, e.g. 24h (default: 24h)."
            )
        if command_name == "revisions":
            add_page_args(command)
        command.set_defaults(func=handler)

    options = deployment_sub.add_parser(
        "options",
        help="Show what a model version can be served on.",
        description="Priced compute choices for a model version, with the cold start of each.",
    )
    options.add_argument("version_id", metavar="VERSION_ID", help="ID of the model version.")
    options.add_argument("--context-window", type=int, help="Window to serve, in tokens.")
    options.add_argument("--weight-form", help="Weight form to price.")
    add_kv_cache_arg(options)
    options.add_argument("--json", action="store_true", help="Print raw JSON.")
    options.add_argument("--output", help="Write the raw JSON to this path.")
    options.set_defaults(func=cmd_deployments_options)

    rotate = deployment_sub.add_parser(
        "rotate-key",
        help="Replace a deployment's key.",
        description=(
            "Make a new key and print it once. The previous key keeps working for 24 hours. "
            "Only one previous key is kept, so rotating again ends the one before at once. "
            "For a leaked key add --revoke-previous."
        ),
    )
    rotate.add_argument("deployment_id", help="ID of the deployment.")
    rotate.add_argument(
        "--revoke-previous",
        action="store_true",
        help="End the previous key at once, for a leaked one.",
    )
    rotate.add_argument("--json", action="store_true", help="Print raw JSON.")
    rotate.set_defaults(func=cmd_deployments_rotate_key)

    register_harness(deployment_sub)
    register_serving(deployment_sub)

    warm = deployment_sub.add_parser(
        "warm",
        help="Keep a deployment warm, or release it.",
        description=(
            "--on pins one GPU container continuously so the first call after idle is fast; "
            "this costs for as long as it is on and needs a plan that includes remote GPU. "
            "--off lets the deployment scale to zero when idle."
        ),
    )
    warm.add_argument("deployment_id", help="ID of the deployment.")
    warm_state = warm.add_mutually_exclusive_group(required=True)
    warm_state.add_argument("--on", action="store_true", help="Keep one container warm.")
    warm_state.add_argument(
        "--off", dest="on", action="store_false", help="Scale to zero when idle."
    )
    warm.set_defaults(func=cmd_deployments_warm)

    dep_update = deployment_sub.add_parser(
        "update",
        help="Rename a deployment or change its credit limit.",
        description=(
            "Rename a deployment, or set or remove the most it may be charged. "
            "A pooled or shared deployment takes no limit."
        ),
    )
    dep_update.add_argument("deployment_id", help="ID of the deployment.")
    dep_update.add_argument("--name", help="New name.")
    cap = dep_update.add_mutually_exclusive_group()
    cap.add_argument("--max-credits", type=int, help="New limit, in Usage Credits.")
    cap.add_argument("--no-max-credits", action="store_true", help="Remove the limit.")
    dep_update.set_defaults(func=cmd_deployments_update)
