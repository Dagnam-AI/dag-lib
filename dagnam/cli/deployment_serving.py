"""``deployments create-revision`` and ``deployments pool``: how a deployment is served."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from dagnam.cli.common import print_json

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def add_kv_cache_arg(command: argparse.ArgumentParser, note: str = "") -> None:
    command.add_argument(
        "--kv-cache",
        help="'fp8' keeps the KV cache in 8-bit floating point"
        f" (a language model only, where offered).{note}",
    )


def cmd_deployments_create_revision(args: argparse.Namespace) -> None:
    import dagnam

    print_json(
        dagnam.deployments.create_revision(
            args.deployment_id,
            model_version_id=args.version_id,
            gpu=args.gpu,
            context_window=args.context_window,
            kv_cache=args.kv_cache,
            idle_window_seconds=args.idle_window_seconds,
            idempotency_key=args.idempotency_key,
        )
    )


def cmd_deployments_pool_list(_args: argparse.Namespace) -> None:
    import dagnam

    print_json(dagnam.deployments.list_pools())


def cmd_deployments_pool_attach(args: argparse.Namespace) -> None:
    import dagnam

    print_json(dagnam.deployments.attach_pool(args.deployment_id))


def cmd_deployments_pool_detach(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.deployments.detach_pool(args.deployment_id)
    print(f"Detaching {args.deployment_id}: the pool serves it until its own container does.")


def cmd_deployments_pool_delete(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.deployments.delete_pool(args.pool_id)
    print(f"Deleting pool {args.pool_id} once its deployments serve on their own.")


def register_serving(deployment_sub: SubParsersAction) -> None:
    """Register ``create-revision`` and ``pool`` under ``deployments``."""
    revise = deployment_sub.add_parser(
        "create-revision",
        help="Roll a deployment to a model version.",
        description=(
            "Create a revision; it serves once the platform has activated it. The current"
            " revision's GPU, window and KV cache are not kept: repeat the flags, or the GPU"
            " and price may change."
        ),
    )
    revise.add_argument("deployment_id", help="ID of the deployment.")
    revise.add_argument("version_id", metavar="VERSION_ID", help="ID of the model version.")
    revise.add_argument(
        "--gpu",
        metavar="CLASS[:COUNT]",
        help="A choice from 'deployments options' (default: the cheapest that holds the model).",
    )
    revise.add_argument(
        "--context-window",
        type=int,
        help="Window to serve, in tokens (left out: the model's trained one, not the current).",
    )
    revise.add_argument(
        "--idle-window-seconds",
        type=int,
        help="Seconds an idle container is kept, 60 to 900 (a language model only);"
        " the idle time is billed (default: 300).",
    )
    add_kv_cache_arg(revise, " Left out: the engine's own, not the current.")
    revise.add_argument(
        "--idempotency-key", help="Re-running with the same key answers the first revision."
    )
    revise.set_defaults(func=cmd_deployments_create_revision)

    pool = deployment_sub.add_parser(
        "pool",
        help="Share one engine between deployments of a base model.",
        description="Attach, detach, list and delete your workspace's serving pools.",
    )
    pool_sub = pool.add_subparsers(dest="pool_command", required=True)
    pool_sub.add_parser(
        "list", help="List pools.", description="List your workspace's serving pools."
    ).set_defaults(func=cmd_deployments_pool_list)
    for name, handler, target, short_help in (
        ("attach", cmd_deployments_pool_attach, "deployment_id", "Serve a deployment from a pool."),
        ("detach", cmd_deployments_pool_detach, "deployment_id", "Give it its own container."),
        ("delete", cmd_deployments_pool_delete, "pool_id", "Delete a pool."),
    ):
        command = pool_sub.add_parser(name, help=short_help, description=short_help)
        command.add_argument(target, help=f"The {target.replace('_id', '')} ID.")
        command.set_defaults(func=handler)
