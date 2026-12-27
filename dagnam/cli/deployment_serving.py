"""``deployments create-revision``, ``rollback``, ``pool`` and ``shared``."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from dagnam.cli.common import error, noting_a_used_key, print_json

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

    with noting_a_used_key(
        "A revision already exists for this idempotency key. Find it with"
        f" `dagnam deployments revisions {args.deployment_id}` before you create another."
    ):
        revision = dagnam.deployments.create_revision(
            args.deployment_id,
            model_version_id=args.version_id,
            gpu=args.gpu,
            context_window=args.context_window,
            kv_cache=args.kv_cache,
            idle_window_seconds=args.idle_window_seconds,
            replaces=args.replaces,
            idempotency_key=args.idempotency_key,
        )
    print_json(revision)


def cmd_deployments_rollback(args: argparse.Namespace) -> None:
    import dagnam

    print_json(
        dagnam.deployments.rollback(args.deployment_id, idempotency_key=args.idempotency_key)
    )


def cmd_deployments_pool_list(_args: argparse.Namespace) -> None:
    import dagnam

    print_json(dagnam.deployments.list_pools())


def cmd_deployments_pool_attach(args: argparse.Namespace) -> None:
    import dagnam

    print_json(dagnam.deployments.attach_pool(args.deployment_id, rate_id=args.rate_id))


def cmd_deployments_pool_detach(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.deployments.detach_pool(args.deployment_id)
    print(f"Detaching {args.deployment_id}: the pool serves it until its own container does.")


def cmd_deployments_pool_delete(args: argparse.Namespace) -> None:
    import dagnam

    dagnam.deployments.delete_pool(args.pool_id)
    print(f"Deleting pool {args.pool_id} once its deployments serve on their own.")


def cmd_deployments_shared(args: argparse.Namespace) -> None:
    import dagnam

    terms = (args.accept, args.offer, args.tokens_in, args.tokens_out, args.wake_fee_max)
    given = sum(term is not None for term in terms)
    if given != (0 if args.off else len(terms)):
        error(
            "Give either --off, or all of --accept, --offer, --tokens-in, --tokens-out and"
            " --wake-fee-max.",
            hint="dagnam deployments options <version_id> --context-window N prints them"
            " (N: the window the deployment serves).",
        )
    if args.off:
        dagnam.deployments.unshare(args.deployment_id)
        print(
            f"Switching {args.deployment_id} back to a container of its own, billed by GPU time"
            " from when it starts; the shared pool serves it until then."
        )
        return
    dagnam.deployments.share(
        args.deployment_id,
        accept=args.accept,
        offer=args.offer,
        tokens_in=args.tokens_in,
        tokens_out=args.tokens_out,
        wake_fee_credits_max=args.wake_fee_max,
    )
    print(
        f"Switching {args.deployment_id} to shared: its own container serves it, and is billed,"
        " until the pool does."
    )


def register_serving(deployment_sub: SubParsersAction) -> None:
    """Register ``create-revision``, ``rollback``, ``pool`` and ``shared`` under ``deployments``."""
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
        "--idempotency-key",
        help="Re-running with the same key and flags within 24 hours answers the first revision.",
    )
    revise.add_argument(
        "--replaces",
        metavar="REVISION_ID",
        help="The newest revision you read; refused if another was made since.",
    )
    revise.set_defaults(func=cmd_deployments_create_revision)

    back = deployment_sub.add_parser(
        "rollback",
        help="Go back to the version that served before.",
        description=(
            "Make a revision of the version that served before. It serves once activated, in a"
            " container of its own, which is billed."
        ),
    )
    back.add_argument("deployment_id", help="ID of the deployment.")
    back.add_argument(
        "--idempotency-key",
        help="Re-running with the same key within 24 hours answers the first revision.",
    )
    back.set_defaults(func=cmd_deployments_rollback)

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
        if name == "attach":
            command.add_argument("--rate-id", help="The price you were shown, if you read one.")
        command.set_defaults(func=handler)

    shared = deployment_sub.add_parser(
        "shared",
        help="Serve from the shared pool, billed by the token.",
        description=(
            "Switch a running deployment to the platform's shared pool, billed by the token, or"
            " back with --off. Switching on takes the terms 'deployments options' prints (pass it"
            " the --context-window the deployment serves): giving them accepts its price and its"
            " isolation statement. Switching back starts a container of its own, which is billed."
        ),
    )
    shared.add_argument("deployment_id", help="ID of the deployment.")
    shared.add_argument("--off", action="store_true", help="Back to a container of its own.")
    shared.add_argument("--accept", help="Version of the isolation statement you accept.")
    shared.add_argument("--offer", help="The shared offer shown.")
    shared.add_argument("--tokens-in", type=int, help="Credits per million input tokens, as shown.")
    shared.add_argument(
        "--tokens-out", type=int, help="Credits per million output tokens, as shown."
    )
    shared.add_argument("--wake-fee-max", type=int, help="Most a wake-up costs, as shown.")
    shared.set_defaults(func=cmd_deployments_shared)
