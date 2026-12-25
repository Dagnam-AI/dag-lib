"""Handlers for CLI version, identity, and configuration commands."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
from typing import TYPE_CHECKING, Any, TypeGuard

import dagnam
from dagnam._core import config as _cfg, credential_store as store, signin
from dagnam._core.exceptions import AuthError
from dagnam.cli.common import error, format_local, mask_key, resolve_version
from dagnam.cli.presentation import Column, emit_result, render_table
from dagnam.cli.project_versions import add_page_args, read_pages
from dagnam.cli.workspace import register_workspace

if TYPE_CHECKING:
    from dagnam._types import JsonObject
    from dagnam.cli.common import SubParsersAction

_MUTABLE_CONFIG_KEYS = {"training_metrics_path"}
_LIMIT_LABELS = {
    "storage.bytes": "storage",
    "storage.max_upload_bytes": "max upload size",
    "training.minutes_per_period": "training minutes",
    "training.max_duration_minutes": "max training duration",
    "training.concurrent_jobs": "concurrent training jobs",
    "models.max_parameters": "max model parameters",
    "projects.count": "projects",
    "projects.private_count": "private projects",
    "hub.private_model_count": "private hub models",
    "deployments.count": "deployments",
    "deployments.warm_count": "always-on deployments",
    "api_keys.count": "API keys",
    "projects.version_retention": "project versions retained",
}
# Short unit suffix per non-byte metric so every usage row carries a unit (byte
# rows already render B/KB/MB/GB via _format_bytes). Kept terse to fit the
# numeric columns; unknown keys fall back to no suffix.
_LIMIT_UNITS = {
    "training.minutes_per_period": "min",
    "training.max_duration_minutes": "min",
    "training.concurrent_jobs": "jobs",
    "models.max_parameters": "params",
    "projects.count": "projects",
    "projects.private_count": "projects",
    "hub.private_model_count": "models",
    "deployments.count": "deploys",
    "deployments.warm_count": "warm",
    "api_keys.count": "keys",
    "projects.version_retention": "versions",
}


def cmd_version(args: argparse.Namespace) -> None:
    """Print version plus interpreter/platform info for bug reports."""
    payload = {
        "dagnam": resolve_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print(f"dagnam {payload['dagnam']}")
    print(f"Python {payload['python']}")
    print(payload["platform"])


def cmd_whoami(args: argparse.Namespace) -> None:
    data = dagnam.account.identity()
    if args.json:
        print(json.dumps(data))
    else:
        for label, value in data.items():
            print(f"{label.capitalize()}: {value or 'unavailable'}")


def _read_config_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        error(f"Could not read {path}: {exc}")
    if not isinstance(data, dict):
        error(f"Could not read {path}: expected a JSON object")
    return data


def cmd_logout(args: argparse.Namespace) -> None:
    """Revoke a stored session before removing local login data."""
    with store.lock():
        config = _read_config_file(_cfg.CONFIG_FILE) or {}
        saved, session = None, None
        try:
            saved = store.load()
            if saved and saved[0] == "session":
                session = signin.Session.load(saved[1])
        except AuthError as exc:
            # An unreadable login cannot be revoked; removing it is all that is left.
            print(f"Note: {exc} Check your sessions in Settings.", file=sys.stderr)
        else:
            if saved is None and "api_key" not in config:
                print("Not logged in.")
                return
        if session is not None and args.local:
            print(
                "Note: the session was not revoked and stays live until you end it in Settings.",
                file=sys.stderr,
            )
        elif session is not None:
            signin.revoke(session)
        if "api_key" in config:
            del config["api_key"]
            _cfg.save_config(config)
        store.clear()
    print("Logged out.")

    if os.environ.get("DAGNAM_API_KEY") is not None:
        print(
            "Note: DAGNAM_API_KEY is still set in your environment and will "
            "continue to authenticate requests.",
            file=sys.stderr,
        )


def _masked_config(config: dict[str, Any]) -> dict[str, Any]:
    masked = dict(config)
    api_key = masked.get("api_key")
    if isinstance(api_key, str):
        masked["api_key"] = mask_key(api_key)
    return masked


def cmd_config_list(args: argparse.Namespace) -> None:
    """Print saved config values, masking secrets."""
    config = _read_config_file(_cfg.CONFIG_FILE)
    print(json.dumps(_masked_config(config or {}), indent=2))


def cmd_config_get(args: argparse.Namespace) -> None:
    """Print a single saved config value, masking secrets."""
    config = _read_config_file(_cfg.CONFIG_FILE) or {}
    if args.key not in config:
        if args.key in _MUTABLE_CONFIG_KEYS:
            print(f"{args.key} is not configured")
            return
        error(f"Config key not found: {args.key}")

    value = config[args.key]
    if args.key == "api_key" and isinstance(value, str):
        value = mask_key(value)
    print(value)


def cmd_config_set(args: argparse.Namespace) -> None:
    """Set a supported saved config value while preserving other keys."""
    if args.key not in _MUTABLE_CONFIG_KEYS:
        error(f"Unsupported config key for set: {args.key}")

    config = _read_config_file(_cfg.CONFIG_FILE) or {}
    config[args.key] = args.value
    _cfg.save_config(config)
    print(f"Set {args.key} = {args.value}")


def cmd_config_unset(args: argparse.Namespace) -> None:
    """Unset a supported saved config value while preserving other keys."""
    if args.key not in _MUTABLE_CONFIG_KEYS:
        error(f"Unsupported config key for unset: {args.key}")

    config = _read_config_file(_cfg.CONFIG_FILE) or {}
    config.pop(args.key, None)
    _cfg.save_config(config)
    print(f"Unset {args.key}")


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float)


def _is_byte_limit(key: object) -> bool:
    if not isinstance(key, str):
        return False
    return key.endswith(".bytes") or key.endswith("_bytes")


def _trim_decimal(value: float) -> str:
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def _format_bytes(value: int | float) -> str:
    units = ("B", "KB", "MB", "GB", "TB", "PB")
    amount = float(value)
    for unit in units:
        if abs(amount) < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(amount)} B"
            return f"{amount:.1f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable byte unit loop")  # pragma: no cover - final unit returns


def _format_count(value: int | float) -> str:
    amount = float(value)
    for threshold, suffix in (
        (1_000_000_000_000, "T"),
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "K"),
    ):
        if abs(amount) >= threshold:
            return f"{_trim_decimal(amount / threshold)}{suffix}"
    return str(int(amount)) if amount.is_integer() else _trim_decimal(amount)


def _limit_unit(key: object) -> str:
    if not isinstance(key, str):
        return ""
    return _LIMIT_UNITS.get(key, "")


def _format_usage_value(limit_key: object, value: object) -> str:
    if value is None:
        return "unlimited"
    if not _is_number(value):
        return "-"
    if _is_byte_limit(limit_key):
        return _format_bytes(value)
    count = _format_count(value)
    unit = _limit_unit(limit_key)
    return f"{count} {unit}" if unit else count


def _limit_label(key: object) -> str:
    if not isinstance(key, str):
        return "-"
    return _LIMIT_LABELS.get(key, key.replace(".", " ").replace("_", " "))


def _remaining_ratio(current: object, limit: object) -> float | None:
    if not _is_number(current) or not _is_number(limit):
        return None
    if limit <= 0:
        return 0.0
    return max(min((limit - current) / limit, 1.0), 0.0)


def _remaining_bar(current: object, limit: object, *, width: int = 10) -> str:
    ratio = _remaining_ratio(current, limit)
    if ratio is None:
        return "unlimited" if limit is None else "-"
    filled = round(ratio * width)
    return f"{'#' * filled}{'-' * (width - filled)}"


def _remaining_percent(current: object, limit: object) -> str:
    ratio = _remaining_ratio(current, limit)
    if ratio is None:
        return "unlimited" if limit is None else "-"
    return f"{round(ratio * 100)}%"


_PROMO_DENIED = {
    "already_granted": "No promotional credits were added: this inbox has already had them.",
    "budget_spent": "No promotional credits were added: all of them have been given out.",
}


def _promo_line(credits: dict[str, object]) -> str | None:
    """The promotional credits and their expiry, or why none came; None when neither is said."""
    promo = credits.get("promo")
    if isinstance(promo, dict):
        balance = promo.get("balance", "-")
        noun = "credit" if balance == 1 else "credits"
        return (
            f"{balance} promotional {noun}, for training and evaluation runs on a CPU only. "
            f"Expires {format_local(promo.get('expires_at'))}."
        )
    return _PROMO_DENIED.get(str(credits.get("promo_denial")))


def _render_usage(snapshot: object) -> str:
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    plan = snapshot.get("plan")
    plan = plan if isinstance(plan, dict) else {}
    plan_name = plan.get("display_name") or plan.get("code") or "-"
    lines = [f"Plan: {plan_name}"]
    credits = snapshot.get("credits")
    if isinstance(credits, dict):
        # A promo lot leaves out what runs hold, and is null when they hold all of it.
        note = (
            " (including any promotional credits)"
            if "promo" in credits and credits.get("held")
            else ""
        )
        lines.extend(
            f"{key.capitalize()}: {credits.get(key, '-')}{note if key == 'held' else ''}"
            for key in ("included", "purchased", "held", "balance", "available")
        )
        if promo_line := _promo_line(credits):
            lines.append(promo_line)
    if snapshot.get("read_only_grace"):
        lines.append("Status: READ-ONLY GRACE (usage limit reached)")
    if snapshot.get("pending_plan"):
        lines.append(f"Pending plan: {snapshot['pending_plan']}")

    limits = snapshot.get("limits")
    limits = limits if isinstance(limits, list) else []
    if not limits:
        return "\n".join([*lines, "No limit information returned."])
    rows: list[dict[str, object]] = []
    for item in limits:
        entry = item if isinstance(item, dict) else {}
        current = entry.get("current")
        limit = entry.get("limit")
        if isinstance(current, int | float) and isinstance(limit, int | float):
            remaining: Any = max(limit - current, 0)
        else:
            remaining = None if limit is None else "-"
        rows.append(
            {
                "key": _limit_label(entry.get("key")),
                "current": _format_usage_value(entry.get("key"), current),
                "limit": _format_usage_value(entry.get("key"), limit),
                "remaining": _format_usage_value(entry.get("key"), remaining),
                "bar": _remaining_bar(current, limit),
                "percent": _remaining_percent(current, limit),
            }
        )
    table = render_table(
        (
            Column("Limit type", "key", 32),
            Column("Used", "current", 12, "right"),
            Column("Limit", "limit", 12, "right"),
            Column("Remaining", "remaining", 12, "right"),
            Column("Meter", "bar", 10),
            Column("Available %", "percent", 11, "right"),
        ),
        rows,
    )
    return "\n".join([*lines, "", table])


def cmd_usage(args: argparse.Namespace) -> None:
    """Print the caller's plan and real-time usage against plan limits."""
    if args.history:

        def fetch(cursor: str | None) -> JsonObject:
            return dagnam.account.credit_history(cursor=cursor, limit=args.limit)

        emit_result(
            read_pages(fetch, args),
            output=args.output,
            json_stdout=args.json,
            render_human=lambda value: json.dumps(value, indent=2),
        )
        return
    snapshot = {**dagnam.account.entitlements(), "credits": dagnam.account.credits()}

    emit_result(
        snapshot,
        output=args.output,
        json_stdout=args.json,
        render_human=_render_usage,
    )


def register_account(subparsers: SubParsersAction) -> None:
    """Register the ``version``, ``whoami``, ``usage``, ``logout``, and ``config`` commands."""
    version_cmd = subparsers.add_parser(
        "version",
        help="Show version and environment info.",
        description="Print the dagnam version, Python version, and platform.",
    )
    version_cmd.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    version_cmd.set_defaults(func=cmd_version)

    whoami = subparsers.add_parser(
        "whoami",
        help="Show the current authenticated identity.",
        description="Show email, plan, workspace and credential kind. Manage API keys in Settings.",
    )
    register_workspace(subparsers)
    whoami.add_argument("--json", action="store_true")
    whoami.set_defaults(func=cmd_whoami)

    usage = subparsers.add_parser(
        "usage",
        help="Show plan, usage, and remaining limits.",
        description="Show your plan and real-time usage against plan limits.",
    )
    usage.add_argument("--json", action="store_true", help="Print the full entitlement snapshot.")
    usage.add_argument("--output", help="Write the full entitlement snapshot to this path.")
    usage.add_argument("--history", action="store_true", help="Show credit history.")
    add_page_args(usage)
    usage.set_defaults(func=cmd_usage)

    logout = subparsers.add_parser(
        "logout",
        help="Remove stored credentials.",
        description="Revoke the signed-in session and clear saved credentials.",
    )
    logout.add_argument(
        "--local",
        action="store_true",
        help="Only forget the login on this machine (offline); the session stays live.",
    )
    logout.set_defaults(func=cmd_logout)

    config_cmd = subparsers.add_parser(
        "config",
        help="Inspect and update saved configuration.",
        description="Read and update supported values in ~/.dagnam/config.json.",
    )
    config_sub = config_cmd.add_subparsers(dest="config_command", required=True)
    config_list = config_sub.add_parser(
        "list", help="Print all config values.", description="Print config (api_key masked)."
    )
    config_list.set_defaults(func=cmd_config_list)
    config_get = config_sub.add_parser(
        "get", help="Print one config value.", description="Print a single config value."
    )
    config_get.add_argument("key", help="Config key to read, e.g. api_url.")
    config_get.set_defaults(func=cmd_config_get)
    config_set = config_sub.add_parser(
        "set",
        help="Set a config value.",
        description="Set a supported config value such as training_metrics_path.",
    )
    config_set.add_argument("key", help="Config key to set, e.g. training_metrics_path.")
    config_set.add_argument("value", help="Value to save.")
    config_set.set_defaults(func=cmd_config_set)
    config_unset = config_sub.add_parser(
        "unset",
        help="Unset a config value.",
        description="Unset a supported config value such as training_metrics_path.",
    )
    config_unset.add_argument("key", help="Config key to unset, e.g. training_metrics_path.")
    config_unset.set_defaults(func=cmd_config_unset)
