"""Browser authorization and verified API-key login."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import getpass
from pathlib import Path
import sys
from typing import TYPE_CHECKING
import webbrowser

from dagnam._core import auth, config, credential_store as store, signin
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import PermissionDeniedError
from dagnam.cli.common import error, print_next_step

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction

DEFAULT_TRAINING_METRICS_PATH = (
    Path.home() / ".dagnam" / "training-metrics" / "dagnam_metrics.jsonl"
)


def _verify_key(api_url: str, key: str) -> None:
    client = DagnamClient(api_url, key)
    try:
        client.get_me()
    except PermissionDeniedError as exc:
        # Session-only identity endpoints reject even valid keys.
        if exc.reason != "api_key_not_allowed":
            raise
        client.get_entitlements()


def cmd_login(
    args: argparse.Namespace,
    getpass_func: Callable[[str], str] | None = None,
    input_func: Callable[[str], str] | None = None,
) -> None:
    api_url = auth.get_api_url(override=args.api_url).rstrip("/")
    if args.key:
        print("Manage API keys in Settings > Security.")
        previous = config.load_config()
        legacy = previous.get("api_key")
        if (
            not isinstance(legacy, str)
            or previous.get("api_url", "https://api.dagnam.ai") != api_url
        ):
            legacy = ""
        prompt = "API key (press Enter to move your saved key): " if legacy else "API key: "
        secret = (getpass_func or getpass.getpass)(prompt).strip() or legacy
        if not secret:
            error("API key cannot be empty.")
        _verify_key(api_url, secret)
        kind = "key"
    else:
        pending = signin.begin(api_url, auth.get_web_url(), device_name="Dagnam CLI")
        with pending.listener:
            if args.no_browser or not webbrowser.open(pending.authorize_url):
                print(pending.authorize_url, flush=True)
            session = signin.finish(pending)
        kind, secret = "session", session.dump()

    metrics = args.training_metrics_path
    if not metrics and sys.stdin is not None and sys.stdin.isatty():
        metrics = (input_func or input)(
            f"Training metrics path [{DEFAULT_TRAINING_METRICS_PATH}]: "
        ).strip()
    with store.lock():
        settings = config.load_config()
        settings.pop("api_key", None)
        settings["api_url"] = api_url
        settings["training_metrics_path"] = (
            metrics or settings.get("training_metrics_path") or str(DEFAULT_TRAINING_METRICS_PATH)
        )
        store.save(kind, secret)
        config.save_config(settings)
    print("Signed in.")
    print_next_step("dagnam projects list")


def register_login(subparsers: SubParsersAction) -> None:
    login = subparsers.add_parser("login", help="Sign in through a browser or use an API key.")
    mode = login.add_mutually_exclusive_group()
    mode.add_argument("--key", action="store_true", help="Prompt for an API key from Settings.")
    mode.add_argument(
        "--no-browser", action="store_true", help="Print the URL for manual browser sign-in."
    )
    login.add_argument("--api-url", help="API base URL (default: https://api.dagnam.ai).")
    login.add_argument(
        "--training-metrics-path",
        help="Persist the local generated-training metrics JSONL path.",
    )
    login.set_defaults(func=cmd_login)
