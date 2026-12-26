"""Browser authorization and verified API-key login."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import getpass
from pathlib import Path
import platform
import sys
from typing import TYPE_CHECKING
import webbrowser

from dagnam._core import auth, config, credential_store as store, device_signin, signin
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import AuthError, DagnamError
from dagnam.cli.common import error, print_next_step

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction

DEFAULT_TRAINING_METRICS_PATH = (
    Path.home() / ".dagnam" / "training-metrics" / "dagnam_metrics.jsonl"
)


def _device_name() -> str:
    """This computer's name, as the approval page, sessions list and new-device mail show it.

    The service takes 1 to 64 characters with no control or direction characters.
    """
    printable = "".join(filter(str.isprintable, platform.node())).strip()
    return printable[:64].strip() or "Dagnam CLI"


def _previous_session() -> signin.Session | None:
    try:
        saved = store.load()
        return signin.Session.load(saved[1]) if saved and saved[0] == "session" else None
    except AuthError:
        # It may still be live, and stays so: say it, as logout does.
        print(
            "Note: the previous login could not be read, so it was not ended. "
            "Check your sessions in Settings.",
            file=sys.stderr,
        )
        return None


def _end(session: signin.Session, what: str) -> None:
    try:
        signin.revoke(session)
    except DagnamError:
        print(f"Note: {what} could not be ended. End it in Settings.", file=sys.stderr)


def _signed_in_as(api_url: str, session: signin.Session) -> str:
    """Name the account, so a sign-in approved by someone else is noticed."""
    try:
        email = DagnamClient(api_url, signin.AccessToken.of(session)).get_me().get("email")
    except DagnamError:
        email = None
    return f"Signed in as {email}." if email else "Signed in."


def _key_from_prompt(api_url: str, getpass_func: Callable[[str], str] | None) -> str:
    print("Manage API keys in Settings > Security.")
    previous = config.load_config()
    legacy = previous.get("api_key")
    saved_url = str(previous.get("api_url", "https://api.dagnam.ai")).rstrip("/")
    if not isinstance(legacy, str) or saved_url != api_url:
        legacy = ""
    prompt = "API key (press Enter to move your saved key): " if legacy else "API key: "
    secret = (getpass_func or getpass.getpass)(prompt).strip() or legacy
    if not secret:
        error("API key cannot be empty.")
    # This route takes a key of any scope, so a narrow key can be stored too.
    DagnamClient(api_url, secret).get_account_standing()
    return secret


def _website(api_url: str) -> str:
    """The website to sign in on, chosen by this computer and never by the API's answer."""
    web_url = auth.get_web_url(api_url)
    if not web_url:
        error("No website is known for this API URL. Set DAGNAM_WEB_URL.")
    return web_url


def _browser_session(api_url: str, *, no_browser: bool) -> signin.Session:
    pending = signin.begin(api_url, _website(api_url), device_name=_device_name())
    with pending.listener:
        if no_browser:
            print(pending.authorize_url, flush=True)
        elif not webbrowser.open(pending.authorize_url):
            print(pending.authorize_url, flush=True)
            print(
                "No browser could be opened here. If yours is on another computer, stop this "
                "and run: dagnam login --device",
                file=sys.stderr,
                flush=True,
            )
        return signin.finish(pending)


def _device_session(api_url: str) -> signin.Session:
    pending = device_signin.begin(api_url, _website(api_url), device_name=_device_name())
    print(
        f"Open {pending.verification_uri} and enter the code {pending.user_code}",
        flush=True,
    )
    return device_signin.finish(pending)


def cmd_login(
    args: argparse.Namespace,
    getpass_func: Callable[[str], str] | None = None,
    input_func: Callable[[str], str] | None = None,
) -> None:
    api_url = auth.get_api_url(override=args.api_url).rstrip("/")
    # Asked before signing in: an interrupted prompt must not leave a session nobody holds.
    metrics = args.training_metrics_path
    if not metrics and sys.stdin is not None and sys.stdin.isatty():
        metrics = (input_func or input)(
            f"Training metrics path [{DEFAULT_TRAINING_METRICS_PATH}]: "
        ).strip()
    session = None
    if args.key:
        # Bound to its API: an interrupted login cannot send it to the previously saved one.
        key = signin.BoundKey(_key_from_prompt(api_url, getpass_func), api_url)
        kind, secret = "key", key.dump()
    else:
        session = (
            _device_session(api_url)
            if args.device
            else _browser_session(api_url, no_browser=args.no_browser)
        )
        kind, secret = "session", session.dump()

    stored = False
    try:
        with store.lock():
            settings = config.load_config()
            settings.pop("api_key", None)
            settings["api_url"] = api_url
            settings["training_metrics_path"] = (
                metrics
                or settings.get("training_metrics_path")
                or str(DEFAULT_TRAINING_METRICS_PATH)
            )
            replaced = _previous_session()
            if store.save(kind, secret):
                print(
                    "Note: the system keychain refused the login; it is saved in "
                    f"{config.CONFIG_DIR / 'credentials.json'} instead.",
                    file=sys.stderr,
                )
            stored = True
            # Saved first: an interrupted revoke must not leave the new login half set up.
            config.save_config(settings)
            if replaced is not None:
                _end(replaced, "the session this replaced")
    finally:
        if session is not None and not stored:
            _end(session, "the new session, which was not saved,")
    print(_signed_in_as(api_url, session) if session else "Signed in.")
    print_next_step("dagnam projects list")


def register_login(subparsers: SubParsersAction) -> None:
    login = subparsers.add_parser("login", help="Sign in through a browser or use an API key.")
    mode = login.add_mutually_exclusive_group()
    mode.add_argument("--key", action="store_true", help="Prompt for an API key from Settings.")
    mode.add_argument(
        "--no-browser", action="store_true", help="Print the URL for manual browser sign-in."
    )
    mode.add_argument(
        "--device",
        action="store_true",
        help="Type a code in a browser on another computer (SSH, hosted notebooks).",
    )
    login.add_argument("--api-url", help="API base URL (default: https://api.dagnam.ai).")
    login.add_argument(
        "--training-metrics-path",
        help="Persist the local generated-training metrics JSONL path.",
    )
    login.set_defaults(func=cmd_login)
