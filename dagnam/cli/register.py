"""Register command handler: terminal-only account onboarding."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import getpass
import sys
from typing import TYPE_CHECKING

import dagnam
from dagnam._core.exceptions import APIError, DagnamError
from dagnam.cli.common import error, format_ascii_art

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction

_AGE_REFUSAL = "Confirm that you are 16 or older to create an account."


def _confirm_age(input_func: Callable[[str], str]) -> None:
    """Ask at a terminal; anything but a yes, or no terminal to ask at, ends here."""
    if not sys.stdin.isatty():
        error(_AGE_REFUSAL, hint="Pass --age-16-or-older to confirm it without a prompt.")
    if input_func("Are you 16 or older? [y/N] ").strip().lower() not in ("y", "yes"):
        error(_AGE_REFUSAL)


def cmd_register(
    args: argparse.Namespace,
    getpass_func: Callable[[str], str] | None = None,
    input_func: Callable[[str], str] | None = None,
) -> None:
    """Register and leave the existing credential untouched."""
    api_url = getattr(args, "api_url", None)

    print(f"{format_ascii_art()}\n")
    print("Create a Dagnam.AI account.\n")

    if not args.age_16_or_older:
        _confirm_age(input_func or input)

    email = (input_func or input)("Email: ").strip()
    if not email:
        error("Email cannot be empty.")

    pw = (getpass_func or getpass.getpass)("Password: ")
    if not pw:
        error("Password cannot be empty.")
    pw_confirm = (getpass_func or getpass.getpass)("Confirm password: ")
    if pw != pw_confirm:
        error("Passwords do not match.")

    try:
        dagnam.account.register(email, pw, age_16_or_older=True, api_url=api_url)
    except APIError as exc:
        # A 403 whose body names verification (the email gate) gets the inbox
        # guidance. Any other 403, such as a suspended account or one pending
        # deletion, keeps the server's own reason verbatim, never masked by a
        # misleading "check your inbox" message.
        if exc.status_code == 403 and "verif" in exc.message.lower():
            error(
                "Your account needs email verification - check your inbox, then run `dagnam login`."
            )
        error(f"Registration failed: {exc}")
    except DagnamError as exc:
        error(f"Registration failed: {exc}")

    print("Account created. Verify your email, then run `dagnam login`.")


def _register(args: argparse.Namespace) -> None:
    cmd_register(args, getpass.getpass, input)


def register_register(subparsers: SubParsersAction) -> None:
    """Register the ``register`` command on the top-level subparsers."""
    register_cmd = subparsers.add_parser(
        "register",
        help="Create an account and verify your email.",
    )
    register_cmd.add_argument(
        "--age-16-or-older",
        action="store_true",
        help="Confirm that you are 16 or older (asked at a terminal without it).",
    )
    register_cmd.add_argument("--api-url", help="API base URL (default: https://api.dagnam.ai).")
    register_cmd.set_defaults(func=_register)
