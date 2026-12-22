"""Account, entitlement, and usage - sync SDK surface.

Read-only views of the caller's plan and consumption:

* :func:`entitlements` - plan, period usage, limit statuses, feature flags
* :func:`storage_quota` - dataset storage usage vs. allowance
* :func:`api_key_usage` - per-API-key request counters

Exposed as ``dagnam.account.*`` to match the namespace style used by
``dagnam.projects`` / ``dagnam.deployments``.
"""

from __future__ import annotations

from typing import Optional
from uuid import UUID

from dagnam._core.auth import get_api_url
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import PermissionDeniedError
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject, ensure_json_array, ensure_json_object


def register(email: str, password: str, *, api_url: str | None = None) -> JsonObject:
    """Register without signing in. Verify the email before login."""
    return DagnamClient(get_api_url(override=api_url), "").register(email, password)


def entitlements(
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return the current credential's entitlement snapshot.

    Includes ``plan``, ``period`` usage, per-limit ``limits``, ``features``,
    and the ``read_only_grace`` flag.

    >>> dagnam.account.entitlements()["plan"]["code"]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_entitlements()


def storage_quota(
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return dataset storage usage and remaining allowance."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_storage_quota()


def api_key_usage(
    key_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return usage counters for a single API key."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_api_key_usage(str(key_id))


def get_public_profile(
    username: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return a user's public profile by username."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_public_profile(username)


def credits(
    *, client: DagnamClient | None = None, api_key: str | None = None, api_url: str | None = None
) -> JsonObject:
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_credits()


def usage(
    from_: str,
    to: str,
    meter: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_usage(from_, to, meter)


def credit_history(
    *, client: DagnamClient | None = None, api_key: str | None = None, api_url: str | None = None
) -> JsonObject:
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_credit_history()


def workspaces(
    *, client: DagnamClient | None = None, api_key: str | None = None, api_url: str | None = None
) -> JsonObject:
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_workspaces()


def plans(
    *, client: DagnamClient | None = None, api_key: str | None = None, api_url: str | None = None
) -> JsonObject:
    resolved = client or DagnamClient(get_api_url(override=api_url), "")
    return resolved.list_plans()


def identity(
    *, client: DagnamClient | None = None, api_key: str | None = None, api_url: str | None = None
) -> JsonObject:
    resolved = resolve_client(client, api_key, api_url)
    try:
        email = resolved.get_me()["email"]
    except PermissionDeniedError as exc:
        if exc.reason != "api_key_not_allowed":
            raise
        email = None
    plan = ensure_json_object(resolved.get_entitlements()["plan"])
    rows = [
        ensure_json_object(item) for item in ensure_json_array(resolved.list_workspaces()["items"])
    ]
    current = next(
        (row for row in rows if row.get("kind") == "personal"), rows[0] if len(rows) == 1 else {}
    )
    return {
        "email": email,
        "plan": plan["display_name"],
        "workspace": current.get("name"),
        "credential": "session" if resolved.api_key.startswith("dat_") else "key",
    }


__all__ = [
    "api_key_usage",
    "credit_history",
    "credits",
    "entitlements",
    "get_public_profile",
    "identity",
    "plans",
    "register",
    "storage_quota",
    "usage",
    "workspaces",
]
