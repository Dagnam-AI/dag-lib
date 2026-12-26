"""Account, entitlement, and usage - sync SDK surface.

Read-only views of the caller's plan and consumption:

* :func:`entitlements` - plan, period usage, limit statuses, feature flags
* :func:`storage_quota` - storage usage vs. allowance
* :func:`api_key_usage` - per-API-key request counters

Exposed as ``dagnam.account.*`` to match the namespace style used by
``dagnam.projects`` / ``dagnam.deployments``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional
from uuid import UUID

from dagnam._core.auth import get_api_url
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import PermissionDeniedError
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject, ensure_json_array, ensure_json_object


def register(
    email: str, password: str, *, age_16_or_older: bool, api_url: str | None = None
) -> JsonObject:
    """Register without signing in. Verify the email before login.

    Pass ``age_16_or_older=True`` only when the person has confirmed they are 16 or older.
    """
    client = DagnamClient(get_api_url(override=api_url), "")
    return client.register(email, password, age_16_or_older=age_16_or_older)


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
    """Return ``used_bytes`` (everything the storage limit counts) and ``limit_bytes``."""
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
    from_: str | None = None,
    to: str | None = None,
    meter: str | None = None,
    *,
    cursor: str | None = None,
    limit: int | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """One page of usage records, newest first: ``{items, next_cursor}``."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_usage(from_, to, meter, cursor=cursor, limit=limit)


def credit_history(
    *,
    cursor: str | None = None,
    limit: int | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """One page of credit ledger entries, newest first: ``{items, next_cursor}``."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_credit_history(cursor=cursor, limit=limit)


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


def _allowed(read: Callable[[], JsonObject]) -> JsonObject:
    """What ``read`` answers, or nothing when this API key may not ask."""
    try:
        return read()
    except PermissionDeniedError as exc:
        if exc.reason not in ("api_key_not_allowed", "insufficient_scope"):
            raise
        return {}


def identity(
    *, client: DagnamClient | None = None, api_key: str | None = None, api_url: str | None = None
) -> JsonObject:
    """Email, plan, workspace and credential kind; None for what cannot be known."""
    resolved = resolve_client(client, api_key, api_url)
    email = _allowed(resolved.get_me).get("email")
    plan = _allowed(resolved.get_entitlements).get("plan")
    rows = ensure_json_array(_allowed(resolved.list_workspaces).get("items", []))
    # With more than one workspace, which one the credential acts in is not knowable here.
    current = ensure_json_object(rows[0]) if len(rows) == 1 else {}
    return {
        "email": email,
        "plan": None if plan is None else ensure_json_object(plan)["display_name"],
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
