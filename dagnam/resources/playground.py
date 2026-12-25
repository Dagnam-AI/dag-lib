"""The Playground: a deployment's task contract and the sessions saved against it.

A session is what was on screen when it was saved; the platform keeps at most 200
of yours and shows one to whoever its ``visibility`` names inside your workspace.
"""

from __future__ import annotations

from typing import Optional

from dagnam._core.client import DagnamClient
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject


def contract(
    deployment_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """``{deployment_id, contract}``: what a Playground session of it is made of.

    The contract names the ``renderer_key`` and ``contract_version`` a session is
    saved with, and the input and output shapes.
    """
    return resolve_client(client, api_key, api_url).get_playground_contract(deployment_id)


def list_sessions(
    *,
    deployment_id: Optional[str] = None,
    mine: Optional[bool] = None,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One page of the sessions you can read, last changed first: ``{items, next_cursor}``.

    ``mine=True`` leaves only your own, ``mine=False`` only other people's.
    """
    return resolve_client(client, api_key, api_url).list_playground_sessions(
        deployment_id=deployment_id, mine=mine, limit=limit, cursor=cursor
    )


def get_session(
    session_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One saved session, with its ``state``."""
    return resolve_client(client, api_key, api_url).get_playground_session(session_id)


def create_session(
    deployment_id: str,
    *,
    title: str,
    state: JsonObject,
    renderer_key: str,
    contract_version: str,
    visibility: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Save a session against one of your deployments.

    ``renderer_key`` and ``contract_version`` come from :func:`contract`.
    ``visibility`` is ``everyone`` (the default), ``staff``, ``owners`` or
    ``private``, up to what your role may choose.
    """
    payload: JsonObject = {
        "deployment_id": deployment_id,
        "title": title,
        "state": state,
        "renderer_key": renderer_key,
        "contract_version": contract_version,
    }
    if visibility is not None:
        payload["visibility"] = visibility
    return resolve_client(client, api_key, api_url).create_playground_session(payload)


def update_session(
    session_id: str,
    *,
    title: Optional[str] = None,
    state: Optional[JsonObject] = None,
    visibility: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Change a session; what is left out stays. Only its creator changes ``visibility``."""
    payload: JsonObject = {}
    if title is not None:
        payload["title"] = title
    if state is not None:
        payload["state"] = state
    if visibility is not None:
        payload["visibility"] = visibility
    return resolve_client(client, api_key, api_url).update_playground_session(session_id, payload)


def delete_session(
    session_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Delete a saved session. It cannot be restored."""
    resolve_client(client, api_key, api_url).delete_playground_session(session_id)


__all__ = [
    "contract",
    "create_session",
    "delete_session",
    "get_session",
    "list_sessions",
    "update_session",
]
