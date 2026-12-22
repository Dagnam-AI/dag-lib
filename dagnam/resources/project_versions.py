"""Architecture versions of a project — sync SDK surface.

Exposed on ``dagnam.projects``; wraps ``/v2/projects/{id}/versions``.
"""

from __future__ import annotations

from typing import Optional

from dagnam._core.client import DagnamClient
from dagnam._core.pagination import page_params
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject


def list_versions(
    project_id: str,
    *,
    limit: int = 20,
    cursor: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One page of a project's architecture versions: ``{items, total, next_cursor}``.

    >>> dagnam.projects.list_versions("proj_abc")["items"]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_project_versions(str(project_id), limit=limit, **page_params(None, cursor))


def get_version(
    project_id: str,
    version_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Get one architecture version (full diagram state + config)."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_project_version(str(project_id), str(version_id))


def compare_versions(
    project_id: str,
    version_a: str,
    version_b: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Compare two architecture versions of a project."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.compare_project_versions(str(project_id), str(version_a), str(version_b))


def restore_version(
    project_id: str,
    version_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Restore a project to a prior version (creates a new current version)."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.restore_project_version(str(project_id), str(version_id))


def delete_version(
    project_id: str,
    version_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Delete one architecture version."""
    resolved = resolve_client(client, api_key, api_url)
    resolved.delete_project_version(str(project_id), str(version_id))


def latest_version(
    project_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Get the current (latest) architecture version of a project."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_latest_project_version(str(project_id))


__all__ = [
    "compare_versions",
    "delete_version",
    "get_version",
    "latest_version",
    "list_versions",
    "restore_version",
]
