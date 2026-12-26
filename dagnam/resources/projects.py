"""Project management — sync SDK surface.

Wraps the ``/v2/projects`` routes on top of
:class:`dagnam.client.DagnamClient`.

The module exposes plain functions (``dagnam.projects.list(...)``) to
match the Phase 3 style (``dagnam.inference``, ``dagnam.deployments``).
"""

from __future__ import annotations

from builtins import list as builtin_list
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional
from uuid import UUID

from dagnam_contracts import (
    normalize_architecture_config,
    normalize_diagram_state,
    validate_architecture,
)

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import ArchitectureValidationError
from dagnam._core.pagination import page_params
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject, JsonValue, QueryValue, ensure_json_value
from dagnam.resources.project_versions import (
    compare_versions,
    delete_version,
    get_version,
    latest_version,
    list_versions,
    restore_version,
)


def _stringify_id(value: object) -> str:
    return str(value)


# ---------------------------------------------------------------------------
# Read operations
# ---------------------------------------------------------------------------


def list(
    *,
    limit: int = 20,
    cursor: Optional[str] = None,
    framework: Optional[str] = None,
    visibility: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    search: Optional[str] = None,
    sort_by: str = "updated_at",
    order: str = "desc",
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One page of your projects: ``{items, total, next_cursor}``.

    ``dagnam.iter_items`` walks every page::

        dagnam.iter_items(lambda c: dagnam.projects.list(cursor=c))

    >>> dagnam.projects.list(framework="pytorch")["items"]
    """
    resolved = resolve_client(client, api_key, api_url)
    params: dict[str, QueryValue] = {
        **page_params(limit, cursor),
        "sort_by": sort_by,
        "order": order,
    }
    if framework is not None:
        params["framework"] = framework
    if visibility is not None:
        params["visibility"] = visibility
    if tags is not None:
        params["tags"] = ",".join(tags)
    if search is not None:
        params["search"] = search
    return resolved.list_projects(**params)


def get(
    project_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch a single project record."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_project(_stringify_id(project_id))


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------


def create(
    title: str,
    *,
    framework: str = "pytorch",
    description: Optional[str] = None,
    visibility: str = "private",
    tags: Optional[Sequence[str]] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Create a new project.

    >>> proj = dagnam.projects.create("My Model", framework="pytorch")
    """
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {
        "title": title,
        "framework": framework,
        "visibility": visibility,
    }
    if description is not None:
        payload["description"] = description
    if tags is not None:
        tag_values: builtin_list[JsonValue] = [tag for tag in tags]
        payload["tags"] = tag_values
    return resolved.create_project(payload)


def update(
    project_id: str,
    *,
    clear_description: bool = False,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
    **kwargs: JsonValue,
) -> JsonObject:
    """Update project fields (title, description, framework, visibility, tags).

    A field that is left out, or ``None``, stays. ``clear_description=True`` removes
    the description.

    >>> dagnam.projects.update("proj_abc", title="New Title")
    """
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {}
    for key in ("title", "description", "framework", "visibility", "tags"):
        if kwargs.get(key) is not None:
            payload[key] = kwargs[key]
    if clear_description:
        if "description" in payload:
            raise ValueError("Pass description or clear_description, not both")
        payload["description"] = None
    return resolved.update_project(_stringify_id(project_id), payload)


def delete(
    project_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Delete a project."""
    resolved = resolve_client(client, api_key, api_url)
    resolved.delete_project(_stringify_id(project_id))


def list_deleted(
    *,
    limit: int = 20,
    cursor: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One page of your deleted projects, newest deletion first."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_deleted_projects(limit=limit, cursor=cursor)


def restore(
    project_id: str,
    *,
    revoke_share_links: Optional[bool] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Restore a deleted project with its versions.

    A project with live share links needs ``revoke_share_links`` set either way.

    >>> dagnam.projects.restore("proj_abc", revoke_share_links=True)
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.restore_project(_stringify_id(project_id), revoke_share_links)


def duplicate(
    project_id: str,
    *,
    title: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Duplicate an existing project.

    >>> copy = dagnam.projects.duplicate("proj_abc", title="Copy of My Model")
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.duplicate_project(_stringify_id(project_id), title=title)


def save_architecture(
    project_id: str,
    diagram_state: JsonValue,
    architecture_config: JsonValue,
    *,
    commit_message: Optional[str] = None,
    validate_locally: bool = True,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Save the architecture (diagram state + config) for a project.

    When ``validate_locally`` is true (default), the diagram is validated against
    the shared component schema first and an ``ArchitectureValidationError`` is
    raised *before* any network call if a parameter is invalid (e.g. bare-int
    padding) — mirroring the Studio's gate and the backend's authoritative one.
    Set ``validate_locally=False`` to bypass the check for power users.

    Legacy-but-valid forms the validator tolerates (bare ``'same'``/``'valid'``
    padding strings) are then upgraded to canonical typed form before persisting,
    so an SDK-built model can never be saved in a state the Studio would reject.
    """
    if validate_locally and isinstance(diagram_state, Mapping):
        # Only error-severity diagnostics block persistence; non-blocking
        # advisories (warning/info) are surfaced by the Studio/CLI, not the gate.
        blocking = [e for e in validate_architecture(diagram_state) if e.severity == "error"]
        if blocking:
            raise ArchitectureValidationError(blocking)
    resolved = resolve_client(client, api_key, api_url)
    # ``ensure_json_value`` stays: it is a real runtime check on the last hop
    # before the wire, not a type workaround. The ``cast("Any", ...)`` that used
    # to wrap each argument is gone — dagnam-contracts 0.1.3 made its
    # ``JsonValue`` recursive, so its normalizers now accept ours directly
    # instead of denoting the same runtime domain through an unassignable type.
    payload: JsonObject = {
        "diagram_state": ensure_json_value(normalize_diagram_state(diagram_state)),
        "architecture_config": ensure_json_value(
            normalize_architecture_config(architecture_config)
        ),
    }
    if commit_message is not None:
        payload["commit_message"] = commit_message
    return resolved.save_architecture(_stringify_id(project_id), payload)


# ---------------------------------------------------------------------------
# DAG import
# ---------------------------------------------------------------------------


def import_dag(
    ir: JsonValue,
    title: str,
    *,
    framework: str = "pytorch",
    description: Optional[str] = None,
    visibility: str = "private",
    tags: Optional[Sequence[str]] = None,
    commit_message: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Import a DAG IR as a new project.

    >>> proj = dagnam.projects.import_dag(ir_dict, "Imported Model")
    """
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {
        "ir": ir,
        "title": title,
        "framework": framework,
        "visibility": visibility,
    }
    if description is not None:
        payload["description"] = description
    if tags is not None:
        tag_values: builtin_list[JsonValue] = [tag for tag in tags]
        payload["tags"] = tag_values
    if commit_message is not None:
        payload["commit_message"] = commit_message
    return resolved.import_dag(payload)


def import_dag_existing(
    project_id: str,
    ir: JsonValue,
    *,
    commit_message: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Import a DAG IR into an existing project."""
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {"ir": ir}
    if commit_message is not None:
        payload["commit_message"] = commit_message
    return resolved.import_dag_existing(_stringify_id(project_id), payload)


# ---------------------------------------------------------------------------
# Bulk & dataset operations
# ---------------------------------------------------------------------------


def bulk_delete(
    project_ids: Sequence[str],
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Delete many projects: ``{"deleted": [id], "refused": [{"id", "code"}]}``."""
    resolved = resolve_client(client, api_key, api_url)
    ids = [_stringify_id(pid) for pid in project_ids]
    return resolved.bulk_delete_projects(ids)


def link_dataset(
    project_id: str,
    dataset_id: str,
    role: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Link a dataset to a project with the given role."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.link_dataset(_stringify_id(project_id), _stringify_id(dataset_id), role)


def get_datasets(
    project_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """The project's datasets by role, plus the ``unavailable`` ids you can no longer read."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_project_datasets(_stringify_id(project_id))


def unlink_dataset(
    project_id: str,
    dataset_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Unlink a dataset from a project."""
    resolved = resolve_client(client, api_key, api_url)
    resolved.unlink_dataset(
        _stringify_id(project_id),
        _stringify_id(dataset_id),
    )


# ---------------------------------------------------------------------------
# Thumbnail
# ---------------------------------------------------------------------------


def upload_project_thumbnail(
    project_id: str,
    path: str | Path,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Upload a project thumbnail (PNG, JPEG or WebP), returning ``{"upload": ...}``.

    The platform processes the image after the upload; the project shows it once it has.

    >>> dagnam.upload_project_thumbnail("proj_abc", "thumb.png")["upload"]["id"]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.upload_project_thumbnail(_stringify_id(project_id), path)


def download_project_thumbnail(
    project_id: str,
    out: str | Path | None = None,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> Path:
    """Download a project's thumbnail image into ``out`` (default: current dir)."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.download_project_thumbnail(_stringify_id(project_id), out or ".")


# ---------------------------------------------------------------------------
# Share links
# ---------------------------------------------------------------------------


def list_shares(
    project_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """The project's public share links, working ones first: ``{items, next_cursor}``.

    A link is named by its id and the first characters of its token; the whole
    link was shown only when it was made.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_project_shares(_stringify_id(project_id))


def revoke_share(
    project_id: str | UUID,
    share_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Revoke a share link: it stops working at once and cannot be restored."""
    resolved = resolve_client(client, api_key, api_url)
    resolved.revoke_project_share(_stringify_id(project_id), share_id)


__all__ = [
    "bulk_delete",
    "compare_versions",
    "create",
    "delete",
    "delete_version",
    "download_project_thumbnail",
    "duplicate",
    "get",
    "get_datasets",
    "get_version",
    "import_dag",
    "import_dag_existing",
    "latest_version",
    "link_dataset",
    "list",
    "list_deleted",
    "list_shares",
    "list_versions",
    "restore",
    "restore_version",
    "revoke_share",
    "save_architecture",
    "unlink_dataset",
    "update",
    "upload_project_thumbnail",
]
