"""Dataset upload — sync SDK surface.

Provides file and URL-based dataset upload via
:class:`dagnam.client.DagnamClient`.  URL uploads return a
:class:`~dagnam.lro.LongRunningOperation` that polls until the
server-side ingestion completes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Callable, Optional

from dagnam._core.client import DagnamClient
from dagnam._core.lro import LongRunningOperation
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject


def _operation(
    client: DagnamClient, initial: JsonObject, dataset_id: str | None = None
) -> LongRunningOperation:
    identifier = initial.get(
        "id" if dataset_id is not None else "dataset_id" if "dataset_id" in initial else "id"
    )
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Expected a dataset or operation id")
    if dataset_id is None:
        return LongRunningOperation(
            poll=lambda: client.get_dataset(identifier),
            success_states={"completed"},
            failure_states={"failed", "rejected"},
            state_key="analysis_status",
            error_key="analysis_error",
            name=f"dataset {identifier}",
            initial=initial,
        )
    return LongRunningOperation(
        poll=lambda: client.get_dataset_operation(dataset_id, identifier),
        success_states={"succeeded"},
        failure_states={"failed", "rejected", "cancelled"},
        error_key="error_code",
        name=f"operation {identifier}",
        initial=initial,
    )


def list(
    *,
    scope: str = "all",
    source_type: str | None = None,
    dataset_type: str | None = None,
    format: str | None = None,
    analysis_status: str | None = None,
    search: str | None = None,
    sort_by: str | None = None,
    order: str | None = None,
    limit: int | None = None,
    cursor: str | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """One page of visible datasets, optionally restricted to your own."""
    return resolve_client(client, api_key, api_url).list_datasets(
        scope=scope,
        source_type=source_type,
        dataset_type=dataset_type,
        format=format,
        analysis_status=analysis_status,
        search=search,
        sort_by=sort_by,
        order=order,
        limit=limit,
        cursor=cursor,
    )


def split_by_ratio(
    dataset_id: str,
    version_id: str,
    ratios: Mapping[str, float],
    *,
    seed: int | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Create splits from fractions that sum to one."""
    return resolve_client(client, api_key, api_url).split_by_ratio(
        dataset_id, version_id, ratios, seed=seed
    )


def list_version_reports(
    dataset_id: str,
    version_id: str,
    *,
    cursor: str | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Read a page of reports for a dataset version."""
    return resolve_client(client, api_key, api_url).list_version_reports(
        dataset_id, version_id, cursor=cursor
    )


def runs(
    dataset_id: str,
    *,
    cursor: str | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """One page of your workspace's training runs that read a dataset, newest first.

    Each item has ``job_id``, ``project_name``, ``status``, ``roles``, ``dataset_version_id``
    and ``created_at``. An API key needs the training read scope as well as the dataset one.

    >>> dagnam.datasets.runs("ds-1")
    """
    return resolve_client(client, api_key, api_url).list_dataset_runs(dataset_id, cursor=cursor)


def list_versions(
    dataset_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """List a dataset's versions (``GET /v2/datasets/{id}/versions``).

    >>> dagnam.datasets.list_versions("ds-1")
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_dataset_versions(dataset_id)


def get(
    dataset_id: str,
    *,
    version: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch one dataset's metadata by id (``GET /v2/datasets/{id}/meta``).

    Mirrors the frontend picker reading a single dataset; delegates to the client
    ``get_dataset_meta``. Pass ``version`` to pin a specific dataset version.

    >>> dagnam.datasets.get("ds-1")["name"]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_dataset_meta(dataset_id, version=version)


def upload(
    path: str,
    name: str,
    dataset_type: str,
    format: str,
    *,
    description: Optional[str] = None,
    visibility: str = "private",
    license: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], object]] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> LongRunningOperation:
    """Upload a local dataset file and return its analysis operation.

    >>> result = dagnam.datasets.upload(
    ...     "data.csv",
    ...     name="my-dataset",
    ...     dataset_type="tabular",
    ...     format="csv",
    ... )
    """
    resolved = resolve_client(client, api_key, api_url)
    initial = resolved.upload_dataset(
        file_path=path,
        name=name,
        dataset_type=dataset_type,
        format=format,
        description=description,
        visibility=visibility,
        license=license,
        progress_cb=progress_cb,
    )
    return _operation(resolved, initial)


def upload_from_url(
    url: str,
    name: str,
    dataset_type: str,
    format: str,
    *,
    description: Optional[str] = None,
    visibility: str = "private",
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> LongRunningOperation:
    """Start a server-side dataset import from a URL and return an LRO.

    >>> op = dagnam.datasets.upload_from_url(
    ...     "https://example.com/data.csv",
    ...     name="remote-ds",
    ...     dataset_type="tabular",
    ...     format="csv",
    ... )
    >>> ds = op.wait(timeout=600).result()
    """
    resolved = resolve_client(client, api_key, api_url)
    initial = resolved.upload_dataset_from_url(
        url=url,
        name=name,
        dataset_type=dataset_type,
        format=format,
        description=description,
        visibility=visibility,
    )
    return _operation(resolved, initial)


def create_explicit_splits(
    dataset_id: str,
    version_id: str,
    memberships: Mapping[str, Sequence[int]],
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> LongRunningOperation:
    """Split a dataset version by explicit row membership and return an LRO.

    ``memberships`` maps a split name to the row indices it owns, e.g.
    ``{"train": [0, 1, 2], "test": [3]}``. The server preflights the indices
    against the version's row count (a 422 surfaces immediately) and then
    materializes the splits in a task the LRO polls.
    """
    resolved = resolve_client(client, api_key, api_url)
    initial = resolved.create_explicit_splits(dataset_id, version_id, memberships)
    return _operation(resolved, initial, dataset_id)


def scan_pii(
    dataset_id: str,
    version_id: str,
    policy: Optional[Mapping[str, str]] = None,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> LongRunningOperation:
    """Scan a dataset version for PII and return an LRO over the scan task.

    With no ``policy`` (the default) the scan only reports. A policy maps a
    finding class to ``redact``, ``drop`` or ``ignore``; classes left out are
    ignored. The task result carries the findings plus ``pass_list`` — the
    classes that were looked for — so a clean report is never read as more
    than it is.
    """
    resolved = resolve_client(client, api_key, api_url)
    initial = resolved.scan_pii(dataset_id, version_id, policy)
    return _operation(resolved, initial, dataset_id)


def preview_dataset(
    dataset_id: str,
    rows: int = 10,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Preview a dataset's samples and statistics.

    >>> dagnam.preview_dataset("ds-1", rows=5)["samples"]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.preview_dataset(dataset_id, rows=rows)


def update_dataset(
    dataset_id: str,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    visibility: Optional[str] = None,
    clear_description: bool = False,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Update a dataset's name, description, and/or visibility.

    At least one of ``name``/``description``/``visibility`` must be provided.

    >>> dagnam.update_dataset("ds-1", name="renamed")
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.update_dataset(
        dataset_id,
        name=name,
        description=description,
        visibility=visibility,
        clear_description=clear_description,
    )


def delete_dataset(
    dataset_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Delete a dataset. It can be restored with :func:`restore` for 7 days."""
    resolved = resolve_client(client, api_key, api_url)
    resolved.delete_dataset(dataset_id)


def list_deleted(
    *,
    limit: int | None = None,
    cursor: str | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """One page of deleted datasets that can still be restored.

    Each item has ``id``, ``name``, ``size_bytes``, ``deleted_at`` and ``restorable_until``.

    >>> dagnam.datasets.list_deleted()["items"]
    """
    return resolve_client(client, api_key, api_url).list_deleted_datasets(
        limit=limit, cursor=cursor
    )


def restore(
    dataset_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Undo a delete, within 7 days of it. Answers the dataset.

    >>> dagnam.datasets.restore("ds-1")
    """
    return resolve_client(client, api_key, api_url).restore_dataset(dataset_id)


def delete_version(
    dataset_id: str,
    version_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> None:
    """Delete one version of a dataset.

    A version that is in use is refused with an :class:`~dagnam.APIError` whose ``code`` is
    ``version_in_use`` and whose message names why: ``current``, ``pinned``, ``has_children``,
    ``named_by_run``, ``under_operation`` or ``audit_candidate``.

    >>> dagnam.datasets.delete_version("ds-1", "v-1")
    """
    resolve_client(client, api_key, api_url).delete_dataset_version(dataset_id, version_id)


def cancel_operation(
    dataset_id: str,
    operation_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Cancel an operation on a dataset version, such as a split or a PII scan.

    Answers the operation. One that is already over is refused with an :class:`~dagnam.APIError`
    whose ``code`` is ``operation_not_cancellable``.

    >>> dagnam.datasets.cancel_operation("ds-1", "op-1")
    """
    return resolve_client(client, api_key, api_url).cancel_dataset_operation(
        dataset_id, operation_id
    )


def update_dataset_roles(
    dataset_id: str,
    column_roles: dict[str, str],
    task_type_hint: Optional[str] = None,
    *,
    roles_version: Optional[int] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Set a dataset's per-column roles (and an optional task-type hint).

    The save names the ``roles_version`` it was made against (the dataset read carries it);
    left out, the dataset is read first. Saved by someone else since then, nothing is saved:
    :class:`~dagnam.exceptions.RolesChangedError`, whose ``current`` holds the roles as they are.

    >>> dagnam.update_dataset_roles("ds-1", {"species": "target"})
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.update_dataset_roles(
        dataset_id, column_roles, task_type_hint=task_type_hint, roles_version=roles_version
    )


__all__ = [
    "cancel_operation",
    "create_explicit_splits",
    "delete_dataset",
    "delete_version",
    "get",
    "list",
    "list_deleted",
    "list_version_reports",
    "list_versions",
    "preview_dataset",
    "restore",
    "runs",
    "scan_pii",
    "split_by_ratio",
    "update_dataset",
    "update_dataset_roles",
    "upload",
    "upload_from_url",
]
