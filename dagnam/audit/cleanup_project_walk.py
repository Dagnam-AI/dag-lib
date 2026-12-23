"""Where the owner's datasets are linked: the walk of their projects, live and deleted.

A deleted project keeps its dataset links until it is purged, and restoring it brings them back,
so a dataset one of them names is as much somebody's work as one a live project names.
"""

from __future__ import annotations

from typing import Any, TypeGuard

from dagnam._core.exceptions import APIError, ArchitectureVersionNotFoundError
from dagnam._types import JsonObject
from dagnam.audit.cleanup_kinds import CleanupClient

PROJECT_PAGES = 100
"""The most pages read of each project list (live, deleted) when looking for where a dataset is linked."""


def _project_page(
    client: CleanupClient, cursor: str | None, *, deleted: bool = False
) -> tuple[list[Any], str | None, int]:
    """One page of the owner's projects: ``(items, next_cursor, total)``; a bad shape raises.

    Live projects are read oldest first; the deleted list has its own fixed order.
    """
    try:
        if deleted:
            listing = client.list_deleted_projects(limit=100, cursor=cursor)
        else:
            params: dict[str, str | int] = {"limit": 100, "sort_by": "created_at", "order": "asc"}
            if cursor is not None:
                params["cursor"] = cursor
            listing = client.list_projects(**params)
    except ArchitectureVersionNotFoundError:  # the client's name for a 404 with no project id
        path = "/v2/projects/deleted" if deleted else "/v2/projects"
        raise APIError(404, f"GET {path} answered not found") from None
    if not isinstance(listing, dict):
        raise TypeError("the project list was not an object")
    items, total = listing.get("items"), listing.get("total")
    following = listing.get("next_cursor", "")
    if (
        not isinstance(items, list)
        or not _is_count(total)
        or not (following is None or (isinstance(following, str) and following))
    ):
        raise TypeError("the project list had no `items` list, `next_cursor` or integer `total`")
    return items, following, total


def _is_count(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _listed(client: CleanupClient, *, deleted: bool) -> tuple[set[str], int]:
    """Every project id of one list, and that list's ``total``."""
    found: set[str] = set()
    first_total: int | None = None
    cursor: str | None = None
    for _ in range(PROJECT_PAGES):
        items, cursor, total = _project_page(client, cursor, deleted=deleted)
        first_total = total if first_total is None else first_total
        if total != first_total:
            raise TypeError("the owner's projects changed while they were being listed")
        for project in items:
            if not isinstance(project, dict):
                raise TypeError("a project in the list was not an object")
            found.add(str(project["id"]))
        if cursor is None:
            return found, first_total
    raise TypeError(f"the owner has more than {PROJECT_PAGES} pages of projects")


def datasets_in_other_projects(client: CleanupClient, own_project: str | None) -> set[str]:
    """Every dataset id linked to a project of the owner's that this directory did not create.

    A dataset resource carries no list of the projects it is linked to, so the owner's live
    projects and then the deleted ones are listed (a page of 100 at a time, the live ones oldest
    first so that touching a project does not move it between pages, at most
    :data:`PROJECT_PAGES` of each) and each one's datasets read. Whether a dataset is somebody's
    work is not a guess: any answer of the wrong shape (no ``items`` list, no ``next_cursor`` or
    integer ``total``, a role that is not a list, an entry with no id), a read that fails, a list
    longer than the bound, and a list whose ``total`` is not the same on every page all raise.
    Both lists are then read again: unless each holds the same projects as before, one was made,
    deleted or restored meanwhile and may have been skipped, so that raises too. The caller keeps
    the dataset.
    """
    # ponytail: two reads are not one; only a link list on the dataset itself would be.
    before = _listed(client, deleted=False), _listed(client, deleted=True)
    found: set[str] = set()
    for project_id in sorted((before[0][0] | before[1][0]) - {own_project}):
        found |= _dataset_ids(client.get_project_datasets(project_id))
    if (_listed(client, deleted=False), _listed(client, deleted=True)) != before:
        raise TypeError("the owner's projects changed while they were being listed")
    return found


def _dataset_ids(grouped: JsonObject) -> set[str]:
    """The ids in a project's datasets grouped by role; a malformed group raises."""
    found: set[str] = set()
    for role, items in grouped.items():
        if not isinstance(items, list):
            raise TypeError(f"the datasets of role {role!r} were not a list")
        if role == "unavailable":  # bare ids: linked, though the owner can no longer read them
            if not all(isinstance(item, str) for item in items):
                raise TypeError("an unavailable dataset was not an id")
            found.update(str(item) for item in items)
            continue
        for item in items:
            if not isinstance(item, dict):
                raise TypeError(f"a dataset of role {role!r} was not an object")
            found.add(str(item["id"]))
    return found


__all__ = ["PROJECT_PAGES", "datasets_in_other_projects"]
