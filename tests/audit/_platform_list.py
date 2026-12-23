"""The deployment listing of the audit fakes (the run's platform and the cleanup ones)."""

from __future__ import annotations

from dagnam._types import JsonObject


class ListsDeployments:
    """``listed`` is what the platform holds; a test sets it before running."""

    listed: list[JsonObject]

    def list_deployments(
        self,
        *,
        project_id: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        items: list[JsonObject] = [
            row
            for row in getattr(self, "listed", [])
            if row.get("project_id") == project_id
            and (search is None or search in str(row.get("name")))
        ]
        return {"items": [*items], "next_cursor": None}
