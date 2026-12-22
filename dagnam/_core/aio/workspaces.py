"""Workspace membership and public plan catalogue."""

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.common import raise_for_generic, response_json_object
from dagnam._types import JsonObject


class WorkspacesMixin(BaseAsyncDagnamClient):
    async def list_workspaces(self) -> JsonObject:
        return response_json_object(
            await self._request("GET", "/v2/workspaces", raise_for=raise_for_generic)
        )

    async def list_plans(self) -> JsonObject:
        return response_json_object(
            await self._request(
                "GET",
                "/v2/plans",
                headers={"Accept": "application/json"},
                raise_for=raise_for_generic,
            )
        )
