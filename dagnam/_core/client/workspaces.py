"""Workspace membership and public plan catalogue."""

from dagnam._core.client.base import BaseDagnamClient
from dagnam._core.client.common import raise_for_generic, response_json_object
from dagnam._types import JsonObject


class WorkspacesMixin(BaseDagnamClient):
    def list_workspaces(self) -> JsonObject:
        return response_json_object(
            self._request(
                "GET", "/v2/workspaces", raise_for=raise_for_generic, allow_redirects=False
            )
        )

    def list_plans(self) -> JsonObject:
        return response_json_object(
            self._request(
                "GET",
                "/v2/plans",
                authenticated=False,
                raise_for=raise_for_generic,
                allow_redirects=False,
            )
        )
