"""Synchronous playground client methods: a deployment's task contract and saved sessions."""

from __future__ import annotations

from dagnam._core.client.base import DEFAULT_TIMEOUT, BaseDagnamClient
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_generic,
    requests_query_params,
    response_json_object,
)
from dagnam._core.client.deployments import given
from dagnam._types import JsonObject, JsonValue, QueryParams

SESSIONS = "/v2/playground/sessions"


def session_path(session_id: str) -> str:
    return f"{SESSIONS}/{quote_path_segment(session_id)}"


def contract_path(deployment_id: str) -> str:
    return f"/v2/playground/deployments/{quote_path_segment(deployment_id)}/contract"


def session_query(
    *, deployment_id: str | None, mine: bool | None, limit: int | None, cursor: str | None
) -> dict[str, str | int]:
    """The list's query; the platform reads a boolean only as ``true`` or ``false``."""
    return given(
        deployment_id=deployment_id,
        mine=None if mine is None else str(mine).lower(),
        limit=limit,
        cursor=cursor,
    )


class PlaygroundClientMixin(BaseDagnamClient):
    """Playground resource methods for DagnamClient."""

    def _playground_object(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        json_body: JsonValue = None,
    ) -> JsonObject:
        resp = self._request(
            method,
            f"{self.api_url}{path}",
            raise_for=raise_for_generic,
            params=requests_query_params(params),
            json=json_body,
            timeout=DEFAULT_TIMEOUT,
            allow_redirects=ALLOW_REDIRECTS,
        )
        return response_json_object(resp)

    def get_playground_contract(self, deployment_id: str) -> JsonObject:
        """``GET /v2/playground/deployments/{id}/contract``."""
        return self._playground_object("GET", contract_path(deployment_id))

    def list_playground_sessions(
        self,
        *,
        deployment_id: str | None = None,
        mine: bool | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        """One page of the sessions you can read. ``GET /v2/playground/sessions``."""
        query = session_query(deployment_id=deployment_id, mine=mine, limit=limit, cursor=cursor)
        return self._playground_object("GET", SESSIONS, params=query)

    def get_playground_session(self, session_id: str) -> JsonObject:
        """``GET /v2/playground/sessions/{id}``."""
        return self._playground_object("GET", session_path(session_id))

    def create_playground_session(self, payload: JsonObject) -> JsonObject:
        """``POST /v2/playground/sessions``; never sent twice."""
        return self._playground_object("POST", SESSIONS, json_body=payload)

    def update_playground_session(self, session_id: str, payload: JsonObject) -> JsonObject:
        """``PATCH /v2/playground/sessions/{id}``: what is named changes."""
        return self._playground_object("PATCH", session_path(session_id), json_body=payload)

    def delete_playground_session(self, session_id: str) -> None:
        """``DELETE /v2/playground/sessions/{id}``.

        Sent once: after a lost answer a second send would report "not found" for a delete that
        worked.
        """
        self._request(
            "DELETE",
            f"{self.api_url}{session_path(session_id)}",
            raise_for=raise_for_generic,
            timeout=DEFAULT_TIMEOUT,
            allow_redirects=ALLOW_REDIRECTS,
            retry=False,
        )
