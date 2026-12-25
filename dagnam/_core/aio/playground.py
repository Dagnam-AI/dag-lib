"""Async playground client methods (mirror of ``_core/client/playground.py``)."""

from __future__ import annotations

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.common import raise_for_generic, response_json_object
from dagnam._core.client.playground import (
    SESSIONS,
    contract_path,
    session_path,
    session_query,
)
from dagnam._types import JsonObject, JsonValue, QueryParams


class AsyncPlaygroundMixin(BaseAsyncDagnamClient):
    """Async Playground resource methods."""

    async def _playground_object(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        json_body: JsonValue = None,
    ) -> JsonObject:
        resp = await self._request(
            method, path, params=params, json=json_body, raise_for=raise_for_generic
        )
        return response_json_object(resp)

    async def get_playground_contract(self, deployment_id: str) -> JsonObject:
        return await self._playground_object("GET", contract_path(deployment_id))

    async def list_playground_sessions(
        self,
        *,
        deployment_id: str | None = None,
        mine: bool | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        query = session_query(deployment_id=deployment_id, mine=mine, limit=limit, cursor=cursor)
        return await self._playground_object("GET", SESSIONS, params=query)

    async def get_playground_session(self, session_id: str) -> JsonObject:
        return await self._playground_object("GET", session_path(session_id))

    async def create_playground_session(self, payload: JsonObject) -> JsonObject:
        return await self._playground_object("POST", SESSIONS, json_body=payload)

    async def update_playground_session(self, session_id: str, payload: JsonObject) -> JsonObject:
        return await self._playground_object("PATCH", session_path(session_id), json_body=payload)

    async def delete_playground_session(self, session_id: str) -> None:
        """Sent once (see the sync twin)."""
        await self._request(
            "DELETE", session_path(session_id), raise_for=raise_for_generic, retry=False
        )
