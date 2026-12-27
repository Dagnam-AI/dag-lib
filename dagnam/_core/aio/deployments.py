"""Async deployments client methods (mirror of ``_core/client/deployments.py``)."""

from __future__ import annotations

import uuid

from dagnam._core._resume import dropped_body_pointer
from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_deployment,
    raise_for_generic,
    response_json_object,
)
from dagnam._core.client.deployment_notes import (
    note_unconfirmed_rotation,
    note_unconfirmed_switch,
    unanswered_create,
)
from dagnam._core.client.deployments import (
    deployment_path,
    given,
    key_was_redacted,
    pool_path,
    shared_body,
    version_body,
)
from dagnam._core.exceptions import APIError, DagnamError
from dagnam._core.exceptions_platform import DeploymentKeyError
from dagnam._types import JsonObject, JsonValue, QueryParams


class AsyncDeploymentsMixin(BaseAsyncDagnamClient):
    """Async Deployments resource methods."""

    async def _deployment_object(
        self,
        method: str,
        path: str,
        *,
        deployment_id: str = "deployment",
        params: QueryParams | None = None,
        json_body: JsonValue = None,
        idempotent: bool = False,
        idempotency_key: str | None = None,
        retry: bool = True,
    ) -> JsonObject:
        resp = await self._request(
            method,
            path,
            params=params,
            json=json_body,
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
            idempotent=idempotent,
            idempotency_key=idempotency_key,
            retry=retry,
        )
        return response_json_object(resp)

    async def list_deployments(
        self,
        *,
        status_filter: str | None = None,
        platform: str | None = None,
        project_id: str | None = None,
        search: str | None = None,
        sort_by: str | None = None,
        order: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        params = given(
            status=status_filter,
            platform=platform,
            project_id=project_id,
            search=search,
            sort_by=sort_by,
            order=order,
            limit=limit,
            cursor=cursor,
        )
        return await self._deployment_object("GET", "/v2/deployments", params=params)

    async def get_deployment(self, deployment_id: str) -> JsonObject:
        return await self._deployment_object(
            "GET", deployment_path(deployment_id), deployment_id=deployment_id
        )

    async def serving_compute_options(self, payload: JsonObject) -> JsonObject:
        resp = await self._request(
            "POST", "/v2/deployments/compute-options", json=payload, raise_for=raise_for_generic
        )
        return response_json_object(resp)

    async def deploy_model_version(
        self,
        model_version_id: str,
        *,
        name: str,
        project_id: str,
        warm: bool = False,
        compute: JsonObject | None = None,
        rate_id: str | None = None,
        context_window: int | None = None,
        kv_cache: str | None = None,
        max_credits: int | None = None,
        idempotency_key: str | None = None,
    ) -> JsonObject:
        """Deploy a registry model version once (see the sync twin)."""
        key = idempotency_key or str(uuid.uuid4())
        try:
            resp = await self._request(
                "POST",
                "/v2/deployments/from-model-version",
                json=version_body(
                    model_version_id,
                    name=name,
                    project_id=project_id,
                    warm=warm,
                    compute=compute,
                    rate_id=rate_id,
                    context_window=context_window,
                    kv_cache=kv_cache,
                    max_credits=max_credits,
                ),
                raise_for=lambda r: raise_for_deployment(r, "deployment"),
                idempotent=True,
                idempotency_key=key,
            )
        except APIError as exc:
            raise unanswered_create(exc, key) from exc
        # A replay that dropped its body points at the deployment it made: read it.
        try:
            created = response_json_object(resp)
            if (pointer := dropped_body_pointer(resp, created)) is not None:
                created = await self.get_deployment(pointer)
        except DagnamError as exc:
            exc.after_unanswered = True  # the replay says it exists: a refused read does not
            raise
        if key_was_redacted(created, resp.headers.get("Idempotency-Replayed")):
            try:
                created.update(await self.rotate_deployment_key(str(created["id"])))
            except DagnamError as exc:
                raise DeploymentKeyError(str(created["id"]), exc) from exc
        return created

    async def rotate_deployment_key(
        self, deployment_id: str, *, revoke_previous: bool = False
    ) -> JsonObject:
        try:
            return await self._deployment_object(
                "POST",
                deployment_path(deployment_id, "/rotate-key"),
                deployment_id=deployment_id,
                json_body={"revoke_previous": True} if revoke_previous else None,
            )
        except DagnamError as exc:
            note_unconfirmed_rotation(exc, deployment_id)
            raise

    async def list_deployment_platforms(self) -> JsonObject:
        return await self._deployment_object("GET", "/v2/deployment-platforms")

    async def update_deployment(self, deployment_id: str, payload: JsonObject) -> JsonObject:
        return await self._deployment_object(
            "PATCH",
            deployment_path(deployment_id),
            deployment_id=deployment_id,
            json_body=payload,
        )

    async def delete_deployment(self, deployment_id: str) -> JsonObject:
        """Sent once: a second send would report "not found" for a delete that worked."""
        return await self._deployment_object(
            "DELETE",
            deployment_path(deployment_id),
            deployment_id=deployment_id,
            retry=False,
        )

    async def set_deployment_warm(self, deployment_id: str, warm: bool) -> JsonObject:
        return await self._deployment_object(
            "PATCH",
            deployment_path(deployment_id, "/capacity"),
            deployment_id=deployment_id,
            json_body={"warm": warm},
        )

    async def pause_deployment(self, deployment_id: str) -> JsonObject:
        return await self._deployment_object(
            "POST", deployment_path(deployment_id, "/pause"), deployment_id=deployment_id
        )

    async def resume_deployment(self, deployment_id: str) -> JsonObject:
        return await self._deployment_object(
            "POST", deployment_path(deployment_id, "/resume"), deployment_id=deployment_id
        )

    async def get_deployment_operation(self, deployment_id: str, operation_id: str) -> JsonObject:
        return await self._deployment_object(
            "GET",
            deployment_path(deployment_id, f"/operations/{quote_path_segment(operation_id)}"),
            deployment_id=deployment_id,
        )

    async def get_deployment_metrics(
        self, deployment_id: str, time_range: str = "24h"
    ) -> JsonObject:
        return await self._deployment_object(
            "GET",
            deployment_path(deployment_id, "/metrics"),
            deployment_id=deployment_id,
            params={"time_range": time_range},
        )

    async def get_deployment_logs(
        self,
        deployment_id: str,
        *,
        level: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        return await self._deployment_object(
            "GET",
            deployment_path(deployment_id, "/logs"),
            deployment_id=deployment_id,
            params=given(level=level, search=search, limit=limit, cursor=cursor),
        )

    async def get_deployment_revisions(
        self, deployment_id: str, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        return await self._deployment_object(
            "GET",
            deployment_path(deployment_id, "/revisions"),
            deployment_id=deployment_id,
            params=given(limit=limit, cursor=cursor),
        )

    async def create_deployment_revision(
        self,
        deployment_id: str,
        payload: JsonObject,
        *,
        idempotency_key: str | None = None,
    ) -> JsonObject:
        key = idempotency_key or str(uuid.uuid4())
        try:
            return await self._deployment_object(
                "POST",
                deployment_path(deployment_id, "/revisions"),
                deployment_id=deployment_id,
                json_body=payload,
                idempotent=True,
                idempotency_key=key,
            )
        except APIError as exc:
            raise unanswered_create(exc, key, "revision") from exc

    async def rollback_deployment(
        self, deployment_id: str, *, idempotency_key: str | None = None
    ) -> JsonObject:
        """Serve the version that served before (see the sync twin)."""
        key = idempotency_key or str(uuid.uuid4())
        try:
            return await self._deployment_object(
                "POST",
                deployment_path(deployment_id, "/rollback"),
                deployment_id=deployment_id,
                idempotent=True,
                idempotency_key=key,
            )
        except APIError as exc:
            raise unanswered_create(exc, key, "new revision") from exc

    async def get_deployment_health_full(self, deployment_id: str) -> JsonObject:
        return await self._deployment_object(
            "GET", deployment_path(deployment_id, "/health"), deployment_id=deployment_id
        )

    async def attach_deployment_pool(
        self, deployment_id: str, *, rate_id: str | None = None
    ) -> JsonObject:
        return await self._deployment_object(
            "PUT",
            deployment_path(deployment_id, "/pool"),
            deployment_id=deployment_id,
            json_body=None if rate_id is None else {"rate_id": rate_id},
        )

    async def detach_deployment_pool(self, deployment_id: str) -> None:
        """Sent once, as the sync twin."""
        try:
            await self._request(
                "DELETE",
                deployment_path(deployment_id, "/pool"),
                raise_for=lambda r: raise_for_deployment(r, deployment_id),
                retry=False,
            )
        except DagnamError as exc:
            note_unconfirmed_switch(exc, deployment_id)
            raise

    async def set_deployment_shared(
        self,
        deployment_id: str,
        *,
        accept: str,
        offer: str,
        tokens_in: int,
        tokens_out: int,
        wake_fee_credits_max: int,
    ) -> None:
        try:
            await self._request(
                "PUT",
                deployment_path(deployment_id, "/shared"),
                json=shared_body(
                    accept=accept,
                    offer=offer,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    wake_fee_credits_max=wake_fee_credits_max,
                ),
                raise_for=lambda r: raise_for_deployment(r, deployment_id),
            )
        except DagnamError as exc:
            note_unconfirmed_switch(exc, deployment_id)
            raise

    async def unset_deployment_shared(self, deployment_id: str) -> None:
        """Sent once, as the sync twin."""
        try:
            await self._request(
                "DELETE",
                deployment_path(deployment_id, "/shared"),
                raise_for=lambda r: raise_for_deployment(r, deployment_id),
                retry=False,
            )
        except DagnamError as exc:
            note_unconfirmed_switch(exc, deployment_id)
            raise

    async def list_serving_pools(self) -> JsonObject:
        return await self._deployment_object("GET", "/v2/serving-pools")

    async def delete_serving_pool(self, pool_id: str) -> None:
        await self._request("DELETE", pool_path(pool_id), raise_for=raise_for_generic)
