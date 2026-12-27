"""Synchronous deployments client methods.

A create and a rollback carry an ``Idempotency-Key``, so a transport retry replays them, and
``pause``, ``resume`` and the capacity change are never retried. Moving to a pool or to shared
serving and back carries no key: a repeated ``PUT`` changes nothing and is retried; both
``DELETE`` calls (leaving a pool, leaving shared serving) are sent once.
"""

from __future__ import annotations

import uuid

from dagnam._core._resume import created_body
from dagnam._core.client.base import DEFAULT_TIMEOUT, BaseDagnamClient
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_deployment,
    raise_for_generic,
    requests_query_params,
    response_json_object,
)
from dagnam._core.client.deployment_notes import (
    note_unconfirmed_rotation,
    note_unconfirmed_switch,
    unanswered_create,
)
from dagnam._core.exceptions import APIError, DagnamError
from dagnam._core.exceptions_platform import DeploymentKeyError
from dagnam._types import JsonObject, JsonValue, QueryParams


def deployment_path(deployment_id: str, suffix: str = "") -> str:
    return f"/v2/deployments/{quote_path_segment(deployment_id)}{suffix}"


def given(**values: str | int | None) -> dict[str, str | int]:
    """The query of one request: only what was given."""
    return {key: value for key, value in values.items() if value is not None}


def version_body(
    model_version_id: str,
    *,
    name: str,
    project_id: str,
    warm: bool,
    compute: JsonObject | None,
    rate_id: str | None,
    context_window: int | None,
    kv_cache: str | None = None,
    max_credits: int | None = None,
) -> JsonObject:
    """The body of ``POST /v2/deployments/from-model-version``; unset members are left out."""
    body: JsonObject = {
        "model_version_id": model_version_id,
        "name": name,
        "project_id": project_id,
    }
    if warm:
        body["warm"] = True
    if compute is not None:
        body["compute"] = compute
    if rate_id is not None:
        body["rate_id"] = rate_id
    if context_window is not None:
        body["context_window"] = context_window
    if kv_cache is not None:
        body["kv_cache"] = kv_cache
    if max_credits is not None:
        body["max_credits"] = max_credits
    return body


def shared_body(
    *, accept: str, offer: str, tokens_in: int, tokens_out: int, wake_fee_credits_max: int
) -> JsonObject:
    """The body of ``PUT /v2/deployments/{id}/shared``: the terms the caller was shown."""
    return {
        "accept": accept,
        "offer": offer,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "wake_fee_credits_max": wake_fee_credits_max,
    }


def pool_path(pool_id: str) -> str:
    return f"/v2/serving-pools/{quote_path_segment(pool_id)}"


def key_was_redacted(created: JsonObject, replayed: str | None) -> bool:
    """Whether a create answered an earlier ask's deployment, without its one-time key."""
    return created.get("api_key") is None and (
        replayed == "true" or created.get("secret_redacted") is True
    )


class DeploymentsClientMixin(BaseDagnamClient):
    """Deployments resource methods for DagnamClient."""

    def _deployment_object(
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
        """One authenticated deployment request answered with a JSON object."""
        resp = self._request(
            method,
            f"{self.api_url}{path}",
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
            params=requests_query_params(params),
            json=json_body,
            timeout=DEFAULT_TIMEOUT,
            allow_redirects=ALLOW_REDIRECTS,
            idempotent=idempotent,
            idempotency_key=idempotency_key,
            retry=retry,
        )
        return response_json_object(resp)

    def list_deployments(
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
        """One page of deployments. ``GET /v2/deployments``."""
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
        return self._deployment_object("GET", "/v2/deployments", params=params)

    def get_deployment(self, deployment_id: str) -> JsonObject:
        """``GET /v2/deployments/{id}``."""
        return self._deployment_object(
            "GET", deployment_path(deployment_id), deployment_id=deployment_id
        )

    def serving_compute_options(self, payload: JsonObject) -> JsonObject:
        """What a model version can be served on. ``POST /v2/deployments/compute-options``."""
        resp = self._request(
            "POST",
            f"{self.api_url}/v2/deployments/compute-options",
            json=payload,
            allow_redirects=False,
            raise_for=raise_for_generic,
        )
        return response_json_object(resp)

    def deploy_model_version(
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
        """Deploy a registry model version. ``POST /v2/deployments/from-model-version``.

        Answers the deployment, its provision ``operation`` and its ``api_key``,
        once. An ``Idempotency-Key`` is minted when none is given, so a retried
        request replays instead of creating a second deployment. Deleting the
        deployment ends the replay: the same key and body then make a new, billable
        one. A replay carries no key, so one is re-issued through
        :meth:`rotate_deployment_key`, which
        leaves the earlier one working for 24 hours only: a caller who replays with its own
        ``idempotency_key`` must store the new key.
        """
        key = idempotency_key or str(uuid.uuid4())
        try:
            resp = self._request(
                "POST",
                f"{self.api_url}/v2/deployments/from-model-version",
                raise_for=lambda r: raise_for_deployment(r, "deployment"),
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
                timeout=DEFAULT_TIMEOUT,
                allow_redirects=ALLOW_REDIRECTS,
                idempotent=True,
                idempotency_key=key,
            )
        except APIError as exc:
            raise unanswered_create(exc, key) from exc
        # A replay that dropped its body points at the deployment it made: read it.
        try:
            created = created_body(resp, response_json_object(resp), self.get_deployment)
        except DagnamError as exc:
            exc.after_unanswered = True  # the replay says it exists: a refused read does not
            raise
        if key_was_redacted(created, resp.headers.get("Idempotency-Replayed")):
            try:
                created.update(self.rotate_deployment_key(str(created["id"])))
            except DagnamError as exc:
                raise DeploymentKeyError(str(created["id"]), exc) from exc
        return created

    def rotate_deployment_key(
        self, deployment_id: str, *, revoke_previous: bool = False
    ) -> JsonObject:
        """Replace the deployment's key. ``POST /v2/deployments/{id}/rotate-key``.

        Returns ``{key_prefix, api_key}``; the new key is shown only here. The
        previous one keeps working for 24 hours, unless ``revoke_previous`` (a leaked key), which
        ends it at once. Only one previous key is kept: a second rotation ends the one before.
        """
        try:
            return self._deployment_object(
                "POST",
                deployment_path(deployment_id, "/rotate-key"),
                deployment_id=deployment_id,
                json_body={"revoke_previous": True} if revoke_previous else None,
            )
        except DagnamError as exc:
            note_unconfirmed_rotation(exc, deployment_id)
            raise

    def list_deployment_platforms(self) -> JsonObject:
        """The serving platforms. ``GET /v2/deployment-platforms``."""
        return self._deployment_object("GET", "/v2/deployment-platforms")

    def update_deployment(self, deployment_id: str, payload: JsonObject) -> JsonObject:
        """``PATCH /v2/deployments/{id}``: what is named changes."""
        return self._deployment_object(
            "PATCH",
            deployment_path(deployment_id),
            deployment_id=deployment_id,
            json_body=payload,
        )

    def delete_deployment(self, deployment_id: str) -> JsonObject:
        """``DELETE /v2/deployments/{id}``: accepted; answers the teardown operation.

        Sent once: after a lost answer a second send would report "not found" for a delete that
        worked.
        """
        return self._deployment_object(
            "DELETE",
            deployment_path(deployment_id),
            deployment_id=deployment_id,
            retry=False,
        )

    def set_deployment_warm(self, deployment_id: str, warm: bool) -> JsonObject:
        """Pin or release a warm container. ``PATCH /v2/deployments/{id}/capacity``."""
        return self._deployment_object(
            "PATCH",
            deployment_path(deployment_id, "/capacity"),
            deployment_id=deployment_id,
            json_body={"warm": warm},
        )

    def pause_deployment(self, deployment_id: str) -> JsonObject:
        """``POST /v2/deployments/{id}/pause``: accepted; finishes later."""
        return self._deployment_object(
            "POST", deployment_path(deployment_id, "/pause"), deployment_id=deployment_id
        )

    def resume_deployment(self, deployment_id: str) -> JsonObject:
        """``POST /v2/deployments/{id}/resume``: accepted; finishes later."""
        return self._deployment_object(
            "POST", deployment_path(deployment_id, "/resume"), deployment_id=deployment_id
        )

    def get_deployment_operation(self, deployment_id: str, operation_id: str) -> JsonObject:
        """``GET /v2/deployments/{id}/operations/{operation_id}``."""
        return self._deployment_object(
            "GET",
            deployment_path(deployment_id, f"/operations/{quote_path_segment(operation_id)}"),
            deployment_id=deployment_id,
        )

    def get_deployment_metrics(self, deployment_id: str, time_range: str = "24h") -> JsonObject:
        """``GET /v2/deployments/{id}/metrics``."""
        return self._deployment_object(
            "GET",
            deployment_path(deployment_id, "/metrics"),
            deployment_id=deployment_id,
            params={"time_range": time_range},
        )

    def get_deployment_logs(
        self,
        deployment_id: str,
        *,
        level: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        """One page of logs. ``GET /v2/deployments/{id}/logs``."""
        return self._deployment_object(
            "GET",
            deployment_path(deployment_id, "/logs"),
            deployment_id=deployment_id,
            params=given(level=level, search=search, limit=limit, cursor=cursor),
        )

    def get_deployment_revisions(
        self, deployment_id: str, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        """One page of revisions, newest first. ``GET /v2/deployments/{id}/revisions``."""
        return self._deployment_object(
            "GET",
            deployment_path(deployment_id, "/revisions"),
            deployment_id=deployment_id,
            params=given(limit=limit, cursor=cursor),
        )

    def create_deployment_revision(
        self,
        deployment_id: str,
        payload: JsonObject,
        *,
        idempotency_key: str | None = None,
    ) -> JsonObject:
        """Roll out a model version. ``POST /v2/deployments/{id}/revisions``.

        The route requires an ``Idempotency-Key``; one is minted when the caller
        gives none, so a retried request replays instead of creating a second
        revision. With no usable answer the error names the key. Its activation is
        asynchronous.
        """
        key = idempotency_key or str(uuid.uuid4())
        try:
            return self._deployment_object(
                "POST",
                deployment_path(deployment_id, "/revisions"),
                deployment_id=deployment_id,
                json_body=payload,
                idempotent=True,
                idempotency_key=key,
            )
        except APIError as exc:
            raise unanswered_create(exc, key, "revision") from exc

    def rollback_deployment(
        self, deployment_id: str, *, idempotency_key: str | None = None
    ) -> JsonObject:
        """Serve the version that served before. ``POST /v2/deployments/{id}/rollback``.

        The platform makes a new revision. The route requires an ``Idempotency-Key``; one is
        minted when the caller gives none. With no usable answer the error names the key.
        """
        key = idempotency_key or str(uuid.uuid4())
        try:
            return self._deployment_object(
                "POST",
                deployment_path(deployment_id, "/rollback"),
                deployment_id=deployment_id,
                idempotent=True,
                idempotency_key=key,
            )
        except APIError as exc:
            raise unanswered_create(exc, key, "new revision") from exc

    def get_deployment_health_full(self, deployment_id: str) -> JsonObject:
        """The platform's health row. ``GET /v2/deployments/{id}/health``.

        Distinct from :meth:`deployment_health`, which asks the inference route.
        """
        return self._deployment_object(
            "GET", deployment_path(deployment_id, "/health"), deployment_id=deployment_id
        )

    def attach_deployment_pool(
        self, deployment_id: str, *, rate_id: str | None = None
    ) -> JsonObject:
        """Serve from the workspace's pool of the base. ``PUT /v2/deployments/{id}/pool``.

        ``rate_id`` is the price you were shown; a different one in force is refused with
        :class:`~dagnam.PriceChangedError`.
        """
        return self._deployment_object(
            "PUT",
            deployment_path(deployment_id, "/pool"),
            deployment_id=deployment_id,
            json_body=None if rate_id is None else {"rate_id": rate_id},
        )

    def detach_deployment_pool(self, deployment_id: str) -> None:
        """``DELETE /v2/deployments/{id}/pool``: accepted; its own container starts.

        Sent once: after a lost answer a second send would report "not in a pool" for a detach
        that worked.
        """
        try:
            self._request(
                "DELETE",
                f"{self.api_url}{deployment_path(deployment_id, '/pool')}",
                raise_for=lambda r: raise_for_deployment(r, deployment_id),
                timeout=DEFAULT_TIMEOUT,
                allow_redirects=ALLOW_REDIRECTS,
                retry=False,
            )
        except DagnamError as exc:
            note_unconfirmed_switch(exc, deployment_id)
            raise

    def set_deployment_shared(
        self,
        deployment_id: str,
        *,
        accept: str,
        offer: str,
        tokens_in: int,
        tokens_out: int,
        wake_fee_credits_max: int,
    ) -> None:
        """``PUT /v2/deployments/{id}/shared``: accepted; serve by the token from the shared pool.

        An error whose note says the switch may have been made leaves the outcome open.
        """
        try:
            self._request(
                "PUT",
                f"{self.api_url}{deployment_path(deployment_id, '/shared')}",
                raise_for=lambda r: raise_for_deployment(r, deployment_id),
                json=shared_body(
                    accept=accept,
                    offer=offer,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    wake_fee_credits_max=wake_fee_credits_max,
                ),
                timeout=DEFAULT_TIMEOUT,
                allow_redirects=ALLOW_REDIRECTS,
            )
        except DagnamError as exc:
            note_unconfirmed_switch(exc, deployment_id)
            raise

    def unset_deployment_shared(self, deployment_id: str) -> None:
        """``DELETE /v2/deployments/{id}/shared``: accepted; its own container starts.

        Sent once: after a lost answer a second send would report "not on shared serving" for a
        switch that worked.
        """
        try:
            self._request(
                "DELETE",
                f"{self.api_url}{deployment_path(deployment_id, '/shared')}",
                raise_for=lambda r: raise_for_deployment(r, deployment_id),
                timeout=DEFAULT_TIMEOUT,
                allow_redirects=ALLOW_REDIRECTS,
                retry=False,
            )
        except DagnamError as exc:
            note_unconfirmed_switch(exc, deployment_id)
            raise

    def list_serving_pools(self) -> JsonObject:
        """The workspace's pools, in one page. ``GET /v2/serving-pools``."""
        return self._deployment_object("GET", "/v2/serving-pools")

    def delete_serving_pool(self, pool_id: str) -> None:
        """``DELETE /v2/serving-pools/{id}``: accepted; its deployments are detached."""
        self._request(
            "DELETE",
            f"{self.api_url}{pool_path(pool_id)}",
            raise_for=raise_for_generic,
            timeout=DEFAULT_TIMEOUT,
            allow_redirects=ALLOW_REDIRECTS,
        )
