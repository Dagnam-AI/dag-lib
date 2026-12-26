"""Async foundation fine-tuning client methods.

Async mirror of :mod:`dagnam._core.client.foundation`, including its
pass-through rule: a recipe's hyperparameter JSON Schema is returned exactly as
served, because it is the single source both the API validates against and a
caller renders from. The 404 mapping is literally shared -- both mixins call
``raise_for_foundation_run`` -- so the two surfaces cannot drift on it.
"""

from __future__ import annotations

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.common import raise_for_model, response_json_object
from dagnam._core.client.foundation import raise_for_evaluation_run, raise_for_foundation_run
from dagnam._core.pagination import page_params
from dagnam._core.wire import v2
from dagnam._types import JsonObject, QueryParams


class AsyncFoundationMixin(BaseAsyncDagnamClient):
    """Async foundation fine-tuning resource methods."""

    async def _foundation_req(
        self,
        method: str,
        path: str,
        *,
        run_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonObject | None = None,
        idempotent: bool = False,
    ) -> JsonObject:
        """Issue an authenticated foundation request and decode its JSON object."""
        resp = await self._request(
            method,
            path,
            params=params,
            json=json_body,
            raise_for=lambda r: raise_for_foundation_run(r, run_id),
            idempotent=idempotent,
        )
        return response_json_object(resp)

    async def list_foundation_catalog(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        """One page of the curated base models, each row as served."""
        return await self._foundation_req(
            "GET", v2("/registry/foundation-catalog"), params=page_params(limit, cursor)
        )

    async def list_training_recipes(self) -> JsonObject:
        """The page of shipped training recipes, untouched."""
        return await self._foundation_req("GET", v2("/training/recipes"))

    async def create_foundation_run(self, payload: JsonObject) -> JsonObject:
        """Submit a fine-tuning run, with an ``Idempotency-Key`` so it cannot double-spend."""
        return await self._foundation_req(
            "POST", v2("/training/foundation-runs"), json_body=payload, idempotent=True
        )

    async def get_foundation_run(self, run_id: str) -> JsonObject:
        """Read one run's frozen specification and its job's live status."""
        return await self._foundation_req(
            "GET", v2("/training/foundation-runs/{r}", r=run_id), run_id=run_id
        )

    async def _evaluation_req(
        self,
        method: str,
        path: str,
        *,
        run_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonObject | None = None,
        idempotent: bool = False,
    ) -> JsonObject:
        """Like ``_foundation_req``, but a 404 names an evaluation run."""
        resp = await self._request(
            method,
            path,
            params=params,
            json=json_body,
            raise_for=lambda r: raise_for_evaluation_run(r, run_id),
            idempotent=idempotent,
        )
        return response_json_object(resp)

    async def list_evaluation_scorers(self, params: QueryParams) -> JsonObject:
        """What can score one subject on one split."""
        return await self._evaluation_req("GET", v2("/training/evaluations/scorers"), params=params)

    async def create_evaluation(self, payload: JsonObject) -> JsonObject:
        """Submit an evaluation run, with an ``Idempotency-Key`` so it cannot double-spend."""
        return await self._evaluation_req(
            "POST", v2("/training/evaluations"), json_body=payload, idempotent=True
        )

    async def get_evaluation(self, run_id: str) -> JsonObject:
        """Read one evaluation run's frozen specification."""
        return await self._evaluation_req(
            "GET", v2("/training/evaluations/{r}", r=run_id), run_id=run_id
        )

    async def list_version_evaluations(self, version_id: str) -> JsonObject:
        """The page of scorer results recorded against this model version, from any run."""
        resp = await self._request(
            "GET",
            v2("/registry/versions/{v}/evaluations", v=version_id),
            raise_for=lambda r: raise_for_model(r, version_id),
        )
        return response_json_object(resp)
