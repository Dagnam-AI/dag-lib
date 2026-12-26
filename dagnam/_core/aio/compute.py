"""Compute catalogue requests."""

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.common import raise_for_generic, response_json_object
from dagnam._types import JsonObject


class AsyncComputeMixin(BaseAsyncDagnamClient):
    async def training_compute_options(self, payload: JsonObject) -> JsonObject:
        response = await self._request(
            "POST", "/v2/training/compute-options", json=payload, raise_for=raise_for_generic
        )
        return response_json_object(response)
