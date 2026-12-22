"""Compute catalogue requests."""

from dagnam._core.client.base import BaseDagnamClient
from dagnam._core.client.common import raise_for_generic, response_json_object
from dagnam._types import JsonObject


class ComputeClientMixin(BaseDagnamClient):
    def training_compute_options(self, payload: JsonObject) -> JsonObject:
        response = self._request(
            "POST",
            f"{self.api_url}/v2/training/compute-options",
            json=payload,
            allow_redirects=False,
            raise_for=raise_for_generic,
        )
        return response_json_object(response)
