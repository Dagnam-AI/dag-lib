"""Synchronous inference client methods.

Every route here takes the deployment's own key: build the client with it.
"""

from __future__ import annotations

import json

from dagnam._core.client.base import (
    DEFAULT_PREDICT_TIMEOUT,
    DEFAULT_TIMEOUT,
    BaseDagnamClient,
    requests,
)
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_deployment,
    raise_for_generic,
    response_json_object,
)
from dagnam._core.exceptions import DeploymentValidationError
from dagnam._types import JsonArray, JsonObject, JsonValue

STREAM_INPUT_MAX_BYTES = 65_536
"""The most a streamed input may take once serialized; the platform refuses more."""


def inference_path(deployment_id: str, suffix: str) -> str:
    return f"/v2/inference/{quote_path_segment(deployment_id)}{suffix}"


def stream_body(inputs: JsonObject) -> JsonObject:
    """The body of a streamed prediction, refused here when the platform would refuse it."""
    size = len(json.dumps(inputs, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if size > STREAM_INPUT_MAX_BYTES:
        raise DeploymentValidationError(
            f"A streamed input may be at most {STREAM_INPUT_MAX_BYTES} bytes; this one is {size}."
        )
    return {"input": inputs}


class InferenceClientMixin(BaseDagnamClient):
    """Inference resource methods for DagnamClient."""

    def _inference_request(
        self,
        method: str,
        deployment_id: str,
        suffix: str,
        *,
        json_body: JsonValue = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> JsonObject:
        # A POST carries no Idempotency-Key, so a prediction is never sent (and billed) twice.
        resp = self._request(
            method,
            f"{self.api_url}{inference_path(deployment_id, suffix)}",
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
            json=json_body,
            timeout=(min(DEFAULT_TIMEOUT, timeout), timeout),
            allow_redirects=ALLOW_REDIRECTS,
        )
        return response_json_object(resp)

    def predict(
        self, deployment_id: str, inputs: JsonObject, timeout: int = DEFAULT_PREDICT_TIMEOUT
    ) -> JsonObject:
        """``POST /v2/inference/{id}/predict``: ``{prediction, latency_ms}``."""
        return self._inference_request(
            "POST", deployment_id, "/predict", json_body={"input": inputs}, timeout=timeout
        )

    def predict_batch(
        self, deployment_id: str, inputs: JsonArray, timeout: int = DEFAULT_PREDICT_TIMEOUT
    ) -> JsonObject:
        """``POST /v2/inference/{id}/predict/batch``: ``{predictions, latency_ms}``."""
        return self._inference_request(
            "POST", deployment_id, "/predict/batch", json_body={"inputs": inputs}, timeout=timeout
        )

    def open_inference_stream(self, deployment_id: str, inputs: JsonObject) -> requests.Response:
        """``POST /v2/inference/{id}/predict/stream``: the key in a header, the input in the body."""
        return self._open_sse(
            "POST",
            inference_path(deployment_id, "/predict/stream"),
            json=stream_body(inputs),
            raise_for=lambda r: raise_for_deployment(r, deployment_id),
        )

    def deployment_health(self, deployment_id: str) -> JsonObject:
        """``GET /v2/inference/{id}/health``."""
        return self._inference_request("GET", deployment_id, "/health")

    def schema(self, deployment_id: str, timeout: int = DEFAULT_TIMEOUT) -> JsonObject:
        """``GET /v2/inference/{id}/schema``: ``{input_schema, output_schema, examples}``."""
        return self._inference_request("GET", deployment_id, "/schema", timeout=timeout)

    def list_token_rates(self) -> JsonObject:
        """What shared serving costs by the token, per open offer. ``GET /v2/inference/token-rates``."""
        resp = self._request(
            "GET",
            f"{self.api_url}/v2/inference/token-rates",
            raise_for=raise_for_generic,
            allow_redirects=ALLOW_REDIRECTS,
        )
        return response_json_object(resp)

    def inference_rate(self, gpu_class: str) -> JsonObject:
        """What an hour of one GPU class costs. ``GET /v2/inference/rates/{class}``."""
        resp = self._request(
            "GET",
            f"{self.api_url}/v2/inference/rates/{quote_path_segment(gpu_class)}",
            raise_for=raise_for_generic,
            allow_redirects=ALLOW_REDIRECTS,
        )
        return response_json_object(resp)
