"""Wire-level coverage for the sync inference client."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import requests as requests_lib

from dagnam._core.client import DagnamClient
from dagnam._core.client.base import DEFAULT_PREDICT_TIMEOUT, DEFAULT_TIMEOUT
from dagnam._core.exceptions import APIError, DeploymentNotFoundError, DeploymentValidationError

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
BASE = f"{API}/v2/inference/dep1"
STREAM = f"{BASE}/predict/stream"
PROBLEM = {"Content-Type": "application/problem+json"}


def test_predict_stream_posts_the_input_in_the_body_with_the_deployment_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(STREAM, text="event: complete\ndata: {}\n\n")
    assert client.open_inference_stream("dep1", {"text": "hi"}).status_code == 200
    sent = rmock.last_request
    assert sent.json() == {"input": {"text": "hi"}}
    assert sent.headers["Authorization"] == "Bearer k"
    assert not sent.qs
    assert rmock.call_count == 1


def test_an_input_over_65536_bytes_is_refused_locally(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    with pytest.raises(DeploymentValidationError, match="65536"):
        client.open_inference_stream("dep1", {"text": "x" * 65_536})
    assert rmock.call_count == 0


def test_a_missing_deployment_stream_is_typed(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(STREAM, status_code=404, headers={"Content-Type": "application/problem+json"})
    with pytest.raises(DeploymentNotFoundError):
        client.open_inference_stream("dep1", {"x": 1})


def test_predict_waits_past_the_platforms_hold_by_default_and_uses_the_deployment_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{BASE}/predict", json={"prediction": {}, "latency_ms": 1.0})
    client.predict("dep1", {"x": 1})
    assert DEFAULT_PREDICT_TIMEOUT > 750 + 300  # the cold-start hold, then a batch
    assert rmock.last_request.timeout == (DEFAULT_TIMEOUT, DEFAULT_PREDICT_TIMEOUT)
    assert rmock.last_request.headers["Authorization"] == "Bearer k"


def test_predict_is_never_sent_twice(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{BASE}/predict", exc=requests_lib.Timeout("slow"))
    with pytest.raises(APIError):
        client.predict("dep1", {"x": 1})
    assert rmock.call_count == 1


@pytest.mark.parametrize("code", ["model_not_ready", "model_warming"])
def test_model_not_ready_and_model_warming_are_api_errors_with_the_code(
    client: DagnamClient, rmock: RequestsMocker, code: str
) -> None:
    rmock.post(f"{BASE}/predict", status_code=503, headers=PROBLEM, json={"code": code})
    with pytest.raises(APIError) as exc:
        client.predict("dep1", {"x": 1})
    assert exc.value.code == code


def test_a_prediction_with_extra_members_is_passed_through(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    body = {"prediction": {"y": 1}, "latency_ms": 1.0, "tokens_per_second": 9}
    rmock.post(f"{BASE}/predict", json=body)
    assert client.predict("dep1", {}) == body


def test_batch_health_schema_and_rate(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{BASE}/predict/batch", json={"predictions": [], "latency_ms": 1.0})
    rmock.get(f"{BASE}/health", json={"status": "running"})
    rmock.get(f"{BASE}/schema", json={"input_schema": {}})
    rmock.get(f"{API}/v2/inference/rates/gpu-a", json={"credits_per_hour": 5})
    assert client.predict_batch("dep1", [{"x": 1}])["predictions"] == []
    assert client.deployment_health("dep1")["status"] == "running"
    assert client.schema("dep1") == {"input_schema": {}}
    assert rmock.last_request.timeout == (DEFAULT_TIMEOUT, DEFAULT_TIMEOUT)
    assert client.inference_rate("gpu-a")["credits_per_hour"] == 5


@pytest.mark.parametrize(
    ("call", "path"),
    [
        (lambda c: c.predict("dep1", {"text": "hi"}), "/predict"),
        (lambda c: c.predict_batch("dep1", [{"text": "hi"}]), "/predict/batch"),
        (lambda c: c.open_inference_stream("dep1", {"text": "hi"}), "/predict/stream"),
    ],
    ids=["predict", "batch", "stream"],
)
def test_a_prediction_follows_no_redirect(
    client: DagnamClient, rmock: RequestsMocker, call: Callable[[DagnamClient], Any], path: str
) -> None:
    rmock.post(f"{BASE}{path}", status_code=307, headers={"Location": f"{API}/elsewhere"}, json={})
    rmock.post(f"{API}/elsewhere", json={})
    with pytest.raises(APIError):
        call(client)
    assert rmock.call_count == 1


def test_token_rates_are_listed(client: DagnamClient, rmock: RequestsMocker) -> None:
    page = {"items": [{"model": "m", "tokens_in": 11}], "next_cursor": None}
    rmock.get(f"{API}/v2/inference/token-rates", json=page)
    assert client.list_token_rates() == page


def test_refused_token_rates_are_typed(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(
        f"{API}/v2/inference/token-rates",
        status_code=429,
        headers=PROBLEM,
        json={"code": "rate_limited", "status": 429, "title": "Too many requests"},
    )
    with pytest.raises(APIError) as refused:
        client.list_token_rates()
    assert refused.value.status_code == 429
