"""Coverage for inference, training, codegen, checkpoints sync mixins."""

from __future__ import annotations

import pytest
import requests
import requests_mock as rm_module
from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    APIError,
    AuthError,
    CodegenValidationError,
    DeploymentNotFoundError,
    TrainingJobNotFoundError,
)

API = "https://api.test"


@pytest.fixture
def client() -> DagnamClient:
    return DagnamClient(API, "k")


@pytest.fixture
def rmock():
    with rm_module.Mocker() as m:
        yield m


# ---------------------------------------------------------------- inference


def test_predict_404(client: DagnamClient, rmock: RequestsMocker) -> None:
    # A POST 404 is a domain error, mapped and never retried.
    rmock.post(
        f"{API}/v2/inference/dep1/predict",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    client._sleep = lambda _s: None
    with pytest.raises(DeploymentNotFoundError):
        client.predict("dep1", {"x": 1})
    assert rmock.call_count == 1


def test_deployment_health_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/inference/dep1/health",
        [{"status_code": 503}, {"status_code": 200, "json": {"status": "ok"}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.deployment_health("dep1") == {"status": "ok"}
    assert rmock.call_count == 2


def test_predict_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    # POST is not retried, so no sleep stub is needed.
    rmock.post(f"{API}/v2/inference/dep1/predict", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict("dep1", {"x": 1})


def test_predict_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/inference/dep1/predict", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict("dep1", {"x": 1})


def test_predict_batch_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/inference/dep1/predict/batch", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict_batch("dep1", [{"x": 1}])


def test_predict_batch_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/inference/dep1/predict/batch", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict_batch("dep1", [{"x": 1}])


def test_deployment_health_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/v2/inference/dep1/health", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.deployment_health("dep1")


def test_deployment_health_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/v2/inference/dep1/health", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.deployment_health("dep1")


def test_schema_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/v2/inference/dep1/schema", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.schema("dep1")


def test_schema_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/v2/inference/dep1/schema", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.schema("dep1")


# ---------------------------------------------------------------- training stream


def test_open_training_stream_with_cursor(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/job1/events", text="")
    resp = client.open_training_stream("job1", last_event_id="c1")
    assert resp.request.headers["Last-Event-ID"] == "c1"
    assert resp.request.headers["Accept"] == "text/event-stream"
    assert rmock.last_request.qs == {}
    assert "api_key" not in rmock.last_request.qs


def test_open_training_stream_without_cursor(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/job1/events", text="")
    resp = client.open_training_stream("job1")
    assert "Last-Event-ID" not in resp.request.headers


def test_open_training_stream_401(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/job1/events", status_code=401)
    with pytest.raises(AuthError):
        client.open_training_stream("job1")


def test_open_training_stream_404(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/training/jobs/job1/events",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(TrainingJobNotFoundError):
        client.open_training_stream("job1")


def test_open_training_stream_500(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/job1/events", status_code=500, text="boom")
    with pytest.raises(APIError):
        client.open_training_stream("job1")


def test_open_training_stream_connectionerror(
    client: DagnamClient, monkeypatch: PytestMonkeyPatch
) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.ConnectionError("nope")

    monkeypatch.setattr(requests.Session, "request", _boom)
    with pytest.raises(APIError, match="Connection failed"):
        client.open_training_stream("job1")


def test_open_training_stream_timeout(client: DagnamClient, monkeypatch: PytestMonkeyPatch) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests.Session, "request", _boom)
    with pytest.raises(APIError, match="Request timed out"):
        client.open_training_stream("job1")


# ---------------------------------------------------------------- codegen


def test_validate_code_with_and_without_version(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{API}/v2/projects/p1/validate", json={"is_valid": True})
    client.validate_code("p1", version_id="v1")
    assert rmock.last_request.qs == {"version_id": ["v1"]}
    client.validate_architecture("p1")
    assert rmock.last_request.qs == {}


def test_codegen_get_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/projects/p1/code",
        [{"status_code": 503}, {"status_code": 200, "json": {"files": []}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.preview_code("p1") == {"files": []}
    assert rmock.call_count == 2


def test_codegen_post_500_is_not_retried(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/projects/p1/validate", status_code=500, text="boom")
    client._sleep = lambda _s: None
    with pytest.raises(APIError) as caught:
        client.validate_code("p1")
    assert caught.value.status_code == 500
    assert rmock.call_count == 1


def test_codegen_400_raises_validation(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/v2/projects/p1/validate", status_code=400, text="bad")
    with pytest.raises(CodegenValidationError):
        client.validate_code("p1")
