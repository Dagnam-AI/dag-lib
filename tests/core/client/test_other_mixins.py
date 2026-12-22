"""Coverage for inference, training, codegen, checkpoints sync mixins."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
import requests_mock as rm_module
from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    APIError,
    AuthError,
    CodegenError,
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
    rmock.post(f"{API}/api/v1/inference/dep1/predict", status_code=404)
    client._sleep = lambda _s: None
    with pytest.raises(DeploymentNotFoundError):
        client.predict("dep1", {"x": 1})
    assert rmock.call_count == 1


def test_deployment_health_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/api/v1/inference/dep1/health",
        [{"status_code": 503}, {"status_code": 200, "json": {"status": "ok"}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.deployment_health("dep1") == {"status": "ok"}
    assert rmock.call_count == 2


def test_predict_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    # POST is not retried, so no sleep stub is needed.
    rmock.post(f"{API}/api/v1/inference/dep1/predict", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict("dep1", {"x": 1})


def test_predict_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/api/v1/inference/dep1/predict", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict("dep1", {"x": 1})


def test_predict_batch_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/api/v1/inference/dep1/predict/batch", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict_batch("dep1", [{"x": 1}])


def test_predict_batch_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/api/v1/inference/dep1/predict/batch", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.predict_batch("dep1", [{"x": 1}])


def test_deployment_health_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/api/v1/inference/dep1/health", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.deployment_health("dep1")


def test_deployment_health_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/api/v1/inference/dep1/health", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.deployment_health("dep1")


def test_schema_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/api/v1/inference/dep1/schema", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.schema("dep1")


def test_schema_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/api/v1/inference/dep1/schema", exc=requests.Timeout("slow"))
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


def test_generate_code_default_payload(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/api/v1/projects/p1/generate-code", json={"task_id": "t1"})
    client.generate_code(
        "p1",
        framework="tensorflow",
        version_id="v2",
        options={"strict": True},
        async_mode=True,
    )
    body = rmock.last_request.json()
    assert body == {
        "framework": "tensorflow",
        "version_id": "v2",
        "options": {"strict": True},
    }
    assert rmock.last_request.qs == {"async_mode": ["true"]}


def test_generate_code_explicit_payload(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/api/v1/projects/p1/generate-code", json={})
    client.generate_code("p1", payload={"custom": True})
    assert rmock.last_request.json() == {"custom": True}


def test_preview_code(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/api/v1/projects/p1/code-preview", json={"code": "..."})
    client.preview_code("p1", "pytorch", version_id="v2")
    assert rmock.last_request.qs == {"framework": ["pytorch"], "version_id": ["v2"]}


def test_preview_code_no_version(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/api/v1/projects/p1/code-preview", json={"code": "..."})
    client.preview_code("p1", "pytorch")
    assert rmock.last_request.qs == {"framework": ["pytorch"]}


def test_validate_code_with_and_without_version(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{API}/api/v1/projects/p1/validate", json={"valid": True})
    client.validate_code("p1", version_id="v1")
    assert rmock.last_request.qs == {"version_id": ["v1"]}
    client.validate_code("p1")
    assert rmock.last_request.qs == {}


def test_validate_architecture_alias(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/api/v1/projects/p1/validate", json={"valid": True})
    client.validate_architecture("p1", version_id="v1")


def test_download_code_returns_bytes(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/api/v1/projects/p1/download-code", content=b"<code>")
    result = client.download_code("p1", framework="pytorch", version_id="v1")
    assert result == b"<code>"


def test_download_code_writes_to_file(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(f"{API}/api/v1/projects/p1/download-code", content=b"<code>")
    dest = tmp_path / "out.zip"
    out = client.download_code("p1", framework="pytorch", dest_path=dest)
    assert out == dest
    assert dest.read_bytes() == b"<code>"


def test_download_code_zip_alias(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/api/v1/projects/p1/download-code", content=b"x")
    assert client.download_code_zip("p1", "pytorch") == b"x"


def test_download_code_connectionerror(
    client: DagnamClient, monkeypatch: PytestMonkeyPatch
) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.ConnectionError("nope")

    monkeypatch.setattr(requests, "get", _boom)
    with pytest.raises(APIError, match="Connection failed"):
        client.download_code("p1")


def test_download_code_timeout(client: DagnamClient, monkeypatch: PytestMonkeyPatch) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "get", _boom)
    with pytest.raises(APIError, match="Request timed out"):
        client.download_code("p1")


def test_codegen_500_raises(client: DagnamClient, rmock: RequestsMocker) -> None:
    # validate is a POST → issued once, never retried; 500 maps via raise_for_codegen.
    rmock.post(f"{API}/api/v1/projects/p1/validate", status_code=500, text="boom")
    with pytest.raises(CodegenError):
        client.validate_code("p1")


def test_codegen_get_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/api/v1/projects/p1/code-preview",
        [{"status_code": 503}, {"status_code": 200, "json": {"code": "..."}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.preview_code("p1", "pytorch") == {"code": "..."}
    assert rmock.call_count == 2


def test_codegen_get_500_not_retried_is_post(client: DagnamClient, rmock: RequestsMocker) -> None:
    # A POST validate is not retried even though 500 is transient.
    rmock.post(f"{API}/api/v1/projects/p1/validate", status_code=500, text="boom")
    client._sleep = lambda _s: None
    with pytest.raises(CodegenError):
        client.validate_code("p1")
    assert rmock.call_count == 1


def test_codegen_400_raises_validation(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{API}/api/v1/projects/p1/validate", status_code=400, text="bad")
    with pytest.raises(CodegenValidationError):
        client.validate_code("p1")


def test_codegen_text_response(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/api/v1/projects/p1/code-preview",
        text="plain",
        headers={"Content-Type": "text/plain"},
    )
    assert client.preview_code("p1", "pytorch") == "plain"


def test_codegen_empty_response(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/api/v1/projects/p1/code-preview", text="", status_code=204)
    assert client.preview_code("p1", "pytorch") is None


def test_codegen_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/api/v1/projects/p1/code-preview", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.preview_code("p1", "pytorch")


def test_codegen_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/api/v1/projects/p1/code-preview", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.preview_code("p1", "pytorch")


def test_get_code_status(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/api/v1/projects/p1/code-status/t1", json={"status": "done"})
    assert client.get_code_status("p1", "t1") == {"status": "done"}
