"""Wire-level coverage for the sync ModelsClientMixin (model registry, API v2)."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.client.models import check_artifact_format
from dagnam._core.exceptions import (
    APIError,
    ModelError,
    ModelNotFoundError,
    ResponseError,
    VersionKeptError,
)

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
ENTRIES = f"{API}/v2/registry/models"
VERSION = f"{API}/v2/registry/versions/v1"
STORE = "https://store.test/object"

CALLS: list[tuple[str, str, Callable[[DagnamClient], object]]] = [
    ("POST", ENTRIES, lambda c: c.create_model_entry({"name": "n"})),
    ("GET", f"{ENTRIES}/m1", lambda c: c.get_model_entry("m1")),
    ("GET", ENTRIES, lambda c: c.list_model_entries(search="a", cursor="n", limit=5)),
    ("PATCH", f"{ENTRIES}/m1", lambda c: c.update_model_entry("m1", {"name": "x"})),
    ("DELETE", f"{ENTRIES}/m1", lambda c: c.delete_model_entry("m1")),
    ("POST", f"{ENTRIES}/m1/versions", lambda c: c.create_model_version("m1", {"origin": "x"})),
    ("GET", f"{ENTRIES}/m1/versions", lambda c: c.list_model_versions("m1", limit=5)),
    ("GET", VERSION, lambda c: c.get_model_version("v1")),
    ("DELETE", VERSION, lambda c: c.purge_model_version("v1")),
    ("GET", f"{VERSION}/lineage", lambda c: c.get_model_version_lineage("v1")),
    ("POST", f"{VERSION}/finalize", lambda c: c.finalize_model_version("v1")),
    ("GET", f"{VERSION}/artifacts", lambda c: c.list_model_version_artifacts("v1")),
    (
        "GET",
        f"{API}/v2/registry/task-contracts/chat/versions/1.0",
        lambda c: c.get_task_contract("chat", "1.0"),
    ),
]


@pytest.mark.parametrize(("method", "url", "call"), CALLS)
def test_each_method_uses_its_route(
    client: DagnamClient,
    rmock: RequestsMocker,
    method: str,
    url: str,
    call: Callable[[DagnamClient], object],
) -> None:
    getattr(rmock, method.lower())(url, json={"id": "x"})
    call(client)
    assert rmock.last_request.method == method


@pytest.mark.parametrize("index", [0, 5])
def test_only_the_creates_send_an_idempotency_key(
    client: DagnamClient, rmock: RequestsMocker, index: int
) -> None:
    method, url, call = CALLS[index]
    getattr(rmock, method.lower())(url, json={"id": "x"}, status_code=201)
    rmock.post(f"{VERSION}/finalize", json={})
    call(client)
    assert rmock.last_request.headers.get("Idempotency-Key")
    client.finalize_model_version("v1")
    assert "Idempotency-Key" not in rmock.last_request.headers


def test_list_entries_sends_its_filters(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ENTRIES, json={"items": []})
    client.list_model_entries(search="chat", cursor=None, limit=5)
    assert rmock.last_request.qs == {"search": ["chat"], "limit": ["5"]}


def test_a_missing_entry_is_typed(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{ENTRIES}/m1", status_code=404, headers={"Content-Type": "application/problem+json"}
    )
    with pytest.raises(ModelNotFoundError):
        client.get_model_entry("m1")


def test_a_conflict_is_a_model_error(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ENTRIES, status_code=409, json={"detail": "slug taken"})
    with pytest.raises(ModelError):
        client.create_model_entry({"slug": "dup"})


def test_a_purge_answers_its_receipt_or_nothing(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.delete(VERSION, [{"json": {"status": "removed"}}, {"status_code": 204}])
    assert client.purge_model_version("v1") == {"status": "removed"}
    assert client.purge_model_version("v1") is None


def test_a_kept_version_raises(client: DagnamClient, rmock: RequestsMocker) -> None:
    message = "A deployment or the model catalogue uses this version"
    problem = {
        "type": "about:blank",
        "title": "Conflict",
        "status": 409,
        "code": "weights_served",
        "detail": message,
    }
    rmock.delete(VERSION, status_code=409, json=problem)
    with pytest.raises(VersionKeptError, match=message) as exc:
        client.purge_model_version("v1")
    assert exc.value.row == {
        "kind": "model_version",
        "id": "v1",
        "status": "kept",
        "code": "weights_served",
        "message": message,
    }


@pytest.mark.parametrize("name", ["w.pt", "w.PTH", "w.bin", "w.ckpt", "w.pkl", "w.h5"])
def test_a_pickle_or_hdf5_file_is_refused_before_any_request(
    client: DagnamClient, rmock: RequestsMocker, name: str
) -> None:
    with pytest.raises(ValueError, match="convert-to-safetensors"):
        client.upload_model_artifact("v1", name, artifact_type="weights", logical_key=name)
    assert rmock.call_count == 0
    check_artifact_format("w.safetensors")


def test_an_artifact_is_reserved_sent_and_completed(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    path = tmp_path / "w.onnx"
    path.write_bytes(b"data")
    root = f"{VERSION}/artifacts/uploads"
    put = {"method": "PUT", "url": STORE, "headers": {}}
    rmock.post(root, status_code=201, json={"upload": {"id": "u"}, "put": put})
    rmock.put(STORE)
    rmock.post(f"{root}/u/complete", json={"id": "a1", "verification_status": "pending"})

    done = client.upload_model_artifact(
        "v1", path, artifact_type="weights", logical_key="weights/w.onnx"
    )

    assert done["id"] == "a1"
    reserved = rmock.request_history[0]
    assert reserved.json() == {
        "artifact_type": "weights",
        "logical_key": "weights/w.onnx",
        "sha256": hashlib.sha256(b"data").hexdigest(),
        "size_bytes": 4,
    }
    assert reserved.headers["Idempotency-Key"]
    assert "Authorization" not in rmock.request_history[1].headers


def test_a_download_follows_one_redirect_without_the_credential(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(f"{VERSION}/artifacts/a1/content", status_code=302, headers={"Location": STORE})
    rmock.get(STORE, content=b"w")
    path = client.download_model_artifact_stream("v1", "a1", tmp_path / "w")
    assert path.read_bytes() == b"w"
    assert "Authorization" not in rmock.last_request.headers


@pytest.mark.parametrize(
    ("status", "headers", "error"),
    [
        (404, {"Content-Type": "application/problem+json"}, ModelNotFoundError),
        (302, {}, ResponseError),
    ],
)
def test_a_content_answer_without_a_redirect_raises(
    client: DagnamClient,
    rmock: RequestsMocker,
    tmp_path: Path,
    status: int,
    headers: dict[str, str],
    error: type[Exception],
) -> None:
    rmock.get(f"{VERSION}/artifacts/a1/content", status_code=status, headers=headers)
    with pytest.raises(error):
        client.download_model_artifact_stream("v1", "a1", tmp_path / "w")


def test_a_storage_refusal_or_failure_never_shows_the_url(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    signed = f"{STORE}?X-Sig=secret"
    rmock.get(f"{VERSION}/artifacts/a1/content", status_code=302, headers={"Location": signed})
    rmock.get(STORE, [{"status_code": 403}])
    with pytest.raises(APIError) as refused:
        client.download_model_artifact_stream("v1", "a1", tmp_path / "w")
    rmock.get(STORE, exc=requests.ConnectionError(signed))
    with pytest.raises(APIError, match="Connection failed") as dropped:
        client.download_model_artifact_stream("v1", "a1", tmp_path / "w")
    said = f"{refused.value}{dropped.value}"
    assert "secret" not in said
    assert "store.test" not in said


def test_recorded_license_terms_are_read_then_accepted(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{API}/v2/registry/licence-terms?version_id=v1", json={"items": []})
    assert client.recorded_license_terms(version_id="v1") == {"items": []}
    rmock.post(f"{API}/v2/registry/licence-acceptance", status_code=204)
    client.accept_recorded_license("gemma", catalog_entry_id="c1", terms_sha256="ab")
    assert rmock.last_request.json() == {
        "catalog_entry_id": "c1",
        "accept": [{"licence": "gemma", "terms_sha256": "ab"}],
    }


def test_changed_recorded_terms_say_so(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(
        f"{API}/v2/registry/licence-acceptance",
        status_code=422,
        json={"code": "validation_failed", "detail": "accept"},
    )
    with pytest.raises(ModelError, match="terms changed"):
        client.accept_recorded_license("custom", version_id="v1", terms_sha256="old")


@pytest.mark.parametrize("ids", [{}, {"catalog_entry_id": "c", "version_id": "v"}])
def test_a_recorded_license_names_exactly_one_model(
    client: DagnamClient, ids: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        client.recorded_license_terms(**ids)
