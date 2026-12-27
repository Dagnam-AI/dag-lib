"""Refusals and malformed answers of the synchronous client that no route test reaches."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.client.common import raise_for_model
from dagnam._core.client.dataset_upload import patient, signed_parts
from dagnam._core.client.deployment_notes import unanswered_create
from dagnam._core.client.projects import warn_partly_deleted
from dagnam._core.exceptions import (
    APIError,
    AuthError,
    HubError,
    ModelError,
    ResponseError,
)
from dagnam._types import JsonObject

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

API = "https://api.test"
FILES = f"{API}/v2/hub/models/m/files"
STORE = "https://store.test/o"


class _Refusal:
    """A non-v2 answer, as a hand-made stand-in: only what the mappers read."""

    def __init__(self, status: int) -> None:
        self.status_code = status
        self.text = "no"
        self.content = b"no"
        self.headers: dict[str, str] = {}


@pytest.mark.parametrize(("status", "error"), [(401, AuthError), (404, ModelError)])
def test_a_registry_refusal_without_a_model_id(status: int, error: type[Exception]) -> None:
    with pytest.raises(error):
        raise_for_model(_Refusal(status))


def test_any_other_registry_status_stays_an_api_error() -> None:
    with pytest.raises(APIError) as caught:
        raise_for_model(_Refusal(418))
    assert caught.value.status_code == 418


@pytest.mark.parametrize("parts", [None, ["x"], [{"part_number": "1"}]])
def test_dataset_parts_of_the_wrong_shape_are_refused(parts: object) -> None:
    with pytest.raises(ResponseError):
        signed_parts(cast("JsonObject", {"parts": parts} if parts is not None else {}))


def test_only_a_429_waits_for_the_inspection_queue() -> None:
    def refuse(_response: object) -> None:
        raise APIError(503, "down")

    with pytest.raises(APIError) as caught:
        patient(refuse)(_Refusal(503))
    assert caught.value.retry_after_cap is None


def test_a_refused_create_names_no_replay_key() -> None:
    refused = APIError(422, "bad name")
    assert unanswered_create(refused, "key-1") is refused


def test_a_bulk_delete_that_removed_nothing_warns_of_nothing(
    recwarn: pytest.WarningsRecorder,
) -> None:
    warn_partly_deleted([])
    assert not recwarn.list


def test_a_run_token_answer_without_a_token_is_refused(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{API}/v2/training/jobs/j/run-token", json={})
    with pytest.raises(ResponseError, match="run token"):
        client.mint_run_token("j")


def test_an_empty_run_token_binds_nothing(client: DagnamClient) -> None:
    with pytest.raises(AuthError):
        client.bind_run_token("j", "")


def test_a_dataset_upload_reservation_without_an_id_is_refused(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    data = tmp_path / "d.csv"
    data.write_text("a\n1\n", encoding="utf-8")
    rmock.post(f"{API}/v2/datasets/uploads", json={"upload": {}}, status_code=201)
    with pytest.raises(ResponseError, match="upload id"):
        client.upload_dataset(data, "n", "tabular", "csv")


def test_a_partial_answer_to_a_whole_download_is_refused(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(f"{API}/v2/datasets/d/download", status_code=206, content=b"a")
    with pytest.raises(APIError, match="partial"):
        client.download_dataset("d", tmp_path)


def test_an_api_download_that_times_out(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(f"{API}/v2/datasets/d/download", exc=requests.ReadTimeout("slow"))
    with pytest.raises(APIError, match="timed out"):
        client.download_dataset("d", tmp_path)


def test_an_answer_that_does_not_redirect_is_kept(client: DagnamClient) -> None:
    answer = requests.Response()
    answer.status_code = 200
    assert client._follow_one_redirect(answer) is answer


@pytest.mark.parametrize("page", [{}, {"items": ["x"]}, {"items": [{}]}])
def test_a_hub_file_list_of_the_wrong_shape_is_refused(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, page: JsonObject
) -> None:
    rmock.get(FILES, json=page)
    with pytest.raises(ResponseError):
        client.download_hub_model_files("m", tmp_path)


def test_one_hub_file_is_picked_and_storage_refusing_it_is_an_error(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rows = [{"id": "a", "file_name": "a.onnx"}, {"id": "b", "file_name": "b.onnx"}]
    rmock.get(FILES, json={"items": rows})
    rmock.get(f"{FILES}/b/content", status_code=302, headers={"Location": STORE})
    rmock.get(STORE, status_code=403)
    with pytest.raises(APIError, match="Storage download refused"):
        client.download_hub_model_files("m", tmp_path, file_id="b")


def test_hub_lists_send_their_filters(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/hub/models/m/derivatives", json={"items": []})
    rmock.get(f"{API}/v2/hub/models/m/reviews", json={"items": []})
    rmock.get(f"{API}/v2/licences", json={"items": []})
    client.list_hub_model_derivatives("m", stage=["merged"])
    assert rmock.last_request.qs["stage"] == ["merged"]
    client.list_hub_model_reviews("m", sort_by="newest")
    assert rmock.last_request.qs["sort_by"] == ["newest"]
    assert client.list_hub_licenses() == {"items": []}


@pytest.mark.parametrize(
    ("route", "accept", "error"),
    [
        (
            "hub/models/m/licence-acceptance",
            lambda c: c.accept_hub_license("m", "gemma"),
            HubError,
        ),
        (
            "registry/licence-acceptance",
            lambda c: c.accept_recorded_license("gemma", version_id="v"),
            ModelError,
        ),
    ],
)
def test_a_license_refused_for_another_reason_keeps_its_words(
    client: DagnamClient, rmock: RequestsMocker, route: str, accept, error: type[Exception]
) -> None:
    problem = {"code": "validation_failed", "detail": "something else"}
    rmock.post(f"{API}/v2/{route}", json=problem, status_code=422)
    with pytest.raises(error, match="something else"):
        accept(client)


def test_an_artifact_download_that_breaks_mid_body(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    content = f"{API}/v2/registry/versions/v/artifacts/a/content"
    rmock.get(content, status_code=302, headers={"Location": STORE})
    rmock.get(STORE, content=b"w")

    def broken(*_args: object, **_kwargs: object) -> Path:
        raise requests.exceptions.ChunkedEncodingError(STORE)

    monkeypatch.setattr(client, "_stream_response_to_file", broken)
    with pytest.raises(APIError, match="interrupted"):
        client.download_model_artifact_stream("v", "a", tmp_path / "w")


def test_audit_sources_that_are_not_a_list_are_refused(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{API}/v2/audits/sources", json={})
    with pytest.raises(ResponseError, match="not a list"):
        client.list_audit_sources()


def test_a_scan_of_a_missing_file_reserves_nothing(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        client.upload_audit_scan(
            tmp_path / "no.jsonl", name="n", source="jsonl", consent_version="1"
        )
    assert rmock.call_count == 0


def test_a_scan_sends_its_options_and_a_reservation_without_an_audit_is_refused(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    export = tmp_path / "e.jsonl"
    export.write_text("{}\n", encoding="utf-8")
    rmock.post(f"{API}/v2/audits/scans", json={}, status_code=201)
    with pytest.raises(ResponseError, match="no audit or upload"):
        client.upload_audit_scan(
            export,
            name="n",
            source="jsonl",
            consent_version="1",
            column_map={"a": "b"},
            window_days=7,
        )
    sent = rmock.last_request.json()
    assert (sent["column_map"], sent["window_days"]) == ({"a": "b"}, 7)


def test_an_interrupted_scan_upload_still_names_the_audit(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    export = tmp_path / "e.jsonl"
    export.write_text("{}\n", encoding="utf-8")
    reserved = {
        "audit_id": "au-1",
        "upload": {"upload": {"id": "u"}, "put": {"url": STORE, "method": "PUT", "headers": {}}},
    }
    rmock.post(f"{API}/v2/audits/scans", json=reserved, status_code=201)

    def interrupted(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("dagnam._core.client.audit.send", interrupted)
    with pytest.raises(KeyboardInterrupt) as caught:
        client.upload_audit_scan(export, name="n", source="jsonl", consent_version="1")
    assert "au-1" in "".join(caught.value.__notes__)


def test_a_transport_failure_of_a_keyless_client_keeps_its_text(
    rmock: RequestsMocker,
) -> None:
    keyless = DagnamClient(API, "")
    keyless._sleep = lambda _s: None
    rmock.get(f"{API}/v2/plans", exc=requests.ConnectionError("unreachable"))
    with pytest.raises(APIError, match="unreachable"):
        keyless._request("GET", "/v2/plans", raise_for=lambda _r: None)


def test_a_stream_that_times_out(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/big", exc=requests.ReadTimeout("slow"))
    with pytest.raises(APIError, match="timed out"):
        client._get_stream(f"{API}/v2/big")


def test_derivatives_of_every_stage_are_listed_without_a_filter(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{API}/v2/hub/models/m/derivatives", json={"items": []})
    client.list_hub_model_derivatives("m")
    assert "stage" not in rmock.last_request.qs
