from collections.abc import Callable
from pathlib import Path

import pytest
import requests
from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.client.hub import check_format
from dagnam._core.exceptions import (
    APIError,
    HubError,
    HubModelNotFoundError,
    HubRuleError,
    ResponseError,
    UploadError,
)

ROOT = "https://api.test/v2/hub/models"
URL = "https://store.test/object"


def test_list_hub_models(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "?search=abc", status_code=200, json={"id": "m"})
    assert client.list_hub_models(search="abc") == {"id": "m"}
    assert rmock.call_count == 1


def test_get_hub_model(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/m", status_code=200, json={"id": "m"})
    assert client.get_hub_model("m") == {"id": "m"}
    assert rmock.call_count == 1


def test_create_hub_model(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "", status_code=200, json={"id": "m"})
    assert client.create_hub_model({"name": "n", "version": "1.2.3"}) == {"id": "m"}
    assert rmock.call_count == 1
    assert rmock.last_request.json() == {"name": "n", "version": "1.2.3"}


def test_delete_hub_model(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(ROOT + "/m", status_code=204, headers={})
    assert client.delete_hub_model("m") is None
    assert rmock.call_count == 1


def test_finalize_hub_model(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/m/finalize", status_code=200, json={"id": "m"})
    assert client.finalize_hub_model("m") == {"id": "m"}
    assert rmock.call_count == 1


def test_list_hub_model_files(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/m/files?version_id=v", status_code=200, json={"id": "m"})
    assert client.list_hub_model_files("m", "v") == {"id": "m"}
    assert rmock.call_count == 1


def test_delete_hub_model_file(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(ROOT + "/m/files/f", status_code=204, headers={})
    assert client.delete_hub_model_file("m", "f") is None
    assert rmock.call_count == 1


def test_list_hub_model_versions(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/m/versions", status_code=200, json={"id": "m"})
    assert client.list_hub_model_versions("m") == {"id": "m"}
    assert rmock.call_count == 1


def test_create_hub_model_version(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/m/versions", status_code=200, json={"id": "m"})
    assert client.create_hub_model_version("m", {"version": "1.0.0"}) == {"id": "m"}
    assert rmock.call_count == 1
    assert rmock.last_request.json() == {"version": "1.0.0"}


def test_finalize_hub_model_version(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/m/versions/v/finalize", status_code=200, json={"id": "m"})
    assert client.finalize_hub_model_version("m", "v") == {"id": "m"}
    assert rmock.call_count == 1


def test_delete_hub_model_version(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(ROOT + "/m/versions/v", status_code=204, headers={})
    assert client.delete_hub_model_version("m", "v") is None
    assert rmock.call_count == 1


def test_link_hub_model_design(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.put(ROOT + "/m/versions/v/architecture", status_code=200, json={"id": "m"})
    assert client.link_hub_model_design("m", "v", {"project_id": "p"}) == {"id": "m"}
    assert rmock.call_count == 1
    assert rmock.last_request.json() == {"project_id": "p"}


def test_get_hub_model_architecture(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/m/versions/v/architecture", status_code=200, json={"id": "m"})
    assert client.get_hub_model_architecture("m", "v") == {"id": "m"}
    assert rmock.call_count == 1


def test_list_hub_model_derivatives(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        ROOT + "/m/derivatives?stage=adapter&limit=20&cursor=c", status_code=200, json={"id": "m"}
    )
    assert client.list_hub_model_derivatives("m", stage=["adapter"], cursor="c") == {"id": "m"}
    assert rmock.call_count == 1


def test_star_hub_model(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/m/star", status_code=204, headers={})
    assert client.star_hub_model("m") is None
    assert rmock.call_count == 1


def test_unstar_hub_model(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(ROOT + "/m/star", status_code=204, headers={})
    assert client.unstar_hub_model("m") is None
    assert rmock.call_count == 1


def test_list_hub_model_reviews(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/m/reviews?limit=20", status_code=200, json={"id": "m"})
    assert client.list_hub_model_reviews("m") == {"id": "m"}
    assert rmock.call_count == 1


def test_add_hub_model_review(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/m/reviews", status_code=200, json={"id": "m"})
    assert client.add_hub_model_review("m", {"rating": 4}) == {"id": "m"}
    assert rmock.call_count == 1
    assert rmock.last_request.json() == {"rating": 4}


def test_list_hub_categories(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/categories", status_code=200, json={"id": "m"})
    assert client.list_hub_categories() == {"id": "m"}
    assert rmock.call_count == 1


def test_get_hub_featured(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/featured", status_code=200, json={"id": "m"})
    assert client.get_hub_featured() == {"id": "m"}
    assert rmock.call_count == 1


def test_get_hub_trending(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/trending?days=7", status_code=200, json={"id": "m"})
    assert client.get_hub_trending() == {"id": "m"}
    assert rmock.call_count == 1


def test_list_hub_starred(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/starred?sort_by=date_starred&limit=20", status_code=200, json={"id": "m"})
    assert client.list_hub_starred() == {"id": "m"}
    assert rmock.call_count == 1


@pytest.mark.parametrize("suffix", ["pt", "pth", "bin", "pkl", "ckpt", "h5", "json"])
def test_a_pickle_or_h5_file_is_refused_before_any_request_with_the_conversion_hint(
    client: DagnamClient, rmock: RequestsMocker, suffix: str
) -> None:
    with pytest.raises(ValueError, match="convert-to-safetensors"):
        client.upload_model_file("m", "x." + suffix)


@pytest.mark.parametrize("name", ["x.onnx", "x.safetensors", "config.json"])
def test_upload_file_is_three_calls(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, name: str
) -> None:
    path = tmp_path / name
    path.write_bytes(b"abc")
    root = ROOT + "/m/files/uploads"
    rmock.post(
        root + "?version_id=v",
        status_code=201,
        json={"upload": {"id": "u"}, "put": {"method": "PUT", "url": URL, "headers": {}}},
    )
    rmock.put(URL, status_code=200, headers={})
    rmock.post(root + "/u/complete", status_code=200, json={"id": "f"})
    assert client.upload_model_file("m", str(path), "v") == {"id": "f"}
    assert rmock.request_history[0].json() == {"filename": name, "size_bytes": 3}
    assert "Authorization" not in rmock.request_history[1].headers
    assert rmock.last_request.json() == {"parts": []}
    assert rmock.call_count == 3


def test_the_platforms_format_refusal_shows_its_hint(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    path = tmp_path / "x.onnx"
    path.write_bytes(b"x")
    rmock.post(
        ROOT + "/m/files/uploads",
        status_code=422,
        json={
            "code": "model_format_unsupported",
            "detail": "Unsupported",
            "convert_with": "convert locally",
        },
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(UploadError, match="convert locally"):
        client.upload_model_file("m", str(path))


def test_add_file_from_training_posts_and_uploads_nothing(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(ROOT + "/m/files/from-training?version_id=v", status_code=201, json={"id": "f"})
    assert client.add_file_from_training("m", "j", checkpoint_id="c", version_id="v") == {"id": "f"}
    assert rmock.last_request.json() == {
        "job_id": "j",
        "artifact": "checkpoint",
        "checkpoint_id": "c",
    }


def test_download_fetches_each_file_through_its_redirect(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(
        ROOT + "/m/files",
        status_code=200,
        json={"items": [{"id": x, "file_name": x} for x in ["a", "b"]]},
    )
    for x in ["a", "b"]:
        rmock.get(
            ROOT + "/m/files/" + x + "/content", status_code=302, headers={"Location": URL + x}
        )
        rmock.get(URL + x, status_code=200, content=x.encode())
    paths = client.download_hub_model_files("m", tmp_path)
    assert [p.read_bytes() for p in paths] == [b"a", b"b"]
    assert "Authorization" not in rmock.last_request.headers


def test_a_hostile_file_name_cannot_leave_the_destination(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    rmock.get(
        ROOT + "/m/files", status_code=200, json={"items": [{"id": "f", "file_name": "../outside"}]}
    )
    with pytest.raises(ResponseError):
        client.download_hub_model_files("m", tmp_path / "out")
    assert not (tmp_path / "outside").exists()


def test_update_sends_only_documented_fields(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.patch(ROOT + "/m", status_code=200, json={"name": "new"})
    assert client.update_hub_model("m", {"name": "new"}) == {"name": "new"}
    assert rmock.last_request.json() == {"name": "new"}
    with pytest.raises(ValueError):
        client.update_hub_model("m", {"downloads_count": 1})


@pytest.mark.parametrize("version", ["v1.0.0", "1.2", "1.2.3.4", "\uff11.2.3", "1.2.3\n"])
def test_a_version_label_must_be_three_ascii_numbers(
    client: DagnamClient, rmock: RequestsMocker, version: str
) -> None:
    with pytest.raises(ValueError):
        client.create_hub_model_version("m", {"version": version})


def test_fork_is_gone_and_use_in_studio_posts(client: DagnamClient, rmock: RequestsMocker) -> None:
    assert not hasattr(client, "fork_hub_model")
    rmock.post(ROOT + "/m/use-in-studio", status_code=201, json={"project_id": "p"})
    assert client.use_hub_model_in_studio("m", {"version_id": "v"}) == {"project_id": "p"}
    assert rmock.last_request.json() == {"version_id": "v"}


def test_accepting_a_license_names_the_terms(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/m/licence-acceptance", status_code=204)
    client.accept_hub_license("m", "custom", "ab")
    assert rmock.last_request.json() == {"accept": [{"licence": "custom", "terms_sha256": "ab"}]}


def test_drafts_and_report(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT + "/drafts?cursor=c", status_code=200, json={"items": []})
    assert client.list_hub_drafts(cursor="c") == {"items": []}
    rmock.post(ROOT + "/m/report", status_code=201, json={"id": "r"})
    sent = client.report_hub_model("m", "spam", details="d", good_faith=True)
    assert sent == {"id": "r"}
    assert rmock.last_request.json() == {"reason": "spam", "details": "d", "good_faith": True}


def test_boolean_filters_are_sent_lower_case(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ROOT, status_code=200, json={"items": []})
    client.list_hub_models(is_official=True, is_verified=False)
    assert "is_official=true&is_verified=false" in rmock.last_request.url


def test_a_pending_or_refused_file_is_not_downloaded(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    items = [
        {"id": "a", "file_name": "a", "scan_status": "pending"},
        {"id": "b", "file_name": "b", "scan_status": "rejected"},
    ]
    rmock.get(ROOT + "/m/files", status_code=200, json={"items": items})
    with pytest.warns(UserWarning, match=r"Not downloaded: 'a' \(pending\), 'b' \(rejected\)"):
        assert client.download_hub_model_files("m", tmp_path) == []
    assert rmock.call_count == 1


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (404, {}, HubModelNotFoundError),
        (409, {"code": "version_published", "detail": "no"}, HubRuleError),
        (400, {"detail": "no"}, HubError),
    ],
)
def test_a_refusal_is_the_typed_error(
    client: DagnamClient,
    rmock: RequestsMocker,
    status: int,
    body: dict[str, str],
    error: type[Exception],
) -> None:
    rmock.delete(
        ROOT + "/m/files/f",
        status_code=status,
        json=body,
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(error):
        client.delete_hub_model_file("m", "f")


@pytest.mark.parametrize(
    ("path", "call", "keyed"),
    [
        ("", lambda c: c.create_hub_model({}), True),
        ("/m/versions", lambda c: c.create_hub_model_version("m", {"version": "1.0.0"}), True),
        ("/m/use-in-studio", lambda c: c.use_hub_model_in_studio("m"), True),
        (
            "/m/report",
            lambda c: c.report_hub_model("m", "spam", details="d", good_faith=True),
            True,
        ),
        ("/m/finalize", lambda c: c.finalize_hub_model("m"), False),
        ("/m/files/from-training", lambda c: c.add_file_from_training("m", "j"), False),
    ],
)
def test_only_a_keyed_post_is_retried_and_with_the_same_key(
    client: DagnamClient,
    rmock: RequestsMocker,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    call: Callable[[DagnamClient], object],
    keyed: bool,
) -> None:
    monkeypatch.setattr(client, "_sleep", lambda _seconds: None)
    rmock.post(
        ROOT + path, [{"status_code": 503, "json": {}}, {"status_code": 201, "json": {"id": "x"}}]
    )
    if keyed:
        call(client)
        keys = [r.headers["Idempotency-Key"] for r in rmock.request_history]
        assert len(keys) == 2
        assert keys[0] == keys[1]
    else:
        with pytest.raises(APIError):
            call(client)
        assert rmock.call_count == 1


def test_a_get_is_retried_and_a_transport_failure_is_wrapped(
    client: DagnamClient, rmock: RequestsMocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "_sleep", lambda _seconds: None)
    rmock.get(ROOT + "/m", [{"status_code": 503, "json": {}}, {"json": {"id": "m"}}])
    assert client.get_hub_model("m") == {"id": "m"}
    rmock.get(ROOT + "/n", exc=requests.ConnectionError("down"))
    with pytest.raises(APIError):
        client.get_hub_model("n")


def test_a_full_inspection_queue_is_waited_out(
    client: DagnamClient,
    rmock: RequestsMocker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(client, "_sleep", waits.append)
    path = tmp_path / "w.onnx"
    path.write_bytes(b"x")
    root = ROOT + "/m/files/uploads"
    put = {"method": "PUT", "url": URL, "headers": {}}
    rmock.post(root, status_code=201, json={"upload": {"id": "u"}, "put": put})
    rmock.put(URL)
    rmock.post(
        root + "/u/complete",
        [
            {"status_code": 429, "headers": {"Retry-After": "30"}, "json": {}},
            {"json": {"id": "f"}},
        ],
    )
    assert client.upload_model_file("m", str(path)) == {"id": "f"}
    assert waits == [30]


@pytest.mark.parametrize("name", ["model.gguf", "NOTICE", "LICENSE"])
def test_gguf_weights_and_license_files_are_accepted(name: str) -> None:
    check_format(name)


def test_accepting_stale_terms_says_to_look_again(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    body = {"code": "validation_failed", "detail": "accept"}
    rmock.post(ROOT + "/m/licence-acceptance", status_code=422, json=body)
    with pytest.raises(HubError, match="terms changed"):
        client.accept_hub_license("m", "custom", "old")
