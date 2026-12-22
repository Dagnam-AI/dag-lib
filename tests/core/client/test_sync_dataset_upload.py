from pathlib import Path

import pytest
from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import UploadError

ROOT = "https://api.test/v2/datasets/uploads"
URL = "https://store.test/file"
PUT = {"url": URL, "headers": {}, "method": "PUT"}


def test_upload_reserves_puts_and_completes(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"abc")
    rmock.post(ROOT, status_code=201, json={"upload": {"id": "u"}, "put": PUT})
    rmock.put(URL, status_code=200, headers={})
    rmock.post(ROOT + "/u/complete", status_code=200, json={"dataset": {"id": "d"}})
    progress: list[int] = []
    assert client.upload_dataset(
        path, "x", "tabular", "csv", progress_cb=lambda n, total: progress.append(n)
    ) == {"id": "d"}
    assert rmock.request_history[0].json() == {
        "name": "x",
        "filename": "data.csv",
        "size_bytes": 3,
        "dataset_type": "tabular",
        "format": "csv",
        "visibility": "private",
    }
    assert "Authorization" not in rmock.request_history[1].headers
    body = rmock.request_history[1].body
    assert body is not None
    assert not isinstance(body, bytes)
    assert b"".join(body) == b"abc"
    assert progress == [3]
    assert rmock.request_history[-1].json() == {"parts": []}


def test_a_large_upload_asks_for_parts_and_reports_etags(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    path = tmp_path / "d"
    path.write_bytes(b"abc")
    rmock.post(
        ROOT,
        status_code=201,
        json={"upload": {"id": "u"}, "multipart": {"part_count": 2, "part_bytes": 2}},
    )
    rmock.post(
        ROOT + "/u/parts",
        status_code=200,
        json={"parts": [{"part_number": i, "put": PUT} for i in [1, 2]]},
    )
    rmock.put(URL, status_code=200, headers={"ETag": "tag"})
    rmock.post(ROOT + "/u/complete", status_code=200, json={"dataset": {"id": "d"}})
    client.upload_dataset(path, "x", "tabular", "csv")
    assert rmock.call_count == 5
    assert rmock.request_history[1].json() == {"part_numbers": [1, 2]}
    assert rmock.request_history[-1].json() == {
        "parts": [{"part_number": i, "etag": "tag"} for i in [1, 2]]
    }


def test_a_failed_put_cancels_the_reservation(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    path = tmp_path / "d"
    path.write_bytes(b"x")
    rmock.post(ROOT, status_code=201, json={"upload": {"id": "u"}, "put": PUT})
    rmock.put(URL, status_code=403, headers={})
    rmock.delete(ROOT + "/u", status_code=204, headers={})
    with pytest.raises(UploadError):
        client.upload_dataset(path, "x", "tabular", "csv")
    assert rmock.last_request.method == "DELETE"


def test_url_import(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post("https://api.test/v2/datasets/from-url", status_code=202, json={"dataset_id": "d"})
    assert client.upload_dataset_from_url(URL, "n", "text", "json") == {"dataset_id": "d"}
    assert rmock.request_history[-1].json() == {
        "url": URL,
        "name": "n",
        "dataset_type": "text",
        "format": "json",
        "visibility": "private",
    }


def test_a_part_request_that_fails_once_is_asked_again(
    client: DagnamClient,
    rmock: RequestsMocker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client, "_sleep", lambda _seconds: None)
    path = tmp_path / "d"
    path.write_bytes(b"a")
    reserve = {"upload": {"id": "u"}, "multipart": {"part_count": 1, "part_bytes": 2}}
    rmock.post(ROOT, status_code=201, json=reserve)
    rmock.post(
        ROOT + "/u/parts",
        [
            {"status_code": 503, "json": {}},
            {"status_code": 200, "json": {"parts": [{"part_number": 1, "put": PUT}]}},
        ],
    )
    rmock.put(URL, status_code=200, headers={"ETag": "tag"})
    rmock.post(ROOT + "/u/complete", status_code=200, json={"dataset": {"id": "d"}})
    assert client.upload_dataset(path, "x", "tabular", "csv") == {"id": "d"}
    assert [r.method for r in rmock.request_history] == ["POST", "POST", "POST", "PUT", "POST"]
    assert rmock.request_history[0].headers["Idempotency-Key"]
    assert rmock.request_history[-1].headers["Idempotency-Key"]


def test_description_and_license_are_sent(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    path = tmp_path / "d"
    path.write_bytes(b"a")
    rmock.post(ROOT, status_code=201, json={"upload": {"id": "u"}, "put": PUT})
    rmock.put(URL, status_code=200)
    rmock.post(ROOT + "/u/complete", status_code=200, json={"dataset": {"id": "d"}})
    client.upload_dataset(path, "x", "tabular", "csv", description="about", license="mit")
    body = rmock.request_history[0].json()
    assert (body["description"], body["license"]) == ("about", "mit")
    rmock.post("https://api.test/v2/datasets/from-url", status_code=202, json={"dataset_id": "d"})
    client.upload_dataset_from_url(URL, "n", "text", "json", description="about")
    assert rmock.last_request.json()["description"] == "about"
