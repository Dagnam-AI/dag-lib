import pytest
from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError

ROOT = "https://api.test/v2/datasets/d/versions/v"


def test_version_actions(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/operations", status_code=202, json={"id": "a"})
    assert client.scan_pii("d", "v") == {"id": "a"}
    assert rmock.request_history[-1].json() == {"kind": "pii_scan", "params": {}}
    assert rmock.request_history[-1].headers["Idempotency-Key"]
    client.create_explicit_splits("d", "v", {"train": [0]})
    assert rmock.request_history[-1].json() == {
        "kind": "explicit_split",
        "params": {"member_row_indices": {"train": [0]}},
    }
    rmock.get(
        "https://api.test/v2/datasets/d/operations/a", status_code=200, json={"status": "succeeded"}
    )
    assert client.get_dataset_operation("d", "a") == {"status": "succeeded"}
    assert rmock.call_count > 0
    rmock.post(ROOT + "/splits/ratio", status_code=201, json={"items": []})
    assert client.split_by_ratio("d", "v", {"train": 0.8, "test": 0.2}, seed=2) == {"items": []}
    assert rmock.request_history[-1].json() == {"ratios": {"train": 0.8, "test": 0.2}, "seed": 2}
    rmock.get(ROOT + "/reports?cursor=c", status_code=200, json={"items": []})
    assert client.list_version_reports("d", "v", cursor="c") == {"items": []}
    assert rmock.call_count > 0


def test_a_pii_policy_is_sent(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROOT + "/operations", status_code=202, json={"id": "a"})
    client.scan_pii("d", "v", {"email": "redact"})
    assert rmock.last_request.json() == {
        "kind": "pii_scan",
        "params": {"policy": {"email": "redact"}},
    }


def test_a_refused_split_carries_the_platforms_text(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(ROOT + "/operations", status_code=422, json={"detail": "row 9 is out of range"})
    with pytest.raises(APIError, match="row 9 is out of range"):
        client.create_explicit_splits("d", "v", {"train": [9]})
    assert rmock.call_count == 1


def test_the_runs_that_read_a_dataset_are_a_cursor_page(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    url = ROOT.split("/versions/")[0] + "/runs"
    rmock.get(url + "?cursor=c", json={"items": [], "next_cursor": None})
    assert client.list_dataset_runs("d", cursor="c") == {"items": [], "next_cursor": None}
    assert rmock.call_count == 1


DATASETS = "https://api.test/v2/datasets"


def test_a_version_delete_is_sent_once(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(ROOT, status_code=503)
    with pytest.raises(APIError) as lost:
        client.delete_dataset_version("d", "v")
    assert rmock.call_count == 1
    assert "may have been deleted" in lost.value.__notes__[0]
    rmock.delete(ROOT, status_code=204)
    client.delete_dataset_version("d", "v")
    assert rmock.last_request.body is None


def test_a_version_in_use_names_why(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(
        ROOT,
        status_code=409,
        headers={"Content-Type": "application/problem+json"},
        json={"code": "version_in_use", "detail": "in use", "reason": "pinned", "status": 409},
    )
    with pytest.raises(APIError, match=r"in use \(reason: pinned\)") as refused:
        client.delete_dataset_version("d", "v")
    assert refused.value.code == "version_in_use"


def test_deleted_datasets_are_listed_and_restored(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{DATASETS}/deleted", json={"items": [], "next_cursor": None})
    assert client.list_deleted_datasets() == {"items": [], "next_cursor": None}
    assert rmock.last_request.qs == {}
    client.list_deleted_datasets(limit=5, cursor="c1")
    assert rmock.last_request.qs == {"limit": ["5"], "cursor": ["c1"]}
    rmock.post(f"{DATASETS}/d/restore", json={"id": "d"})
    assert client.restore_dataset("d") == {"id": "d"}
    assert rmock.last_request.body is None


def test_an_operation_cancel_is_sent_once(client: DagnamClient, rmock: RequestsMocker) -> None:
    url = f"{DATASETS}/d/operations/a/cancel"
    rmock.post(url, status_code=503)
    with pytest.raises(APIError) as lost:
        client.cancel_dataset_operation("d", "a")
    assert rmock.call_count == 1
    assert "cancel may have been made" in lost.value.__notes__[0]
    assert "Idempotency-Key" not in rmock.last_request.headers
    rmock.post(url, status_code=202, json={"id": "a", "status": "cancelled"})
    assert client.cancel_dataset_operation("d", "a")["status"] == "cancelled"
