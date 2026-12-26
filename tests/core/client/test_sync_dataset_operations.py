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
