from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient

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
