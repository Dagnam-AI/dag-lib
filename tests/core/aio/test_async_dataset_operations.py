import json

import httpx
import pytest
from tests.typing_helpers import RespxMockRouter

from dagnam._core.aio import AsyncDagnamClient

pytestmark = pytest.mark.anyio

ROOT = "https://api.test/v2/datasets/d/versions/v"


async def test_version_actions(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    op = mock.post(ROOT + "/operations").mock(return_value=httpx.Response(202, json={"id": "a"}))
    assert await client.scan_pii("d", "v") == {"id": "a"}
    assert json.loads(op.calls[-1].request.content) == {"kind": "pii_scan", "params": {}}
    assert op.calls[-1].request.headers["Idempotency-Key"]
    await client.create_explicit_splits("d", "v", {"train": [0]})
    assert json.loads(op.calls[-1].request.content) == {
        "kind": "explicit_split",
        "params": {"member_row_indices": {"train": [0]}},
    }
    read = mock.get("https://api.test/v2/datasets/d/operations/a").mock(
        return_value=httpx.Response(200, json={"status": "succeeded"})
    )
    assert await client.get_dataset_operation("d", "a") == {"status": "succeeded"}
    assert read.called
    ratio = mock.post(ROOT + "/splits/ratio").mock(
        return_value=httpx.Response(201, json={"items": []})
    )
    assert await client.split_by_ratio("d", "v", {"train": 0.8, "test": 0.2}, seed=2) == {
        "items": []
    }
    assert json.loads(ratio.calls[-1].request.content) == {
        "ratios": {"train": 0.8, "test": 0.2},
        "seed": 2,
    }
    reports = mock.get(ROOT + "/reports?cursor=c").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    assert await client.list_version_reports("d", "v", cursor="c") == {"items": []}
    assert reports.called


async def test_a_pii_policy_is_sent(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post("https://api.test/v2/datasets/d/versions/v/operations").mock(
        return_value=httpx.Response(202, json={"id": "a"})
    )
    await client.scan_pii("d", "v", {"email": "redact"})
    assert json.loads(route.calls[-1].request.content) == {
        "kind": "pii_scan",
        "params": {"policy": {"email": "redact"}},
    }


async def test_the_runs_that_read_a_dataset_are_a_cursor_page(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    page = {"items": [], "next_cursor": None}
    route = mock.get("https://api.test/v2/datasets/d/runs?cursor=c").mock(
        return_value=httpx.Response(200, json=page)
    )
    assert await client.list_dataset_runs("d", cursor="c") == page
    assert route.called
