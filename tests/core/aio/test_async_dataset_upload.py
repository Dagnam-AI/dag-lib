import json
from pathlib import Path

import httpx
import pytest
from tests.typing_helpers import RespxMockRouter

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import UploadError

pytestmark = pytest.mark.anyio
ROOT = "https://api.test/v2/datasets/uploads"
URL = "https://store.test/file"
PUT = {"url": URL, "headers": {}, "method": "PUT"}


async def test_upload_reserves_puts_and_completes(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"abc")
    reserve = mock.post(ROOT).mock(
        return_value=httpx.Response(201, json={"upload": {"id": "u"}, "put": PUT})
    )
    sent = mock.put(URL).mock(return_value=httpx.Response(200, headers={}))
    complete = mock.post(ROOT + "/u/complete").mock(
        return_value=httpx.Response(200, json={"dataset": {"id": "d"}})
    )
    progress: list[int] = []
    assert await client.upload_dataset(
        path, "x", "tabular", "csv", progress_cb=lambda n, total: progress.append(n)
    ) == {"id": "d"}
    assert json.loads(reserve.calls[-1].request.content) == {
        "name": "x",
        "filename": "data.csv",
        "size_bytes": 3,
        "dataset_type": "tabular",
        "format": "csv",
        "visibility": "private",
    }
    assert "Authorization" not in sent.calls[-1].request.headers
    assert progress == [3]
    assert json.loads(complete.calls[-1].request.content) == {"parts": []}


async def test_a_large_upload_asks_for_parts_and_reports_etags(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    path = tmp_path / "d"
    path.write_bytes(b"abc")
    mock.post(ROOT).mock(
        return_value=httpx.Response(
            201, json={"upload": {"id": "u"}, "multipart": {"part_count": 2, "part_bytes": 2}}
        )
    )
    parts = mock.post(ROOT + "/u/parts").mock(
        return_value=httpx.Response(
            200, json={"parts": [{"part_number": i, "put": PUT} for i in [1, 2]]}
        )
    )
    sent = mock.put(URL).mock(return_value=httpx.Response(200, headers={"ETag": "tag"}))
    complete = mock.post(ROOT + "/u/complete").mock(
        return_value=httpx.Response(200, json={"dataset": {"id": "d"}})
    )
    await client.upload_dataset(path, "x", "tabular", "csv")
    assert sent.call_count == 2
    assert json.loads(parts.calls[-1].request.content) == {"part_numbers": [1, 2]}
    assert json.loads(complete.calls[-1].request.content) == {
        "parts": [{"part_number": i, "etag": "tag"} for i in [1, 2]]
    }


async def test_a_failed_put_cancels_the_reservation(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    path = tmp_path / "d"
    path.write_bytes(b"x")
    mock.post(ROOT).mock(return_value=httpx.Response(201, json={"upload": {"id": "u"}, "put": PUT}))
    mock.put(URL).mock(return_value=httpx.Response(403, headers={}))
    cancel = mock.delete(ROOT + "/u").mock(return_value=httpx.Response(204, headers={}))
    with pytest.raises(UploadError):
        await client.upload_dataset(path, "x", "tabular", "csv")
    assert cancel.called


async def test_url_import(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post("https://api.test/v2/datasets/from-url").mock(
        return_value=httpx.Response(202, json={"dataset_id": "d"})
    )
    assert await client.upload_dataset_from_url(URL, "n", "text", "json") == {"dataset_id": "d"}
    assert json.loads(route.calls[-1].request.content) == {
        "url": URL,
        "name": "n",
        "dataset_type": "text",
        "format": "json",
        "visibility": "private",
    }


async def test_a_part_request_that_fails_once_is_asked_again(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_wait(_seconds: float) -> None:
        pass

    monkeypatch.setattr(client, "_async_sleep", no_wait)
    path = tmp_path / "d"
    path.write_bytes(b"a")
    reserve = {"upload": {"id": "u"}, "multipart": {"part_count": 1, "part_bytes": 2}}
    mock.post(ROOT).mock(return_value=httpx.Response(201, json=reserve))
    parts = mock.post(ROOT + "/u/parts").mock(
        side_effect=[
            httpx.Response(503, json={}),
            httpx.Response(200, json={"parts": [{"part_number": 1, "put": PUT}]}),
        ]
    )
    mock.put(URL).mock(return_value=httpx.Response(200, headers={"ETag": "tag"}))
    mock.post(ROOT + "/u/complete").mock(
        return_value=httpx.Response(200, json={"dataset": {"id": "d"}})
    )
    assert await client.upload_dataset(path, "x", "tabular", "csv") == {"id": "d"}
    assert parts.call_count == 2
