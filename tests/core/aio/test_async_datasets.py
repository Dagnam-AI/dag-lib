"""Async datasets client mixin."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import (
    APIError,
    DatasetNotFoundError,
    DownloadTooLargeError,
)

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, RespxMockRouter

API = "https://api.test"

pytestmark = pytest.mark.anyio


async def test_async_download_dataset(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get("/v2/datasets/ds1/download").mock(
        return_value=httpx.Response(
            200,
            content=b"data",
            headers={"content-disposition": 'attachment; filename="ds.bin"'},
        )
    )
    out = await client.download_dataset("ds1", tmp_path)
    assert out.read_bytes() == b"data"


async def test_async_download_dataset_with_version(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    route = mock.get("/v2/datasets/ds1/download").mock(
        return_value=httpx.Response(
            200,
            content=b"data",
            headers={"content-disposition": 'attachment; filename="ds.bin"'},
        )
    )
    out = await client.download_dataset("ds1", tmp_path, version="v3")
    assert out.read_bytes() == b"data"
    assert "version=v3" in str(route.calls[0].request.url)


async def test_async_download_dataset_streams_to_disk(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The download must stream via httpx (client.stream) and write chunks to
    # disk, never buffer the entire body into memory (an OOM risk for large
    # datasets).
    mock.get("/v2/datasets/ds1/download").mock(
        return_value=httpx.Response(
            200,
            content=b"streamed-bytes",
            headers={"content-disposition": 'attachment; filename="ds.bin"'},
        )
    )
    stream_used = {"called": False}
    real_stream = client._client.stream

    def spy_stream(*args: Any, **kwargs: Any) -> Any:
        stream_used["called"] = True
        return real_stream(*args, **kwargs)

    monkeypatch.setattr(client._client, "stream", spy_stream)
    out = await client.download_dataset("ds1", tmp_path)

    assert out.read_bytes() == b"streamed-bytes"
    assert stream_used["called"] is True


async def test_async_download_dataset_raises_on_error_status(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get("/v2/datasets/missing/download").mock(
        return_value=httpx.Response(
            404, headers={"Content-Type": "application/problem+json"}, json={}
        )
    )
    with pytest.raises(DatasetNotFoundError):
        await client.download_dataset("missing", tmp_path)


async def test_async_download_dataset_connect_error(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get("/v2/datasets/ds1/download").mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(APIError, match="Connection failed"):
        await client.download_dataset("ds1", tmp_path)


async def test_async_download_dataset_timeout(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get("/v2/datasets/ds1/download").mock(side_effect=httpx.ConnectTimeout("slow"))
    with pytest.raises(APIError, match="Request timed out"):
        await client.download_dataset("ds1", tmp_path)


async def test_async_get_dataset_meta_retries_transient(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: PytestMonkeyPatch
) -> None:
    async def _no_sleep(_d: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", _no_sleep)
    monkeypatch.setattr(client, "_rng", lambda: 1.0)
    mock.get("/v2/datasets/ds1/meta").mock(
        side_effect=[
            httpx.Response(503, json={}),
            httpx.Response(200, json={"id": "ds1"}),
        ]
    )
    assert await client.get_dataset_meta("ds1") == {"id": "ds1"}


async def test_async_get_dataset_meta_404_not_retried(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: PytestMonkeyPatch
) -> None:
    async def _no_sleep(_d: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", _no_sleep)
    route = mock.get("/v2/datasets/missing/meta").mock(
        return_value=httpx.Response(
            404, headers={"Content-Type": "application/problem+json"}, json={}
        )
    )
    with pytest.raises(DatasetNotFoundError):
        await client.get_dataset_meta("missing")
    assert route.call_count == 1


async def test_async_delete_dataset_retries_transient(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: PytestMonkeyPatch
) -> None:
    """DELETE is idempotent, so a transient status retries."""

    async def _no_sleep(_d: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", _no_sleep)
    monkeypatch.setattr(client, "_rng", lambda: 1.0)
    mock.delete("/v2/datasets/ds1").mock(
        side_effect=[httpx.Response(503, json={}), httpx.Response(204)]
    )
    assert await client.delete_dataset("ds1") is None


# ------------------------------------------- shared account-status 403 mapping
# Twins of the sync assertions in tests/core/client/test_sync_datasets.py: both
# transports run the same mapper, so both must raise the same typed error.


ROOT = "https://api.test/v2/datasets"


async def test_dataset_pages(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    page = {"items": [{"id": "d"}], "next_cursor": "c"}
    route = mock.get(ROOT + "?scope=mine&search=x&limit=2").mock(
        return_value=httpx.Response(200, json=page)
    )
    assert await client.list_datasets(scope="mine", search="x", limit=2) == page
    assert route.called
    mock.get(ROOT + "/d/versions").mock(return_value=httpx.Response(200, json=page))
    assert await client.list_dataset_versions("d") == page
    mock.get(ROOT + "/d").mock(return_value=httpx.Response(200, json={"id": "d"}))
    assert await client.get_dataset("d") == {"id": "d"}


async def test_the_meta_splits_carry_their_rule(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    meta = {"splits": [{"rule": {"seed": 3}}]}
    mock.get(ROOT + "/d/meta?version=v").mock(return_value=httpx.Response(200, json=meta))
    assert await client.get_dataset_meta("d", "v") == meta


async def test_roles_over_2000_entries_are_refused_locally(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    with pytest.raises(ValueError, match="2000"):
        await client.update_dataset_roles("d", {str(i): "feature" for i in range(2001)})


async def test_download_follows_the_redirect_without_the_credential(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    url = "https://store.test/d"
    first = mock.get(ROOT + "/d/download?version=v").mock(
        return_value=httpx.Response(302, headers={"Location": url})
    )
    second = mock.get(url).mock(return_value=httpx.Response(200, content=b"abc"))
    result = await client.download_dataset("d", tmp_path, version="v")
    assert result.read_bytes() == b"abc"
    assert "Authorization" in first.calls[-1].request.headers
    assert "Authorization" not in second.calls[-1].request.headers


async def test_resume_sends_range_to_the_storage_url(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    (tmp_path / "x.part").write_bytes(b"a")
    url = "https://store.test/d"
    first = mock.get(ROOT + "/d/download").mock(
        return_value=httpx.Response(302, headers={"Location": url})
    )
    second = mock.get(url).mock(
        return_value=httpx.Response(206, headers={"Content-Range": "bytes 1-2/3"}, content=b"bc")
    )
    result = await client.download_dataset("d", tmp_path, filename="x")
    assert result.read_bytes() == b"abc"
    assert "Range" not in first.calls[-1].request.headers
    assert second.calls[-1].request.headers["Range"] == "bytes=1-"


@pytest.mark.parametrize(
    ("status", "headers"),
    [(206, {"Content-Range": "bytes 0-2/3"}), (206, {}), (416, {})],
    ids=["wrong_start", "no_content_range", "range_not_satisfiable"],
)
async def test_an_unusable_partial_is_downloaded_again(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    status: int,
    headers: dict[str, str],
) -> None:
    (tmp_path / "x.part").write_bytes(b"a")
    url = "https://store.test/d"
    mock.get(ROOT + "/d/download").mock(return_value=httpx.Response(302, headers={"Location": url}))
    store = mock.get(url).mock(
        side_effect=[
            httpx.Response(status, headers=headers, content=b"abc"),
            httpx.Response(200, content=b"abc"),
        ]
    )
    result = await client.download_dataset("d", tmp_path, filename="x")
    assert result.read_bytes() == b"abc"
    assert store.call_count == 2
    assert "Range" not in store.calls[-1].request.headers


async def test_an_append_past_the_byte_limit_is_refused(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("dagnam._core.aio.datasets.resolve_max_download_bytes", lambda: 2)
    (tmp_path / "x.part").write_bytes(b"a")
    url = "https://store.test/d"
    mock.get(ROOT + "/d/download").mock(return_value=httpx.Response(302, headers={"Location": url}))
    mock.get(url).mock(
        return_value=httpx.Response(206, headers={"Content-Range": "bytes 1-2/3"}, content=b"bc")
    )
    with pytest.raises(DownloadTooLargeError):
        await client.download_dataset("d", tmp_path, filename="x")


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        ("http://store.test/d", None, "not https"),
        ("https://store.test/d", "https://other.test/d", "redirected more than once"),
    ],
    ids=["plain_http", "second_redirect"],
)
async def test_an_unsafe_download_redirect_is_refused(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    first: str,
    second: str | None,
    match: str,
) -> None:
    mock.get(ROOT + "/d/download").mock(
        return_value=httpx.Response(302, headers={"Location": first})
    )
    if second is not None:
        mock.get(first).mock(return_value=httpx.Response(302, headers={"Location": second}))
    with pytest.raises(APIError, match=match):
        await client.download_dataset("d", tmp_path, filename="x")


async def test_a_resume_that_does_not_add_up_keeps_the_partial(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    (tmp_path / "x.part").write_bytes(b"a")
    url = "https://store.test/d"
    mock.get(ROOT + "/d/download").mock(return_value=httpx.Response(302, headers={"Location": url}))
    mock.get(url).mock(
        return_value=httpx.Response(206, headers={"Content-Range": "bytes 1-2/3"}, content=b"b")
    )
    with pytest.raises(APIError, match="Incomplete download"):
        await client.download_dataset("d", tmp_path, filename="x")
    assert (tmp_path / "x.part").read_bytes() == b"ab"
    assert not (tmp_path / "x").exists()


async def test_a_full_answer_past_the_byte_limit_leaves_nothing(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("dagnam._core.aio.datasets.resolve_max_download_bytes", lambda: 2)
    url = "https://store.test/d"
    mock.get(ROOT + "/d/download").mock(return_value=httpx.Response(302, headers={"Location": url}))
    mock.get(url).mock(return_value=httpx.Response(200, content=b"abc"))
    with pytest.raises(DownloadTooLargeError):
        await client.download_dataset("d", tmp_path, filename="x")
    assert not (tmp_path / "x").exists()
    assert not (tmp_path / "x.part").exists()


async def test_async_get_dataset_projects_reads_the_linking_projects(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    listing = {"items": [{"project_id": "p1"}], "next_cursor": None}
    mock.get("/v2/datasets/ds1/projects").mock(return_value=httpx.Response(200, json=listing))
    assert await client.get_dataset_projects("ds1") == listing
