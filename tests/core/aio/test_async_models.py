"""Wire-level coverage for the async AsyncModelsMixin (model registry, API v2)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.client.hub import TERMS_CHANGED
from dagnam._core.exceptions import (
    APIError,
    ModelError,
    ModelNotFoundError,
    ResponseError,
    VersionKeptError,
)
from dagnam._core.pagination import aiter_items

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

API = "https://api.test"
ENTRIES = "/v2/registry/models"
VERSION = "/v2/registry/versions/v1"
STORE = "https://store.test/object"

pytestmark = pytest.mark.anyio

CALLS: list[tuple[str, str, Callable[[AsyncDagnamClient], Awaitable[object]]]] = [
    ("POST", ENTRIES, lambda c: c.create_model_entry({"name": "n"})),
    ("GET", f"{ENTRIES}/m1", lambda c: c.get_model_entry("m1")),
    ("GET", ENTRIES, lambda c: c.list_model_entries(search="a")),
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
        "/v2/registry/task-contracts/chat/versions/1.0",
        lambda c: c.get_task_contract("chat", "1.0"),
    ),
]


@pytest.mark.parametrize(("method", "path", "call"), CALLS)
async def test_each_method_uses_its_route(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    method: str,
    path: str,
    call: Callable[[AsyncDagnamClient], Awaitable[object]],
) -> None:
    route = getattr(mock, method.lower())(path)
    route.mock(return_value=httpx.Response(200, json={"id": "x"}))
    await call(client)
    assert route.called


async def test_a_missing_entry_is_typed(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(f"{ENTRIES}/m1").mock(
        return_value=httpx.Response(404, headers={"Content-Type": "application/problem+json"})
    )
    with pytest.raises(ModelNotFoundError):
        await client.get_model_entry("m1")


async def test_a_purge_with_no_row_answers_none(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.delete(VERSION).mock(return_value=httpx.Response(204))
    assert await client.purge_model_version("v1") is None


async def test_a_pickle_is_refused_before_any_request(client: AsyncDagnamClient) -> None:
    with pytest.raises(ValueError, match="convert-to-safetensors"):
        await client.upload_model_artifact(
            "v1", "w.pt", artifact_type="weights", logical_key="w.pt"
        )


async def test_an_artifact_is_reserved_sent_and_completed(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    path = tmp_path / "w.onnx"
    path.write_bytes(b"data")
    root = f"{VERSION}/artifacts/uploads"
    put = {"method": "PUT", "url": STORE, "headers": {}}
    mock.post(root).mock(return_value=httpx.Response(201, json={"upload": {"id": "u"}, "put": put}))
    stored = mock.put(STORE).mock(return_value=httpx.Response(200))
    mock.post(f"{root}/u/complete").mock(return_value=httpx.Response(200, json={"id": "a1"}))

    done = await client.upload_model_artifact(
        "v1", path, artifact_type="weights", logical_key="weights/w.onnx"
    )

    assert done == {"id": "a1"}
    assert "Authorization" not in stored.calls[0].request.headers


async def test_a_download_follows_one_redirect_without_the_credential(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(f"{VERSION}/artifacts/a1/content").mock(
        return_value=httpx.Response(302, headers={"Location": STORE})
    )
    stored = mock.get(STORE).mock(return_value=httpx.Response(200, content=b"w"))
    path = await client.download_model_artifact("v1", "a1", tmp_path / "w")
    assert path == tmp_path / "w"
    assert "Authorization" not in stored.calls[0].request.headers


@pytest.mark.parametrize(
    ("status", "headers", "error"),
    [
        (404, {"Content-Type": "application/problem+json"}, ModelNotFoundError),
        (302, {}, ResponseError),
    ],
)
async def test_a_content_answer_without_a_redirect_raises(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    status: int,
    headers: dict[str, str],
    error: type[Exception],
) -> None:
    mock.get(f"{VERSION}/artifacts/a1/content").mock(
        return_value=httpx.Response(status, headers=headers)
    )
    with pytest.raises(error):
        await client.download_model_artifact("v1", "a1", tmp_path / "w")


async def test_a_storage_refusal_or_failure_raises(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(f"{VERSION}/artifacts/a1/content").mock(
        return_value=httpx.Response(302, headers={"Location": STORE})
    )
    mock.get(STORE).mock(side_effect=[httpx.Response(403), httpx.ReadError("dropped")])
    with pytest.raises(APIError, match="refused"):
        await client.download_model_artifact("v1", "a1", tmp_path / "w")
    with pytest.raises(APIError, match="interrupted"):
        await client.download_model_artifact("v1", "a1", tmp_path / "w")


async def test_every_page_is_listed_without_an_empty_cursor(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.get(ENTRIES)
    route.mock(
        side_effect=[
            httpx.Response(200, json={"items": [{"id": "a"}], "next_cursor": "n"}),
            httpx.Response(200, json={"items": [{"id": "b"}], "next_cursor": None}),
        ]
    )
    found = [
        item["id"]
        async for item in aiter_items(lambda c: client.list_model_entries(cursor=c, limit=1))
    ]
    assert found == ["a", "b"]
    assert [dict(call.request.url.params) for call in route.calls] == [
        {"limit": "1"},
        {"cursor": "n", "limit": "1"},
    ]


async def test_a_served_version_is_kept(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    problem = {"code": "weights_served", "status": 409, "detail": "in use"}
    mock.delete(VERSION).mock(return_value=httpx.Response(409, json=problem))
    with pytest.raises(VersionKeptError, match="in use"):
        await client.purge_model_version("v1")


async def test_recorded_license_terms_are_read_then_accepted(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get("https://api.test/v2/registry/licence-terms?version_id=v1").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    accept = mock.post("https://api.test/v2/registry/licence-acceptance").mock(
        return_value=httpx.Response(204)
    )

    assert await client.recorded_license_terms(version_id="v1") == {"items": []}
    await client.accept_recorded_license("gemma", catalog_entry_id="c1", terms_sha256="ab")

    assert json.loads(accept.calls[-1].request.content) == {
        "catalog_entry_id": "c1",
        "accept": [{"licence": "gemma", "terms_sha256": "ab"}],
    }


@pytest.mark.parametrize(
    ("field", "said"), [("accept", TERMS_CHANGED), ("version_id", "version_id")]
)
async def test_a_refused_recorded_license_says_when_the_terms_changed(
    client: AsyncDagnamClient, mock: RespxMockRouter, field: str, said: str
) -> None:
    mock.post("https://api.test/v2/registry/licence-acceptance").mock(
        return_value=httpx.Response(422, json={"code": "validation_error", "detail": field})
    )

    with pytest.raises(ModelError, match=re.escape(said)):
        await client.accept_recorded_license("custom", version_id="v1", terms_sha256="old")
