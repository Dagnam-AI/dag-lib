"""Async projects client mixin."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import APIError, ProjectNotFoundError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.typing_helpers import PytestMonkeyPatch, RespxMockRouter

pytestmark = pytest.mark.anyio

PROBLEM = {"Content-Type": "application/problem+json"}


async def test_async_projects_full_surface(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    ok = httpx.Response(200, json={"id": "p1"})
    routes = [
        mock.get("/v2/projects").mock(return_value=ok),
        mock.get("/v2/projects/p1").mock(return_value=ok),
        mock.post("/v2/projects").mock(return_value=ok),
        mock.patch("/v2/projects/p1").mock(return_value=ok),
        mock.delete("/v2/projects/p1").mock(return_value=httpx.Response(204)),
        mock.get("/v2/projects/deleted").mock(return_value=ok),
        mock.post("/v2/projects/p1/restore").mock(return_value=ok),
        mock.post("/v2/projects/p1/duplicate").mock(return_value=ok),
        mock.post("/v2/projects/p1/versions").mock(return_value=ok),
        mock.post("/v2/projects/import-dag").mock(return_value=ok),
        mock.post("/v2/projects/p1/import-dag").mock(return_value=ok),
        mock.post("/v2/projects/p1/datasets").mock(return_value=ok),
        mock.get("/v2/projects/p1/datasets").mock(return_value=ok),
        mock.delete("/v2/projects/p1/datasets/d1").mock(return_value=httpx.Response(204)),
        mock.get("/v2/projects/p1/versions").mock(return_value=ok),
        mock.get("/v2/projects/p1/versions/v1").mock(return_value=ok),
        mock.get("/v2/projects/p1/versions/latest").mock(return_value=ok),
        mock.get("/v2/projects/p1/versions/compare").mock(return_value=ok),
        mock.post("/v2/projects/p1/versions/v1/restore").mock(return_value=ok),
        mock.delete("/v2/projects/p1/versions/v1").mock(return_value=httpx.Response(204)),
    ]

    await client.list_projects(limit=1)
    await client.get_project("p1")
    await client.create_project({"title": "t"})
    await client.update_project("p1", {"title": "u"})
    await client.delete_project("p1")
    await client.list_deleted_projects(cursor="c")
    await client.restore_project("p1", revoke_share_links=True)
    await client.duplicate_project("p1", title="copy")
    await client.save_architecture("p1", {})
    await client.import_dag({})
    await client.import_dag_existing("p1", {})
    await client.link_dataset("p1", "d1", "training")
    await client.get_project_datasets("p1")
    await client.unlink_dataset("p1", "d1")
    await client.list_project_versions("p1")
    await client.get_project_version("p1", "v1")
    await client.get_latest_project_version("p1")
    await client.compare_project_versions("p1", "va", "vb")
    await client.restore_project_version("p1", "v1")
    await client.delete_project_version("p1", "v1")

    assert [route.call_count for route in routes] == [1] * len(routes)


async def test_async_bulk_delete_posts_chunks_of_100(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post("/v2/projects/bulk-delete").mock(
        return_value=httpx.Response(200, json={"deleted": ["x"], "refused": []})
    )
    out = await client.bulk_delete_projects([f"p{i}" for i in range(101)])
    assert out == {"deleted": ["x", "x"], "refused": []}
    assert route.call_count == 2


async def test_async_get_project_404_not_retried(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.get("/v2/projects/missing").mock(
        return_value=httpx.Response(404, json={"code": "not_found"}, headers=PROBLEM)
    )
    with pytest.raises(ProjectNotFoundError):
        await client.get_project("missing")
    assert route.call_count == 1


async def test_async_create_project_retries_a_blip_into_the_same_idempotency_key(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: PytestMonkeyPatch
) -> None:
    """The server deduplicates the create, so a transient failure is safe to retry."""

    async def _no_sleep(_d: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", _no_sleep)
    route = mock.post("/v2/projects").mock(
        side_effect=[httpx.Response(502, json={}), httpx.Response(201, json={"id": "p1"})]
    )
    assert await client.create_project({"title": "t"}) == {"id": "p1"}
    keys = [call.request.headers.get("Idempotency-Key") for call in route.calls]
    assert len(keys) == 2
    assert keys[0] is not None
    assert keys[0] == keys[1]


@pytest.mark.parametrize(
    ("path", "create"),
    [
        ("/v2/projects/p1/duplicate", lambda c: c.duplicate_project("p1")),
        ("/v2/projects/import-dag", lambda c: c.import_dag({})),
        ("/v2/projects/p1/import-dag", lambda c: c.import_dag_existing("p1", {})),
    ],
    ids=["duplicate", "import new", "import into"],
)
async def test_a_retried_copy_or_import_keeps_its_idempotency_key(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    monkeypatch: PytestMonkeyPatch,
    path: str,
    create: Callable[[AsyncDagnamClient], Awaitable[object]],
) -> None:
    async def _no_sleep(_d: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", _no_sleep)
    route = mock.post(path).mock(
        side_effect=[httpx.Response(502, json={}), httpx.Response(201, json={"id": "p2"})]
    )
    assert await create(client) == {"id": "p2"}
    keys = [call.request.headers.get("Idempotency-Key") for call in route.calls]
    assert len(keys) == 2
    assert keys[0] is not None
    assert keys[0] == keys[1]


async def test_async_share_links(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get("/v2/projects/p1/shares").mock(
        return_value=httpx.Response(200, json={"items": [], "next_cursor": None})
    )
    revoke = mock.delete("/v2/projects/p1/shares/s1").mock(side_effect=httpx.ConnectError("lost"))
    assert (await client.list_project_shares("p1"))["items"] == []
    with pytest.raises(APIError):
        await client.revoke_project_share("p1", "s1")
    assert revoke.call_count == 1
