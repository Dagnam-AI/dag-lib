"""Async deployments client mixin."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import APIError, DeploymentNotFoundError
from dagnam._core.exceptions_platform import DeploymentKeyError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

BASE = "/v2/deployments"


async def test_async_deployments_full_surface(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    ok = httpx.Response(200, json={})
    routes = [
        mock.get(BASE),
        mock.get(f"{BASE}/d1"),
        mock.patch(f"{BASE}/d1"),
        mock.delete(f"{BASE}/d1"),
        mock.post(f"{BASE}/d1/rotate-key"),
        mock.post(f"{BASE}/d1/pause"),
        mock.post(f"{BASE}/d1/resume"),
        mock.patch(f"{BASE}/d1/capacity"),
        mock.get(f"{BASE}/d1/operations/o1"),
        mock.get(f"{BASE}/d1/metrics"),
        mock.get(f"{BASE}/d1/logs"),
        mock.get(f"{BASE}/d1/revisions"),
        mock.post(f"{BASE}/d1/revisions"),
        mock.get(f"{BASE}/d1/health"),
        mock.post(f"{BASE}/compute-options"),
        mock.get("/v2/deployment-platforms"),
    ]
    for route in routes:
        route.mock(return_value=ok)

    await client.list_deployments(status_filter="running")
    await client.get_deployment("d1")
    await client.update_deployment("d1", {"name": "n"})
    await client.delete_deployment("d1")
    await client.rotate_deployment_key("d1")
    await client.pause_deployment("d1")
    await client.resume_deployment("d1")
    await client.set_deployment_warm("d1", False)
    await client.get_deployment_operation("d1", "o1")
    await client.get_deployment_metrics("d1")
    await client.get_deployment_logs("d1", level="error", limit=2)
    await client.get_deployment_revisions("d1")
    await client.create_deployment_revision("d1", {"model_version_id": "mv"})
    await client.get_deployment_health_full("d1")
    await client.serving_compute_options({"model_version_id": "mv"})
    await client.list_deployment_platforms()

    assert all(route.called for route in routes)


async def test_async_create_rotates_a_replayed_key(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    create = mock.post(f"{BASE}/from-model-version").mock(
        return_value=httpx.Response(
            202,
            json={"id": "d1", "api_key": None, "secret_redacted": True},
        )
    )
    mock.post(f"{BASE}/d1/rotate-key").mock(
        return_value=httpx.Response(200, json={"api_key": "dk2"})
    )
    made = await client.deploy_model_version("mv", name="n", project_id="p")
    assert made["api_key"] == "dk2"
    assert json.loads(create.calls[0].request.content)["project_id"] == "p"
    assert create.calls[0].request.headers["Idempotency-Key"]


async def test_async_resume_is_never_sent_twice(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{BASE}/d1/resume").mock(side_effect=httpx.ConnectError("lost"))
    with pytest.raises(APIError):
        await client.resume_deployment("d1")
    assert route.call_count == 1


async def test_async_get_deployment_404(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(f"{BASE}/missing").mock(
        return_value=httpx.Response(404, headers={"Content-Type": "application/problem+json"})
    )
    with pytest.raises(DeploymentNotFoundError):
        await client.get_deployment("missing")


async def test_async_a_rotation_that_fails_names_the_deployment_that_exists(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    replay = {"id": "d1", "api_key": None, "secret_redacted": True}
    mock.post(f"{BASE}/from-model-version").mock(return_value=httpx.Response(202, json=replay))
    mock.post(f"{BASE}/d1/rotate-key").mock(return_value=httpx.Response(503, json={}))
    with pytest.raises(DeploymentKeyError) as exc:
        await client.deploy_model_version("mv", name="n", project_id="p")
    assert exc.value.deployment_id == "d1"


async def test_async_a_create_with_no_answer_names_the_key_that_replays_it(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.post(f"{BASE}/from-model-version").mock(side_effect=httpx.ConnectError("lost"))
    with pytest.raises(APIError, match="idempotency key k-1"):
        await client.deploy_model_version("mv", name="n", project_id="p", idempotency_key="k-1")


async def test_async_a_delete_with_no_answer_is_not_sent_again(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.delete(f"{BASE}/d1").mock(side_effect=httpx.ConnectError("lost"))
    with pytest.raises(APIError):
        await client.delete_deployment("d1")
    assert route.call_count == 1
