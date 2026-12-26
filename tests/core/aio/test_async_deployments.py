"""Async deployments client mixin."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import (
    APIError,
    DeploymentNotFoundError,
    DeploymentStateError,
    DeploymentValidationError,
)
from dagnam._core.exceptions_platform import DeploymentKeyError, PriceChangedError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

BASE = "/v2/deployments"


async def _no_sleep(_delay: float) -> None: ...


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


@pytest.mark.parametrize(
    "first",
    [httpx.Response(503, json={}), httpx.ConnectError("lost")],
    ids=["server-error", "no-connection"],
)
async def test_async_a_refusal_after_a_send_with_no_answer_keeps_the_key_that_replays_it(
    client: AsyncDagnamClient, mock: RespxMockRouter, first: httpx.Response | Exception
) -> None:
    client._async_sleep = _no_sleep
    create = mock.post(f"{BASE}/from-model-version").mock(
        side_effect=[first, httpx.Response(422, json={"detail": "refused"})]
    )
    with pytest.raises(DeploymentValidationError) as exc:
        await client.deploy_model_version("mv", name="n", project_id="p", idempotency_key="k-1")
    assert create.call_count == 2
    assert exc.value.after_unanswered is True


async def test_async_a_throttled_create_that_is_then_refused_made_nothing(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    client._async_sleep = _no_sleep
    mock.post(f"{BASE}/from-model-version").mock(
        side_effect=[
            httpx.Response(429, json={}),
            httpx.Response(422, json={"detail": "refused"}),
        ]
    )
    with pytest.raises(DeploymentValidationError) as exc:
        await client.deploy_model_version("mv", name="n", project_id="p")
    assert exc.value.after_unanswered is False


async def test_async_a_replay_without_its_body_is_read_back(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.post(f"{BASE}/from-model-version").mock(
        return_value=httpx.Response(
            202, json={"resource_id": "d1"}, headers={"Idempotency-Replayed": "true"}
        )
    )
    mock.get(f"{BASE}/d1").mock(return_value=httpx.Response(200, json={"id": "d1"}))
    mock.post(f"{BASE}/d1/rotate-key").mock(
        return_value=httpx.Response(200, json={"api_key": "dk2"})
    )
    made = await client.deploy_model_version("mv", name="n", project_id="p")
    assert made == {"id": "d1", "api_key": "dk2"}


async def test_async_a_refused_read_of_a_replayed_create_still_says_it_may_exist(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.post(f"{BASE}/from-model-version").mock(
        return_value=httpx.Response(
            202, json={"resource_id": "d1"}, headers={"Idempotency-Replayed": "true"}
        )
    )
    missing = {"Content-Type": "application/problem+json"}  # a v2 platform's missing object
    mock.get(f"{BASE}/d1").mock(return_value=httpx.Response(404, json={}, headers=missing))
    with pytest.raises(DeploymentNotFoundError) as exc:
        await client.deploy_model_version("mv", name="n", project_id="p")
    assert exc.value.after_unanswered is True


async def test_async_pools_and_kv_cache(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    create = mock.post(f"{BASE}/from-model-version").mock(
        return_value=httpx.Response(202, json={"id": "d1", "api_key": "dk"})
    )
    attach = mock.put(f"{BASE}/d1/pool").mock(return_value=httpx.Response(202, json={"id": "p1"}))
    detach = mock.delete(f"{BASE}/d1/pool").mock(return_value=httpx.Response(202))
    listed = mock.get("/v2/serving-pools").mock(
        return_value=httpx.Response(200, json={"items": [], "next_cursor": None})
    )
    deleted = mock.delete("/v2/serving-pools/p1").mock(return_value=httpx.Response(202))

    await client.deploy_model_version("mv", name="n", project_id="p", kv_cache="fp8")
    assert json.loads(create.calls[0].request.content)["kv_cache"] == "fp8"
    assert await client.attach_deployment_pool("d1") == {"id": "p1"}
    await client.detach_deployment_pool("d1")
    assert (await client.list_serving_pools())["items"] == []
    await client.delete_serving_pool("p1")
    assert all(route.called for route in (attach, detach, listed, deleted))

    mock.delete("/v2/serving-pools/p2").mock(return_value=httpx.Response(404))
    with pytest.raises(APIError):
        await client.delete_serving_pool("p2")


async def test_async_revision_with_no_answer_names_the_key(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    client._async_sleep = _no_sleep
    mock.post(f"{BASE}/d1/revisions").mock(side_effect=httpx.ConnectError("lost"))
    with pytest.raises(APIError, match="idempotency key k-1"):
        await client.create_deployment_revision(
            "d1", {"model_version_id": "mv"}, idempotency_key="k-1"
        )


async def test_async_shared_serving(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    on = mock.put(f"{BASE}/d1/shared").mock(return_value=httpx.Response(202))
    off = mock.delete(f"{BASE}/d1/shared").mock(return_value=httpx.Response(202))

    await client.set_deployment_shared(
        "d1",
        accept="shared-isolation-1",
        offer="demo-pool",
        tokens_in=11,
        tokens_out=22,
        wake_fee_credits_max=3,
    )
    assert json.loads(on.calls[0].request.content) == {
        "accept": "shared-isolation-1",
        "offer": "demo-pool",
        "tokens_in": 11,
        "tokens_out": 22,
        "wake_fee_credits_max": 3,
    }
    await client.unset_deployment_shared("d1")
    assert off.called

    missing = httpx.Response(404, headers={"Content-Type": "application/problem+json"})
    mock.delete(f"{BASE}/d2/shared").mock(return_value=missing)
    with pytest.raises(DeploymentNotFoundError):
        await client.unset_deployment_shared("d2")


@pytest.mark.parametrize(
    ("code", "raised"),
    [("price_changed", PriceChangedError), ("serving_pool", DeploymentStateError)],
)
async def test_async_refusal_after_a_lost_switch_answer_says_it_may_have_been_made(
    client: AsyncDagnamClient, mock: RespxMockRouter, code: str, raised: type[Exception]
) -> None:
    client._async_sleep = _no_sleep
    refused = httpx.Response(
        409,
        headers={"Content-Type": "application/problem+json"},
        json={"code": code, "detail": "the platform's words", "status": 409},
    )
    mock.put(f"{BASE}/d1/shared").mock(side_effect=[httpx.ConnectError("lost"), refused])
    with pytest.raises(raised) as said:
        await client.set_deployment_shared(
            "d1", accept="v", offer="o", tokens_in=1, tokens_out=2, wake_fee_credits_max=3
        )
    assert "The switch may have been made." in " ".join(said.value.__notes__)


async def test_async_switch_back_is_sent_once_and_says_it_may_have_been_made(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    client._async_sleep = _no_sleep
    route = mock.delete(f"{BASE}/d1/shared").mock(side_effect=httpx.ConnectError("lost"))
    with pytest.raises(APIError) as said:
        await client.unset_deployment_shared("d1")
    assert route.call_count == 1
    assert "The switch may have been made." in " ".join(said.value.__notes__)


async def test_async_refused_switch_back_carries_no_note(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    missing = httpx.Response(404, headers={"Content-Type": "application/problem+json"})
    mock.delete(f"{BASE}/d1/shared").mock(return_value=missing)
    with pytest.raises(DeploymentNotFoundError) as said:
        await client.unset_deployment_shared("d1")
    assert not getattr(said.value, "__notes__", ())


async def test_async_a_create_names_the_credit_cap_only_when_given(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    created = {"id": "dep-1", "api_key": "dk", "secret_redacted": False}
    create = mock.post(f"{BASE}/from-model-version").mock(
        return_value=httpx.Response(201, json=created)
    )
    await client.deploy_model_version("mv", name="n", project_id="p")
    await client.deploy_model_version("mv", name="n", project_id="p", max_credits=500)
    bodies = [json.loads(c.request.content) for c in create.calls]
    assert "max_credits" not in bodies[0]
    assert bodies[1]["max_credits"] == 500


async def test_async_rotation_sends_a_body_only_to_end_the_old_key(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    rotate = mock.post(f"{BASE}/d1/rotate-key").mock(return_value=httpx.Response(200, json={}))
    await client.rotate_deployment_key("d1")
    await client.rotate_deployment_key("d1", revoke_previous=True)
    assert rotate.calls[0].request.content == b""
    assert json.loads(rotate.calls[1].request.content) == {"revoke_previous": True}


async def test_async_unanswered_rotation_says_the_key_may_have_been_replaced(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    client._async_sleep = _no_sleep
    route = mock.post(f"{BASE}/d1/rotate-key").mock(side_effect=httpx.ConnectError("lost"))
    with pytest.raises(APIError) as said:
        await client.rotate_deployment_key("d1")
    assert route.call_count == 1
    assert "The key may already have been replaced" in " ".join(said.value.__notes__)
