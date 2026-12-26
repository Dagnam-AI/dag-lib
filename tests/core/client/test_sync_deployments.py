"""Wire-level coverage for the sync deployments client."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import requests as requests_lib

from dagnam._core._resume import IN_PROGRESS_TEXT
from dagnam._core.client import DagnamClient
from dagnam._core.client.deployment_notes import create_may_stand
from dagnam._core.client.deployments import key_was_redacted
from dagnam._core.exceptions import (
    APIError,
    DeploymentNotFoundError,
    DeploymentStateError,
    DeploymentValidationError,
    InsufficientCreditsError,
    QuotaExceededError,
)
from dagnam._core.exceptions_platform import DeploymentKeyError, PriceChangedError
from dagnam._types import JsonObject

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
BASE = f"{API}/v2/deployments"
PROBLEM = {"Content-Type": "application/problem+json"}
CREATED = {"id": "dep-1", "api_key": "dk", "secret_redacted": False, "operation": {"id": "op-1"}}


def _problem(rmock: RequestsMocker, method: str, url: str, status: int, code: str) -> None:
    getattr(rmock, method.lower())(
        url,
        status_code=status,
        headers=PROBLEM,
        json={"code": code, "detail": "the platform's words", "status": status},
    )


def test_list_sends_only_the_filters_given(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(BASE, json={"items": [], "next_cursor": None, "total": 0})
    client.list_deployments(status_filter="running", limit=5, cursor="c1")
    assert rmock.last_request.qs == {"status": ["running"], "limit": ["5"], "cursor": ["c1"]}


@pytest.mark.parametrize(
    ("call", "method", "path"),
    [
        (lambda c: c.get_deployment("d/1"), "GET", "/d%2F1"),
        (lambda c: c.rotate_deployment_key("d1"), "POST", "/d1/rotate-key"),
        (lambda c: c.delete_deployment("d1"), "DELETE", "/d1"),
        (lambda c: c.pause_deployment("d1"), "POST", "/d1/pause"),
        (lambda c: c.resume_deployment("d1"), "POST", "/d1/resume"),
        (lambda c: c.get_deployment_operation("d1", "o1"), "GET", "/d1/operations/o1"),
        (lambda c: c.get_deployment_health_full("d1"), "GET", "/d1/health"),
        (lambda c: c.get_deployment_metrics("d1"), "GET", "/d1/metrics"),
        (lambda c: c.get_deployment_logs("d1"), "GET", "/d1/logs"),
        (lambda c: c.get_deployment_revisions("d1"), "GET", "/d1/revisions"),
    ],
    ids=[
        "get",
        "rotate",
        "delete",
        "pause",
        "resume",
        "operation",
        "health",
        "metrics",
        "logs",
        "revisions",
    ],
)
def test_each_route(client: DagnamClient, rmock: RequestsMocker, call, method, path) -> None:
    getattr(rmock, method.lower())(f"{BASE}{path}", json={})
    call(client)
    assert rmock.last_request.method == method
    assert rmock.last_request.headers["Authorization"] == "Bearer k"


def test_update_is_a_patch_of_what_is_named(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.patch(f"{BASE}/d1", json={})
    client.update_deployment("d1", {"name": "n"})
    assert rmock.last_request.json() == {"name": "n"}


def test_warm_patches_the_capacity(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.patch(f"{BASE}/d1/capacity", json={})
    client.set_deployment_warm("d1", True)
    assert rmock.last_request.json() == {"warm": True}


def test_platforms_is_a_page(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/deployment-platforms", json={"items": [], "next_cursor": None})
    assert client.list_deployment_platforms()["items"] == []


def test_compute_options_are_posted(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{BASE}/compute-options", json={"options": []})
    client.serving_compute_options({"model_version_id": "mv"})
    assert rmock.last_request.json() == {"model_version_id": "mv"}


def test_create_sends_the_choice_and_rate(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{BASE}/from-model-version", json=CREATED)
    client.deploy_model_version(
        "mv",
        name="n",
        project_id="p",
        warm=True,
        compute={"class": "gpu-a", "gpu_count": 1},
        rate_id="r1",
        context_window=4096,
    )
    assert rmock.last_request.json() == {
        "model_version_id": "mv",
        "name": "n",
        "project_id": "p",
        "warm": True,
        "compute": {"class": "gpu-a", "gpu_count": 1},
        "rate_id": "r1",
        "context_window": 4096,
    }
    assert rmock.last_request.headers["Idempotency-Key"]


def test_a_retried_create_keeps_its_key_and_rotates_the_redacted_one(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client._sleep = lambda _s: None
    replay = {**CREATED, "api_key": None, "secret_redacted": True}
    rmock.post(
        f"{BASE}/from-model-version",
        [
            {"exc": requests_lib.ConnectionError("lost")},
            {"json": replay},  # the platform marks a replay in the body alone
        ],
    )
    rmock.post(f"{BASE}/dep-1/rotate-key", json={"key_prefix": "dk", "api_key": "dk2"})

    made = client.deploy_model_version("mv", name="n", project_id="p")

    keys = [r.headers["Idempotency-Key"] for r in rmock.request_history[:2]]
    assert keys[0] == keys[1]
    assert made["api_key"] == "dk2"


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_pause_and_resume_are_never_sent_twice(
    client: DagnamClient, rmock: RequestsMocker, action: str
) -> None:
    rmock.post(f"{BASE}/d1/{action}", exc=requests_lib.ConnectionError("lost"))
    with pytest.raises(APIError):
        getattr(client, f"{action}_deployment")("d1")
    assert rmock.call_count == 1


def test_warming_is_never_sent_twice(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.patch(f"{BASE}/d1/capacity", exc=requests_lib.ConnectionError("lost"))
    with pytest.raises(APIError):
        client.set_deployment_warm("d1", True)
    assert rmock.call_count == 1


def test_a_revision_retries_under_one_key(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.post(
        f"{BASE}/d1/revisions", [{"exc": requests_lib.ConnectionError("lost")}, {"json": {}}]
    )
    client.create_deployment_revision("d1", {"model_version_id": "mv"})
    assert len({r.headers["Idempotency-Key"] for r in rmock.request_history}) == 1
    assert rmock.call_count == 2


def test_a_missing_deployment_is_typed(client: DagnamClient, rmock: RequestsMocker) -> None:
    _problem(rmock, "GET", f"{BASE}/d1", 404, "not_found")
    with pytest.raises(DeploymentNotFoundError):
        client.get_deployment("d1")


def test_a_deployment_limit_is_a_quota_error_with_the_platforms_words(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    _problem(rmock, "POST", f"{BASE}/from-model-version", 409, "deployment_limit_reached")
    with pytest.raises(QuotaExceededError, match="the platform's words"):
        client.deploy_model_version("mv", name="n", project_id="p")


def test_an_illegal_transition_is_a_state_error(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    _problem(rmock, "POST", f"{BASE}/d1/pause", 409, "invalid_transition")
    with pytest.raises(DeploymentStateError):
        client.pause_deployment("d1")


def test_a_validation_refusal_is_typed(client: DagnamClient, rmock: RequestsMocker) -> None:
    _problem(rmock, "PATCH", f"{BASE}/d1", 422, "validation_failed")
    with pytest.raises(DeploymentValidationError):
        client.update_deployment("d1", {"name": ""})


def test_a_rotation_that_fails_names_the_deployment_that_exists(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    replay = {**CREATED, "api_key": None, "secret_redacted": True}
    rmock.post(f"{BASE}/from-model-version", json=replay)
    rmock.post(f"{BASE}/dep-1/rotate-key", status_code=503, json={})
    with pytest.raises(DeploymentKeyError) as exc:
        client.deploy_model_version("mv", name="n", project_id="p")
    assert exc.value.deployment_id == "dep-1"
    assert "dep-1" in str(exc.value)


def test_a_create_with_no_answer_names_the_key_that_replays_it(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client._sleep = lambda _s: None
    rmock.post(f"{BASE}/from-model-version", exc=requests_lib.ConnectionError("lost"))
    with pytest.raises(APIError) as exc:
        client.deploy_model_version("mv", name="n", project_id="p", idempotency_key="k-1")
    assert "idempotency key k-1" in str(exc.value)


def test_a_delete_with_no_answer_is_not_sent_again(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.delete(f"{BASE}/d1", exc=requests_lib.ConnectionError("lost"))
    with pytest.raises(APIError):
        client.delete_deployment("d1")
    assert rmock.call_count == 1


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.deploy_model_version("mv", name="n", project_id="p"),
        lambda c: c.pause_deployment("d1"),
    ],
    ids=["create", "pause"],
)
def test_a_deployment_post_follows_no_redirect(
    client: DagnamClient, rmock: RequestsMocker, call: Callable[[DagnamClient], Any]
) -> None:
    moved = {"status_code": 307, "headers": {"Location": f"{API}/elsewhere"}, "json": {}}
    rmock.post(f"{BASE}/from-model-version", **moved)
    rmock.post(f"{BASE}/d1/pause", **moved)
    rmock.post(f"{API}/elsewhere", json=CREATED)
    with pytest.raises(APIError):
        call(client)
    assert rmock.call_count == 1


@pytest.mark.parametrize(
    ("created", "replayed", "redacted"),
    [
        ({"api_key": None, "secret_redacted": True}, None, True),
        ({"api_key": None}, "true", True),
        ({"api_key": None, "secret_redacted": False}, None, False),
        ({"api_key": "dk", "secret_redacted": True}, "true", False),
    ],
    ids=["body-alone", "header-alone", "neither", "key-present"],
)
def test_a_key_is_redacted_when_either_mark_says_so_and_no_key_came(
    created: JsonObject, replayed: str | None, redacted: bool
) -> None:
    assert key_was_redacted(created, replayed) is redacted


@pytest.mark.parametrize(
    ("error", "may"),
    [
        (APIError(0, "no answer"), True),
        (APIError(502, "bad gateway"), True),
        (APIError(409, "busy", code="idempotency_in_progress"), True),
        (APIError(409, IN_PROGRESS_TEXT), True),
        (APIError(409, "taken", code="name_taken"), False),
        (APIError(422, "refused"), False),
    ],
)
def test_only_a_refusal_says_no_deployment_was_made(error: APIError, may: bool) -> None:
    assert create_may_stand(error) is may


def test_a_refusal_after_a_send_with_no_answer_leaves_open_that_it_was_made() -> None:
    error = APIError(403, "refused")
    error.after_unanswered = True
    assert create_may_stand(error) is True


def test_a_create_asks_for_the_kv_cache_only_when_named(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{BASE}/from-model-version", json=CREATED)
    client.deploy_model_version("mv", name="n", project_id="p", kv_cache="fp8")
    assert rmock.last_request.json()["kv_cache"] == "fp8"
    client.deploy_model_version("mv", name="n", project_id="p")
    assert "kv_cache" not in rmock.last_request.json()


def test_pool_attach_list_detach_and_delete(client: DagnamClient, rmock: RequestsMocker) -> None:
    pools = f"{API}/v2/serving-pools"
    rmock.put(f"{BASE}/d1/pool", status_code=202, json={"id": "pool-1", "status": "starting"})
    rmock.get(pools, json={"items": [{"id": "pool-1"}], "next_cursor": None})
    rmock.delete(f"{BASE}/d1/pool", status_code=202)
    rmock.delete(f"{pools}/pool%2F1", status_code=202)

    assert client.attach_deployment_pool("d1")["id"] == "pool-1"
    assert rmock.last_request.body is None
    assert client.list_serving_pools()["items"] == [{"id": "pool-1"}]
    client.detach_deployment_pool("d1")
    client.delete_serving_pool("pool/1")
    assert [request.method for request in rmock.request_history] == [
        "PUT",
        "GET",
        "DELETE",
        "DELETE",
    ]


def test_pool_refusals_are_typed(client: DagnamClient, rmock: RequestsMocker) -> None:
    _problem(rmock, "PUT", f"{BASE}/d1/pool", 409, "serving_pool")
    _problem(rmock, "DELETE", f"{BASE}/d1/pool", 404, "not_found")
    _problem(rmock, "DELETE", f"{API}/v2/serving-pools/p1", 409, "serving_pool")

    with pytest.raises(DeploymentStateError) as refused:
        client.attach_deployment_pool("d1")
    assert refused.value.reason == "serving_pool"
    with pytest.raises(DeploymentNotFoundError):
        client.detach_deployment_pool("d1")
    with pytest.raises(APIError) as held:  # a pool is not a deployment: its refusal keeps the words
        client.delete_serving_pool("p1")
    assert held.value.status_code == 409


def test_a_revision_with_no_answer_names_the_key_that_replays_it(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client._sleep = lambda _s: None
    rmock.post(f"{BASE}/d1/revisions", exc=requests_lib.ConnectionError("lost"))
    with pytest.raises(APIError) as minted:
        client.create_deployment_revision("d1", {"model_version_id": "mv"})
    key = rmock.last_request.headers["Idempotency-Key"]
    assert f"idempotency key {key}" in str(minted.value)
    assert "revision may have been created" in str(minted.value)
    with pytest.raises(APIError, match="idempotency key k-1"):
        client.create_deployment_revision("d1", {"model_version_id": "mv"}, idempotency_key="k-1")


def test_a_refused_revision_names_no_key(client: DagnamClient, rmock: RequestsMocker) -> None:
    _problem(rmock, "POST", f"{BASE}/d1/revisions", 403, "insufficient_scope")
    with pytest.raises(APIError) as refused:
        client.create_deployment_revision("d1", {"model_version_id": "mv"}, idempotency_key="k-1")
    assert "k-1" not in str(refused.value)


SHARED_TERMS: JsonObject = {
    "accept": "shared-isolation-1",
    "offer": "demo-pool",
    "tokens_in": 11,
    "tokens_out": 22,
    "wake_fee_credits_max": 3,
}


def _share(client: DagnamClient) -> None:
    client.set_deployment_shared(
        "d/1",
        accept="shared-isolation-1",
        offer="demo-pool",
        tokens_in=11,
        tokens_out=22,
        wake_fee_credits_max=3,
    )


def test_shared_serving_is_switched_on_with_the_accepted_terms_and_off(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.put(f"{BASE}/d%2F1/shared", status_code=202)
    rmock.delete(f"{BASE}/d1/shared", status_code=202)

    _share(client)
    assert rmock.last_request.json() == SHARED_TERMS
    client.unset_deployment_shared("d1")
    assert rmock.last_request.method == "DELETE"


def test_a_moved_token_price_names_the_terms_in_force(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.put(
        f"{BASE}/d%2F1/shared",
        status_code=409,
        headers=PROBLEM,
        json={
            "code": "price_changed",
            "detail": "The price changed since you looked. Look again and confirm.",
            "status": 409,
            "offer": "demo-pool",
            "tokens_in": 12,
            "tokens_out": 23,
            "wake_fee_credits_max": 4,
        },
    )
    with pytest.raises(PriceChangedError) as moved:
        _share(client)
    found = moved.value
    assert (found.offer, found.tokens_in, found.tokens_out, found.wake_fee_credits_max) == (
        "demo-pool",
        12,
        23,
        4,
    )


@pytest.mark.parametrize(
    ("status", "code", "raised"),
    [
        (402, "insufficient_credits", InsufficientCreditsError),
        (409, "serving_pool", DeploymentStateError),
        (422, "invalid_request", DeploymentValidationError),
        (404, "not_found", DeploymentNotFoundError),
    ],
)
def test_a_refused_switch_is_typed_and_keeps_the_platforms_words(
    client: DagnamClient, rmock: RequestsMocker, status: int, code: str, raised: type[Exception]
) -> None:
    _problem(rmock, "PUT", f"{BASE}/d%2F1/shared", status, code)
    _problem(rmock, "DELETE", f"{BASE}/d1/shared", status, code)
    with pytest.raises(raised) as put:
        _share(client)
    with pytest.raises(raised):
        client.unset_deployment_shared("d1")
    if raised is not DeploymentNotFoundError:
        assert "the platform's words" in str(put.value)


_SWITCHED = "The switch may have been made."


def _noted(error: BaseException) -> bool:
    note = " ".join(getattr(error, "__notes__", ()))
    named = ("serving_mode", "serving_switching", "serving_leaving", "dagnam deployments get d")
    return _SWITCHED in note and all(word in note for word in named)


def _problem_answer(status: int, code: str) -> dict[str, object]:
    body = {"code": code, "detail": "the platform's words", "status": status}
    return {"status_code": status, "headers": PROBLEM, "json": body}


@pytest.mark.parametrize(
    ("code", "raised"),
    [("price_changed", PriceChangedError), ("serving_pool", DeploymentStateError)],
)
def test_a_refusal_after_a_lost_answer_says_the_switch_may_have_been_made(
    client: DagnamClient, rmock: RequestsMocker, code: str, raised: type[Exception]
) -> None:
    client._sleep = lambda _s: None
    lost = {"exc": requests_lib.ConnectionError("lost")}
    rmock.put(f"{BASE}/d%2F1/shared", [lost, _problem_answer(409, code)])
    with pytest.raises(raised) as said:
        _share(client)
    assert _noted(said.value)


@pytest.mark.parametrize("switch", ["share", "unshare"])
def test_a_switch_with_no_answer_says_it_may_have_been_made(
    client: DagnamClient, rmock: RequestsMocker, switch: str
) -> None:
    client._sleep = lambda _s: None
    rmock.put(f"{BASE}/d%2F1/shared", exc=requests_lib.ConnectionError("lost"))
    rmock.delete(f"{BASE}/d1/shared", exc=requests_lib.ConnectionError("lost"))
    with pytest.raises(APIError) as said:
        _share(client) if switch == "share" else client.unset_deployment_shared("d1")
    assert _noted(said.value)


def test_switching_back_is_sent_once(client: DagnamClient, rmock: RequestsMocker) -> None:
    """A second send would answer "not on shared serving" for a switch that worked."""
    client._sleep = lambda _s: None
    lost = {"exc": requests_lib.ConnectionError("lost")}
    rmock.delete(f"{BASE}/d1/shared", [lost, _problem_answer(409, "serving_pool")])
    with pytest.raises(APIError):
        client.unset_deployment_shared("d1")
    assert rmock.call_count == 1


def test_a_refused_switch_carries_no_note(client: DagnamClient, rmock: RequestsMocker) -> None:
    _problem(rmock, "PUT", f"{BASE}/d%2F1/shared", 409, "serving_pool")
    with pytest.raises(DeploymentStateError) as said:
        _share(client)
    assert not getattr(said.value, "__notes__", ())
