"""Wire-level coverage for rollback and the pool calls of the sync client."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import requests as requests_lib

from dagnam._core.exceptions import APIError, DeploymentStateError
from dagnam._core.exceptions_platform import PriceChangedError

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

    from dagnam._core.client import DagnamClient

BASE = "https://api.test/v2/deployments"
PROBLEM = {"Content-Type": "application/problem+json"}


def test_rollback_posts_no_body_with_an_idempotency_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{BASE}/d%2F1/rollback", status_code=202, json={"id": "rev-2"})
    assert client.rollback_deployment("d/1") == {"id": "rev-2"}
    assert rmock.last_request.body is None
    assert rmock.last_request.headers["Idempotency-Key"]
    client.rollback_deployment("d/1", idempotency_key="mine")
    assert rmock.last_request.headers["Idempotency-Key"] == "mine"


def test_a_rollback_with_no_answer_names_its_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client._sleep = lambda _seconds: None
    rmock.post(f"{BASE}/d1/rollback", exc=requests_lib.ConnectionError)
    with pytest.raises(APIError, match="idempotency key mine") as lost:
        client.rollback_deployment("d1", idempotency_key="mine")
    assert "new revision may have been created" in lost.value.message


def test_a_refused_rollback_is_typed(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(
        f"{BASE}/d1/rollback",
        status_code=409,
        headers=PROBLEM,
        json={"code": "conflict", "detail": "no earlier revision served", "status": 409},
    )
    with pytest.raises(DeploymentStateError, match="no earlier revision served"):
        client.rollback_deployment("d1")


def test_a_pool_attach_sends_the_rate_only_when_given(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.put(f"{BASE}/d1/pool", status_code=202, json={"id": "pool-1"})
    client.attach_deployment_pool("d1")
    assert rmock.last_request.body is None
    client.attach_deployment_pool("d1", rate_id="r1")
    assert rmock.last_request.json() == {"rate_id": "r1"}


def test_a_changed_price_stops_a_pool_attach(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.put(
        f"{BASE}/d1/pool",
        status_code=409,
        headers=PROBLEM,
        json={
            "code": "price_changed",
            "detail": "the price moved",
            "status": 409,
            "rate_id": "r2",
            "credits_per_hour": 7,
        },
    )
    with pytest.raises(PriceChangedError) as moved:
        client.attach_deployment_pool("d1", rate_id="r1")
    assert (moved.value.rate_id, moved.value.credits_per_hour) == ("r2", 7)


def test_a_pool_detach_is_not_retried(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(
        f"{BASE}/d1/pool",
        [
            {"exc": requests_lib.ConnectionError},
            {"status_code": 409, "json": {"detail": "not in a pool"}},
        ],
    )
    with pytest.raises(APIError, match="Request failed") as lost:
        client.detach_deployment_pool("d1")
    assert rmock.call_count == 1
    assert any("may have been made" in note for note in lost.value.__notes__)
