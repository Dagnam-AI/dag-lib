"""Wire-level coverage for the sync playground client mixin."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

BASE = "https://api.test/v2/playground"


def test_the_list_sends_only_the_filters_given(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{BASE}/sessions", json={"items": [], "next_cursor": None})
    client.list_playground_sessions()
    assert rmock.last_request.qs == {}
    client.list_playground_sessions(deployment_id="d1", mine=False, limit=5, cursor="c1")
    assert rmock.last_request.qs == {
        "deployment_id": ["d1"],
        "mine": ["false"],  # the platform reads "False" as no boolean at all
        "limit": ["5"],
        "cursor": ["c1"],
    }
    client.list_playground_sessions(mine=True)
    assert rmock.last_request.qs == {"mine": ["true"]}


def test_a_session_is_read_saved_changed_and_deleted(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{BASE}/deployments/d%2F1/contract", json={"deployment_id": "d/1"})
    rmock.get(f"{BASE}/sessions/s1", json={"id": "s1"})
    rmock.post(f"{BASE}/sessions", status_code=201, json={"id": "s2"})
    rmock.patch(f"{BASE}/sessions/s1", json={"id": "s1", "title": "new"})
    rmock.delete(f"{BASE}/sessions/s1", status_code=204)

    assert client.get_playground_contract("d/1") == {"deployment_id": "d/1"}
    assert client.get_playground_session("s1") == {"id": "s1"}
    assert client.create_playground_session({"title": "t"}) == {"id": "s2"}
    assert rmock.last_request.json() == {"title": "t"}
    assert client.update_playground_session("s1", {"title": "new"})["title"] == "new"
    assert rmock.last_request.json() == {"title": "new"}
    client.delete_playground_session("s1")
    assert rmock.last_request.method == "DELETE"


def test_a_lost_delete_is_not_sent_again(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(f"{BASE}/sessions/s1", exc=requests.ConnectionError("lost"))
    with pytest.raises(APIError):
        client.delete_playground_session("s1")
    assert rmock.call_count == 1
