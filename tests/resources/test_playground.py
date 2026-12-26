"""Unit tests for dagnam.playground."""

from __future__ import annotations

from unittest.mock import MagicMock

from dagnam import playground
from dagnam._core.client import DagnamClient


def _client() -> MagicMock:
    return MagicMock(spec=DagnamClient)


def test_reads_and_delete_delegate() -> None:
    client = _client()
    playground.contract("d1", client=client)
    client.get_playground_contract.assert_called_once_with("d1")
    playground.list_sessions(deployment_id="d1", mine=True, client=client)
    client.list_playground_sessions.assert_called_once_with(
        deployment_id="d1", mine=True, limit=None, cursor=None
    )
    playground.get_session("s1", client=client)
    client.get_playground_session.assert_called_once_with("s1")
    playground.delete_session("s1", client=client)
    client.delete_playground_session.assert_called_once_with("s1")


def test_a_create_leaves_the_visibility_out_unless_named() -> None:
    client = _client()
    fields = {"title": "t", "state": {"a": 1}, "renderer_key": "chat", "contract_version": "1"}
    playground.create_session(
        "d1",
        title="t",
        state={"a": 1},
        renderer_key="chat",
        contract_version="1",
        client=client,
    )
    client.create_playground_session.assert_called_once_with({"deployment_id": "d1", **fields})
    playground.create_session(
        "d1",
        title="t",
        state={"a": 1},
        renderer_key="chat",
        contract_version="1",
        visibility="private",
        client=client,
    )
    assert client.create_playground_session.call_args.args[0]["visibility"] == "private"


def test_an_update_sends_only_what_is_named() -> None:
    client = _client()
    playground.update_session("s1", title="new", client=client)
    client.update_playground_session.assert_called_once_with("s1", {"title": "new"})
    playground.update_session("s1", state={}, visibility="staff", client=client)
    assert client.update_playground_session.call_args.args[1] == {
        "state": {},
        "visibility": "staff",
    }
