"""An accepted change is followed through its operation."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import DeploymentNotFoundError, LROFailedError
from dagnam._types import JsonObject
from dagnam.resources.deployment_operations import accepted


def _client(*statuses: str) -> MagicMock:
    client = MagicMock(spec=DagnamClient)
    client.get_deployment_operation.side_effect = [{"id": "o1", "status": s} for s in statuses]
    client.get_deployment.return_value = {"status": "paused", "error_message": "no gpu"}
    return client


def _envelope(kind: str) -> JsonObject:
    return {"operation": {"id": "o1", "kind": kind, "status": "pending"}, "deployment": {}}


def test_pause_returns_an_operation_that_polls_until_done() -> None:
    client = _client("running", "succeeded")
    operation = accepted(client, "d1", _envelope("stop"))
    result = operation.wait(sleep=lambda _s: None).result()
    assert result["status"] == "paused"
    assert operation.result() is result
    client.get_deployment.assert_called_once_with("d1")


def test_a_failed_operation_raises_lro_failed_with_the_reason() -> None:
    operation = accepted(_client("failed"), "d1", _envelope("start"))
    with pytest.raises(LROFailedError, match="no gpu"):
        operation.wait().result()


def test_a_failed_operation_of_an_unreadable_deployment_has_no_reason() -> None:
    client = _client("failed")
    client.get_deployment.side_effect = DeploymentNotFoundError("d1")
    with pytest.raises(LROFailedError):
        accepted(client, "d1", _envelope("start")).wait().result()


def test_delete_result_is_the_operation() -> None:
    client = _client("succeeded")
    body: JsonObject = {"id": "o1", "kind": "delete", "status": "pending"}
    assert accepted(client, "d1", body).wait().result()["id"] == "o1"
    client.get_deployment.assert_not_called()
