"""Unit tests for dagnam.deployments."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from dagnam import deployments
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions_platform import ComputeNotSelectableError
from dagnam.resources.deployment_operations import DeploymentOperation

ROW = {"class": "gpu-a", "gpu_count": 1, "selectable": True, "rate_id": "r1"}


def _client() -> MagicMock:
    client = MagicMock(spec=DagnamClient)
    client.serving_compute_options.return_value = {"options": [ROW], "default": None}
    return client


def test_reads_delegate() -> None:
    client = _client()
    deployments.list(status="running", limit=5, client=client)
    client.list_deployments.assert_called_once_with(
        status_filter="running",
        platform=None,
        project_id=None,
        search=None,
        sort_by=None,
        order=None,
        limit=5,
        cursor=None,
    )
    deployments.logs("d1", cursor="c", client=client)
    client.get_deployment_logs.assert_called_once_with(
        "d1", level=None, search=None, limit=None, cursor="c"
    )
    deployments.revisions("d1", limit=1, client=client)
    client.get_deployment_revisions.assert_called_once_with("d1", limit=1, cursor=None)
    deployments.platforms(client=client)
    client.list_deployment_platforms.assert_called_once_with()


def test_compute_options_send_only_what_was_given() -> None:
    client = _client()
    deployments.compute_options("mv", context_window=4096, client=client)
    client.serving_compute_options.assert_called_once_with(
        {"model_version_id": "mv", "context_window": 4096}
    )


def test_create_sends_the_choice_and_rate() -> None:
    client = _client()
    deployments.deploy_model_version("mv", name="n", project_id="p", gpu="gpu-a", client=client)
    kwargs = client.deploy_model_version.call_args.kwargs
    assert kwargs["compute"] == {"class": "gpu-a", "gpu_count": 1}
    assert kwargs["rate_id"] == "r1"


def test_create_without_a_choice_reads_no_options() -> None:
    client = _client()
    deployments.deploy_model_version("mv", name="n", project_id="p", client=client)
    client.serving_compute_options.assert_not_called()
    assert client.deploy_model_version.call_args.kwargs["compute"] is None


def test_a_choice_that_does_not_fit_creates_nothing() -> None:
    client = _client()
    client.serving_compute_options.return_value = {
        "options": [{**ROW, "selectable": False, "reason": "too small"}]
    }
    with pytest.raises(ComputeNotSelectableError):
        deployments.deploy_model_version("mv", name="n", project_id="p", gpu="gpu-a", client=client)
    client.deploy_model_version.assert_not_called()


def test_create_revision_sends_only_what_was_given() -> None:
    client = _client()
    deployments.create_revision("d1", model_version_id="mv", client=client, idempotency_key="k")
    client.create_deployment_revision.assert_called_once_with(
        "d1", {"model_version_id": "mv", "capacity_mode": "serverless"}, idempotency_key="k"
    )


@pytest.mark.parametrize(
    ("call", "method"),
    [
        (lambda c: deployments.pause("d1", client=c), "pause_deployment"),
        (lambda c: deployments.resume("d1", client=c), "resume_deployment"),
        (lambda c: deployments.delete("d1", client=c), "delete_deployment"),
        (lambda c: deployments.set_warm("d1", True, client=c), "set_deployment_warm"),
    ],
    ids=["pause", "resume", "delete", "warm"],
)
def test_a_lifecycle_call_asks_once_and_returns_the_operation(call, method) -> None:
    client = _client()
    getattr(client, method).return_value = {"operation": {"id": "o1", "kind": "stop"}}
    assert isinstance(call(client), DeploymentOperation)
    assert getattr(client, method).call_count == 1


def test_validate_and_stream_events_are_gone() -> None:
    assert not hasattr(deployments, "validate")
    assert not hasattr(deployments, "stream_events")
    assert not hasattr(deployments, "create")


def test_the_kv_cache_judges_the_rows_and_is_sent_with_the_create() -> None:
    client = _client()
    deployments.compute_options("mv", kv_cache="fp8", client=client)
    client.serving_compute_options.assert_called_with({"model_version_id": "mv", "kv_cache": "fp8"})
    deployments.deploy_model_version(
        "mv", name="n", project_id="p", gpu="gpu-a", kv_cache="fp8", client=client
    )
    client.serving_compute_options.assert_called_with({"model_version_id": "mv", "kv_cache": "fp8"})
    assert client.deploy_model_version.call_args.kwargs["kv_cache"] == "fp8"


def test_a_revision_sends_the_idle_window_and_kv_cache_only_when_named() -> None:
    client = _client()
    deployments.create_revision(
        "d",
        model_version_id="mv",
        gpu="gpu-a",
        idle_window_seconds=600,
        kv_cache="fp8",
        client=client,
    )
    payload = client.create_deployment_revision.call_args.args[1]
    assert payload["idle_window_seconds"] == 600
    assert payload["kv_cache"] == "fp8"
    client.serving_compute_options.assert_called_once_with(
        {"model_version_id": "mv", "kv_cache": "fp8"}
    )
    deployments.create_revision("d", model_version_id="mv", client=client)
    assert client.create_deployment_revision.call_args.args[1] == {
        "model_version_id": "mv",
        "capacity_mode": "serverless",
    }


def test_rollback_delegates() -> None:
    client = _client()
    deployments.rollback("d1", idempotency_key="k", client=client)
    client.rollback_deployment.assert_called_once_with("d1", idempotency_key="k")


def test_create_revision_sends_replaces_when_the_caller_read_one() -> None:
    client = _client()
    deployments.create_revision("d1", model_version_id="mv", client=client)
    assert "replaces" not in client.create_deployment_revision.call_args.args[1]
    deployments.create_revision("d1", model_version_id="mv", replaces="rev-1", client=client)
    assert client.create_deployment_revision.call_args.args[1]["replaces"] == "rev-1"


def test_a_create_passes_the_credit_cap() -> None:
    client = _client()
    deployments.deploy_model_version("mv", name="n", project_id="p", client=client)
    assert client.deploy_model_version.call_args.kwargs["max_credits"] is None
    deployments.deploy_model_version("mv", name="n", project_id="p", max_credits=9, client=client)
    assert client.deploy_model_version.call_args.kwargs["max_credits"] == 9


@pytest.mark.parametrize(
    ("given", "body"),
    [
        ({"name": "n"}, {"name": "n"}),
        ({"max_credits": 9}, {"max_credits": 9}),
        ({"clear_max_credits": True}, {"max_credits": None}),
        ({"name": "n", "max_credits": 9}, {"name": "n", "max_credits": 9}),
    ],
)
def test_update_sends_only_what_was_given(given: dict[str, Any], body: dict[str, object]) -> None:
    client = _client()
    deployments.update("d1", **given, client=client)
    client.update_deployment.assert_called_once_with("d1", body)


@pytest.mark.parametrize("given", [{}, {"max_credits": 9, "clear_max_credits": True}])
def test_update_refuses_nothing_to_change_and_a_cap_both_ways(given: dict[str, Any]) -> None:
    client = _client()
    with pytest.raises(ValueError, match=r"name|max_credits"):
        deployments.update("d1", **given, client=client)
    client.update_deployment.assert_not_called()


def test_rotate_key_keeps_the_old_key_unless_told_to_end_it() -> None:
    client = _client()
    deployments.rotate_key("d1", client=client)
    client.rotate_deployment_key.assert_called_with("d1", revoke_previous=False)
    deployments.rotate_key("d1", revoke_previous=True, client=client)
    client.rotate_deployment_key.assert_called_with("d1", revoke_previous=True)
