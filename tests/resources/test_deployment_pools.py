"""Serving pools and shared serving on ``dagnam.deployments``."""

from __future__ import annotations

from unittest.mock import MagicMock

from dagnam import deployments
from dagnam._core.client import DagnamClient


def test_pool_calls_delegate() -> None:
    client = MagicMock(spec=DagnamClient)
    deployments.attach_pool("d1", client=client)
    client.attach_deployment_pool.assert_called_once_with("d1", rate_id=None)
    deployments.detach_pool("d1", client=client)
    client.detach_deployment_pool.assert_called_once_with("d1")
    deployments.list_pools(client=client)
    client.list_serving_pools.assert_called_once_with()
    deployments.delete_pool("p1", client=client)
    client.delete_serving_pool.assert_called_once_with("p1")


def test_share_sends_exactly_the_terms_the_caller_accepted() -> None:
    client = MagicMock(spec=DagnamClient)
    deployments.share(
        "d1",
        accept="shared-isolation-1",
        offer="demo-pool",
        tokens_in=11,
        tokens_out=22,
        wake_fee_credits_max=3,
        client=client,
    )
    client.set_deployment_shared.assert_called_once_with(
        "d1",
        accept="shared-isolation-1",
        offer="demo-pool",
        tokens_in=11,
        tokens_out=22,
        wake_fee_credits_max=3,
    )
    deployments.unshare("d1", client=client)
    client.unset_deployment_shared.assert_called_once_with("d1")
    client.serving_compute_options.assert_not_called()  # never accepted on the caller's behalf


def test_a_pool_attach_passes_the_rate_the_caller_was_shown() -> None:
    client = MagicMock(spec=DagnamClient)
    deployments.attach_pool("d1", rate_id="r1", client=client)
    client.attach_deployment_pool.assert_called_once_with("d1", rate_id="r1")
