"""An endpoint on its first rollout cannot be paused: it is deleted, as the platform's own cancel does.

A pause is taken from ``running`` only. Left alone, an endpoint still provisioning comes up and is
billed, so wherever this library would only pause, a refused pause ends here.
"""

from __future__ import annotations

from typing import Protocol

from dagnam._types import JsonObject

FIRST_ROLLOUT_STATUSES = frozenset({"deploying", "not_provisioned"})


class EndpointClient(Protocol):
    """The client methods the rule needs."""

    def get_deployment(self, deployment_id: str) -> JsonObject:
        """``GET /v2/deployments/{id}``; raises ``DeploymentNotFoundError``."""
        ...

    def get_deployment_revisions(self, deployment_id: str) -> JsonObject:
        """``GET /v2/deployments/{id}/revisions``, newest first."""
        ...

    def delete_deployment(self, deployment_id: str) -> JsonObject | None:
        """``DELETE /v2/deployments/{id}``."""
        ...


def delete_never_served(client: EndpointClient, deployment_id: str) -> bool:
    """Delete an endpoint that never served; ``False``, and untouched, for any other.

    Never served is a first-rollout status and a whole revision list in which every revision
    says it is not active and none is ``superseded``. A list that is paged, empty or not of that
    shape proves nothing, so nothing is deleted. A promotion between the read and the delete is
    not seen: the route takes no condition.
    """
    if client.get_deployment(deployment_id).get("status") not in FIRST_ROLLOUT_STATUSES:
        return False
    page = client.get_deployment_revisions(deployment_id)
    items = page.get("items")
    if page.get("next_cursor") is not None or not isinstance(items, list) or not items:
        return False
    if not all(
        isinstance(item, dict)
        and item.get("is_active") is False
        and item.get("status") != "superseded"
        for item in items
    ):
        return False
    client.delete_deployment(deployment_id)
    return True


__all__ = ["FIRST_ROLLOUT_STATUSES", "EndpointClient", "delete_never_served"]
