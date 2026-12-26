"""How an endpoint is known to be off, and what is done with one that cannot be paused.

A pause is accepted (202) and finishes later, so nothing is reported paused until the endpoint
reads so. It is taken from ``running`` only: an endpoint on its first rollout cannot be paused and,
left alone, comes up and is billed, so wherever this library would only pause, a refused pause ends
in a delete, as the platform's own cancel does.
"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Protocol

from dagnam._core.exceptions import DagnamError, DeploymentNotFoundError, PlatformAnswerError
from dagnam._types import JsonObject

FIRST_ROLLOUT_STATUSES = frozenset({"deploying", "not_provisioned"})
NEVER_SERVED_REVISIONS = frozenset({"pending", "building", "provisioning", "failed"})
"""Revision statuses that no revision holds after serving."""
OFF_STATUSES = frozenset({"paused", "stopped", "failed"})
"""Statuses in which nothing runs."""
PAUSE_READS = 12
PAUSE_POLL = 5.0
"""A pause is read back this many times, this far apart: about a minute."""
PAUSE_UNCONFIRMED = "the platform accepted the pause but the endpoint does not read paused yet, and it may be billing"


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


class ListClient(Protocol):
    """The client method :func:`asked_endpoints` and :func:`version_endpoints` need."""

    def list_deployments(
        self,
        *,
        project_id: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        """``GET /v2/deployments``: one page, narrowed to a project and a name substring."""
        ...


def asked_endpoints(client: ListClient, name: str, project_id: str, version_id: str) -> list[str]:
    """The ids of the endpoints that are everything one create asked for.

    The version tells them from the lost create of a candidate a forced rescan retired, which
    asked under the same name.
    """
    # ponytail: one page. The name is exact within the audit's own project.
    items = client.list_deployments(project_id=project_id, search=name, limit=100).get("items")
    if not isinstance(items, list):
        raise PlatformAnswerError("the deployment list answered without its items")
    asked = {"name": name, "project_id": project_id, "model_version_id": version_id}
    return [
        str(row["id"])
        for row in items
        if isinstance(row, dict) and all(row.get(key) == value for key, value in asked.items())
    ]


def version_endpoints(client: ListClient, project_id: str, version_id: str) -> list[str]:
    """The ids of the project's endpoints that serve ``version_id``, whatever they are called now.

    For the delete of an audit and the rerun of a create: an endpoint renamed since it was made
    still bills. Every page is read, and a list that does not end is no answer.
    """
    found: list[str] = []
    cursor: str | None = None
    while True:
        page = client.list_deployments(project_id=project_id, limit=100, cursor=cursor)
        items = page.get("items")
        if not isinstance(items, list):
            raise PlatformAnswerError("the deployment list answered without its items")
        found += [
            str(row["id"])
            for row in items
            if isinstance(row, dict) and row.get("model_version_id") == version_id
        ]
        following = page.get("next_cursor")
        if following is None:
            return found
        if not isinstance(following, str) or following == cursor:
            raise PlatformAnswerError("the deployment list did not end")
        cursor = following


def pause_unconfirmed(
    client: EndpointClient,
    deployment_id: str,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    """Why an accepted pause cannot be reported done; ``None`` once the endpoint reads off.

    Raises ``DeploymentNotFoundError`` when it was deleted meanwhile: gone is not paused.
    """
    for attempt in range(PAUSE_READS):
        if attempt:
            sleep(PAUSE_POLL)
        try:
            if client.get_deployment(deployment_id).get("status") in OFF_STATUSES:
                return None
        except DeploymentNotFoundError:
            raise  # a DagnamError too, but an answer, not a failed read
        except DagnamError:
            continue
    return PAUSE_UNCONFIRMED


def delete_never_served(client: EndpointClient, deployment_id: str) -> bool:
    """Delete an endpoint that never served; ``False``, and untouched, for any other.

    Never served is a first-rollout status and a whole revision list in which every revision
    says it is not active and is in one of ``NEVER_SERVED_REVISIONS``. A list that is paged,
    empty or not of that shape proves nothing, so nothing is deleted. A promotion between the read and the delete is
    not seen: the route takes no condition.
    """
    if client.get_deployment(deployment_id).get("status") not in FIRST_ROLLOUT_STATUSES:
        return False
    page = client.get_deployment_revisions(deployment_id)
    items = page.get("items")
    if page.get("next_cursor", "") is not None or not isinstance(items, list) or not items:
        return False
    if not all(
        isinstance(item, dict)
        and item.get("is_active") is False
        and item.get("status") in NEVER_SERVED_REVISIONS
        for item in items
    ):
        return False
    client.delete_deployment(deployment_id)
    return True


__all__ = [
    "FIRST_ROLLOUT_STATUSES",
    "NEVER_SERVED_REVISIONS",
    "OFF_STATUSES",
    "PAUSE_POLL",
    "PAUSE_READS",
    "PAUSE_UNCONFIRMED",
    "EndpointClient",
    "ListClient",
    "asked_endpoints",
    "delete_never_served",
    "pause_unconfirmed",
    "version_endpoints",
]
