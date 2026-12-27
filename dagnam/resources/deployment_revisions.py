"""A deployment's revisions: what it has served, and going back.

``dagnam.deployments`` offers these under the same names.
"""

from __future__ import annotations

from typing import Optional

from dagnam._core.client import DagnamClient
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject


def revisions(
    deployment_id: str,
    *,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One page of revisions, newest first; each names what it serves in ``capabilities``."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_deployment_revisions(str(deployment_id), limit=limit, cursor=cursor)


def rollback(
    deployment_id: str,
    *,
    idempotency_key: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Go back to the version that served before. **This costs credits.**

    The platform makes a new revision of the earlier version and answers it; it serves once
    activated, always in a container of the deployment's own, also for a pooled deployment.
    A :class:`~dagnam.DeploymentStateError` says why there is nothing to go back to.

    >>> dagnam.deployments.rollback("dep_abc123")
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.rollback_deployment(str(deployment_id), idempotency_key=idempotency_key)
