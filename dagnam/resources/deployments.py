"""Deployment management: the sync SDK surface over ``/v2/deployments``.

Deploying and keeping a container warm cost credits. A change the platform
finishes later (pause, resume, warm, delete) is returned as a
:class:`~dagnam.resources.deployment_operations.DeploymentOperation`.

The module exposes plain functions (``dagnam.deployments.pause(...)``) to match
``dagnam.inference`` and ``dagnam.stream_training``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Optional
from uuid import UUID

from dagnam._core.client import DagnamClient
from dagnam._core.resolver import resolve_client
from dagnam._core.sse import SSEEvent
from dagnam._types import JsonMapping, JsonObject
from dagnam.resources import compute as compute_choice
from dagnam.resources.deployment_operations import DeploymentOperation, accepted
from dagnam.resources.deployment_pools import (
    attach_pool,
    delete_pool,
    detach_pool,
    list_pools,
    share,
    unshare,
)
from dagnam.resources.inference import inference_stream


def _stringify_id(value: str | UUID) -> str:
    return str(value)


def _compute(
    client: DagnamClient,
    model_version_id: str,
    gpu: str | None,
    context_window: int | None,
    kv_cache: str | None,
) -> tuple[JsonObject | None, str | None]:
    """The compute member and rate of a named GPU choice; neither when the platform may pick."""
    if gpu is None:
        return None, None
    payload: JsonObject = {"model_version_id": model_version_id}
    if context_window is not None:
        payload["context_window"] = context_window
    if kv_cache is not None:
        payload["kv_cache"] = kv_cache  # a smaller cache changes what fits
    row = compute_choice.pick(client.serving_compute_options(payload), gpu)
    rate = row.get("rate_id")
    return (
        {"class": row["class"], "gpu_count": row["gpu_count"]},
        rate if isinstance(rate, str) else None,
    )


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def list(
    *,
    status: Optional[str] = None,
    platform: Optional[str] = None,
    project_id: Optional[str] = None,
    search: Optional[str] = None,
    sort_by: Optional[str] = None,
    order: Optional[str] = None,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One page of your deployments: ``{items, next_cursor, total}``.

    >>> dagnam.deployments.list(status="running")["items"]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_deployments(
        status_filter=status,
        platform=platform,
        project_id=project_id,
        search=search,
        sort_by=sort_by,
        order=order,
        limit=limit,
        cursor=cursor,
    )


def get(
    deployment_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch a single deployment record."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_deployment(_stringify_id(deployment_id))


def health(
    deployment_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return the platform-side health row for a deployment."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_deployment_health_full(_stringify_id(deployment_id))


def metrics(
    deployment_id: str,
    *,
    time_range: str = "24h",
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch aggregated deployment metrics for the given time range."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_deployment_metrics(_stringify_id(deployment_id), time_range=time_range)


def logs(
    deployment_id: str,
    *,
    level: Optional[str] = None,
    search: Optional[str] = None,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """One page of deployment logs: ``{items, next_cursor}``."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_deployment_logs(
        _stringify_id(deployment_id),
        level=level,
        search=search,
        limit=limit,
        cursor=cursor,
    )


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
    return resolved.get_deployment_revisions(
        _stringify_id(deployment_id), limit=limit, cursor=cursor
    )


def compute_options(
    model_version_id: str,
    *,
    context_window: Optional[int] = None,
    weight_form: Optional[str] = None,
    kv_cache: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """What a model version can be served on, each row priced or refused with a reason.

    ``kv_cache="fp8"`` judges the rows with the KV cache in 8-bit floating point
    (a language model only).

    >>> dagnam.deployments.compute_options("mv_123")["options"]
    """
    payload: JsonObject = {"model_version_id": model_version_id}
    if context_window is not None:
        payload["context_window"] = context_window
    if weight_form is not None:
        payload["weight_form"] = weight_form
    if kv_cache is not None:
        payload["kv_cache"] = kv_cache
    return resolve_client(client, api_key, api_url).serving_compute_options(payload)


def platforms(
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """The serving platforms and their capabilities, as one page."""
    return resolve_client(client, api_key, api_url).list_deployment_platforms()


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def deploy_model_version(
    model_version_id: str,
    *,
    name: str,
    project_id: str | UUID,
    gpu: Optional[str] = None,
    context_window: Optional[int] = None,
    warm: bool = False,
    kv_cache: Optional[str] = None,
    max_credits: Optional[int] = None,
    idempotency_key: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Deploy a model version from the registry. **This costs credits.**

    The result carries the deployment's ``api_key`` exactly once, so store it
    now, and the provision ``operation``. Serving starts asynchronously: poll
    :func:`revisions` until the newest revision reports ``is_active``.

    ``gpu`` is ``CLASS[:COUNT]`` from :func:`compute_options`; a choice that does
    not fit is refused, never replaced. Left out, the platform takes the cheapest
    that holds the model. ``kv_cache="fp8"`` keeps the KV cache in 8-bit floating
    point (a language model only, where the platform offers it). Each call is a new deployment; pass the same
    ``idempotency_key`` to make a re-run answer the first one (it also replaces
    that deployment's key). Once that deployment is deleted, the same key and
    arguments make a new, billable one.

    ``max_credits`` is the most the deployment may ever be charged: at the limit it is paused
    until the limit is raised or removed (:func:`update`) and it is resumed.

    >>> dep = dagnam.deployments.deploy_model_version(
    ...     "mv_123", name="support-bot", project_id="p_1"
    ... )
    """
    resolved = resolve_client(client, api_key, api_url)
    choice, rate_id = _compute(resolved, model_version_id, gpu, context_window, kv_cache)
    return resolved.deploy_model_version(
        model_version_id,
        name=name,
        project_id=_stringify_id(project_id),
        warm=warm,
        compute=choice,
        rate_id=rate_id,
        context_window=context_window,
        kv_cache=kv_cache,
        max_credits=max_credits,
        idempotency_key=idempotency_key,
    )


def create_revision(
    deployment_id: str,
    *,
    model_version_id: str,
    capacity_mode: str = "serverless",
    capacity_policy: Optional[JsonMapping] = None,
    region: Optional[str] = None,
    engine_override: Optional[str] = None,
    gpu: Optional[str] = None,
    context_window: Optional[int] = None,
    idle_window_seconds: Optional[int] = None,
    kv_cache: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Roll a deployment to a new model version by creating a revision.

    Returns the revision as created; the platform activates it asynchronously,
    so poll :func:`revisions` until it reports ``is_active``. Optional members
    are only sent when given: without a ``capacity_policy`` the platform keeps
    the current one (including a :func:`set_warm` pin). Nothing else is kept: left
    out, ``context_window`` is the model's trained one, ``kv_cache`` the engine's
    own and ``gpu`` the platform's pick, which can change the price; repeat what
    the current revision has to keep it. An ``idempotency_key``
    makes a re-run replay the same revision; one is minted when omitted.

    ``idle_window_seconds`` (60 to 900, a language model only) is how long an idle
    container is kept, and that time is billed; left out it is 300, whatever an
    earlier revision asked for. ``kv_cache="fp8"`` is as in :func:`deploy_model_version`.
    """
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {"model_version_id": model_version_id, "capacity_mode": capacity_mode}
    if capacity_policy is not None:
        payload["capacity_policy"] = {str(key): item for key, item in capacity_policy.items()}
    if region is not None:
        payload["region"] = region
    if engine_override is not None:
        payload["engine_override"] = engine_override
    if context_window is not None:
        payload["context_window"] = context_window
    if idle_window_seconds is not None:
        payload["idle_window_seconds"] = idle_window_seconds
    if kv_cache is not None:
        payload["kv_cache"] = kv_cache
    choice, rate_id = _compute(resolved, model_version_id, gpu, context_window, kv_cache)
    if choice is not None:
        payload["compute"] = choice
    if rate_id is not None:
        payload["rate_id"] = rate_id
    return resolved.create_deployment_revision(
        _stringify_id(deployment_id), payload, idempotency_key=idempotency_key
    )


def update(
    deployment_id: str,
    *,
    name: Optional[str] = None,
    max_credits: Optional[int] = None,
    clear_max_credits: bool = False,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Rename a deployment, or set (``max_credits``) or remove (``clear_max_credits``) its limit.

    Only what is given changes. Serving capacity is managed by the platform.
    """
    if max_credits is not None and clear_max_credits:
        raise ValueError("give max_credits or clear_max_credits, not both")
    payload: JsonObject = {}
    if name is not None:
        payload["name"] = name
    if max_credits is not None or clear_max_credits:
        payload["max_credits"] = max_credits
    if not payload:
        raise ValueError("update needs a name, max_credits or clear_max_credits")
    resolved = resolve_client(client, api_key, api_url)
    return resolved.update_deployment(_stringify_id(deployment_id), payload)


def rotate_key(
    deployment_id: str,
    *,
    revoke_previous: bool = False,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Replace a deployment's key; the result carries the new ``api_key`` exactly once.

    The previous key keeps working for 24 hours, so apps can move over. For a leaked key pass
    ``revoke_previous=True``: it, and any older one, stops working at once.

    Only one previous key is kept: a second rotation ends the one before at once. After a lost
    answer, check ``key_prefix`` before rotating again.

    >>> dagnam.deployments.rotate_key("dep_abc123", revoke_previous=True)["api_key"]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.rotate_deployment_key(
        _stringify_id(deployment_id), revoke_previous=revoke_previous
    )


def set_warm(
    deployment_id: str,
    warm: bool,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> DeploymentOperation:
    """Keep a deployment warm (``True``) or let it scale to zero when idle (``False``).

    Warm pins one GPU container, so it costs for as long as it is on. A
    deployment that serves no revision yet answers 409, and one that is not
    yours 404. The change is finished when the returned operation is.

    >>> dagnam.set_warm("dep_abc123", True).wait().result()
    """
    resolved = resolve_client(client, api_key, api_url)
    dep_id = _stringify_id(deployment_id)
    return accepted(resolved, dep_id, resolved.set_deployment_warm(dep_id, warm))


def delete(
    deployment_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> DeploymentOperation:
    """Delete a deployment. It is gone at once; the operation says when its resources are too."""
    resolved = resolve_client(client, api_key, api_url)
    dep_id = _stringify_id(deployment_id)
    return accepted(resolved, dep_id, resolved.delete_deployment(dep_id))


def pause(
    deployment_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> DeploymentOperation:
    """Pause a running deployment; ``result()`` is the paused deployment."""
    resolved = resolve_client(client, api_key, api_url)
    dep_id = _stringify_id(deployment_id)
    return accepted(resolved, dep_id, resolved.pause_deployment(dep_id))


def resume(
    deployment_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> DeploymentOperation:
    """Resume a paused deployment; ``result()`` is the resumed deployment."""
    resolved = resolve_client(client, api_key, api_url)
    dep_id = _stringify_id(deployment_id)
    return accepted(resolved, dep_id, resolved.resume_deployment(dep_id))


# ---------------------------------------------------------------------------
# Streaming predict
# ---------------------------------------------------------------------------


def predict_stream(
    deployment_id: str,
    inputs: JsonObject,
    *,
    include_heartbeats: bool = False,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> Iterator[SSEEvent]:
    """Stream a prediction from this deployment (alias of ``dagnam.inference_stream``)."""
    return inference_stream(
        deployment_id,
        inputs,
        include_heartbeats=include_heartbeats,
        client=client,
        api_key=api_key,
        api_url=api_url,
    )


__all__ = [
    "attach_pool",
    "compute_options",
    "create_revision",
    "delete",
    "delete_pool",
    "deploy_model_version",
    "detach_pool",
    "get",
    "health",
    "list",
    "list_pools",
    "logs",
    "metrics",
    "pause",
    "platforms",
    "predict_stream",
    "resume",
    "revisions",
    "rotate_key",
    "set_warm",
    "share",
    "unshare",
    "update",
]
