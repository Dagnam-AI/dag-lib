"""Continuing a run as a new job: restart, resume and restore.

``dagnam`` offers these under the same names.
"""

from __future__ import annotations

from typing import Literal, Optional
from uuid import UUID

from dagnam._core.client import DagnamClient
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject

OptimizerState = Literal["required", "weights_only"]


def _optimizer_settings(state: OptimizerState | None) -> JsonObject:
    return {} if state is None else {"optimizer_state": state}


def cap_change(max_credits: int | None, clear: bool) -> JsonObject:
    """The body's ``max_credits``: absent keeps the source run's, ``None`` removes it."""
    if max_credits is not None and clear:
        raise ValueError("give max_credits or clear_max_credits, not both")
    return {"max_credits": max_credits} if max_credits is not None or clear else {}


def restart(
    job_id: str | UUID,
    *,
    max_credits: Optional[int] = None,
    clear_max_credits: bool = False,
    idempotency_key: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Restart a terminal training job and return the new job record.

    The new run keeps the old run's credit limit unless ``max_credits`` sets another or
    ``clear_max_credits`` removes it. With no answer the error names an idempotency key: give it
    as ``idempotency_key`` within 24 hours to get that run instead of starting a second one. The
    key lasts 24 hours; after that it starts a new run.
    """
    settings = cap_change(max_credits, clear_max_credits)
    resolved = resolve_client(client, api_key, api_url)
    return resolved.restart_training_job(str(job_id), idempotency_key=idempotency_key, **settings)


def resume(
    job_id: str | UUID,
    *,
    optimizer_state: OptimizerState | None = None,
    max_credits: Optional[int] = None,
    clear_max_credits: bool = False,
    idempotency_key: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Start a new job from a paused job. Follow the returned id.

    ``optimizer_state="weights_only"`` accepts a fresh optimizer; a TensorFlow run, whose
    checkpoints hold no optimizer state, continues only with it. Not given, the platform
    applies ``"required"``. The new job keeps the paused run's credit limit unless
    ``max_credits`` sets another or ``clear_max_credits`` removes it. ``idempotency_key`` as in
    :func:`restart`.
    """
    cap = cap_change(max_credits, clear_max_credits)
    settings = {**_optimizer_settings(optimizer_state), **cap}
    resolved = resolve_client(client, api_key, api_url)
    return resolved.resume_training_job(str(job_id), idempotency_key=idempotency_key, **settings)


def restore_checkpoint(
    job_id: str | UUID,
    checkpoint_id: str | UUID,
    *,
    optimizer_state: OptimizerState | None = None,
    max_credits: Optional[int] = None,
    clear_max_credits: bool = False,
    idempotency_key: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Start a new job from one of a job's checkpoints and return the new job record.

    An API key with write access to training works, under the same checks as
    :func:`restart`. ``optimizer_state`` as in :func:`resume`; the credit limit and
    ``idempotency_key`` as in :func:`restart`.
    """
    cap = cap_change(max_credits, clear_max_credits)
    settings = {**_optimizer_settings(optimizer_state), **cap}
    resolved = resolve_client(client, api_key, api_url)
    return resolved.restore_from_checkpoint(
        str(job_id), str(checkpoint_id), idempotency_key=idempotency_key, **settings
    )


__all__ = ["restart", "restore_checkpoint", "resume"]
