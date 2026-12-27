"""SSE client for live training job events.

This module is a thin adapter over the shared reconnect engine so Python
callers can iterate training events just like the frontend EventSource.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal, Optional
from uuid import UUID

from dagnam._core.client import DagnamClient
from dagnam._core.client.common import quote_path_segment
from dagnam._core.resolver import resolve_client
from dagnam._core.sse import (
    DEFAULT_MAX_RECONNECTS,
    TERMINAL_TRAINING_EVENTS,
    SSEEvent,
    iter_with_reconnect,
)
from dagnam._types import JsonObject, QueryValue
from dagnam.resources.codegen import write_job_dag, write_job_zip
from dagnam.resources.training_config import build_training_config

TrainingEvent = SSEEvent


def stream_training(
    job_id: str,
    *,
    last_event_id: Optional[str] = None,
    include_heartbeats: bool = False,
    max_reconnects: int = DEFAULT_MAX_RECONNECTS,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> Iterator[TrainingEvent]:
    """Yield training events for ``job_id`` until the job terminates."""
    resolved = resolve_client(client, api_key, api_url)

    def _open(cursor: Optional[str]):
        return resolved.open_training_stream(job_id, last_event_id=cursor)

    yield from iter_with_reconnect(
        _open,
        terminal_events=TERMINAL_TRAINING_EVENTS,
        include_heartbeats=include_heartbeats,
        max_reconnects=max_reconnects,
        resource_label=f"Training stream for job {job_id}",
        last_event_id=last_event_id,
    )


# ---------------------------------------------------------------------------
# Training-job lifecycle
# ---------------------------------------------------------------------------


def _stringify_id(value: object) -> str:
    return str(value)


def compute_options(
    project_id: str | UUID,
    framework: str = "pytorch",
    config: JsonObject | None = None,
    *,
    max_duration_seconds: int | None = None,
    final_evaluation: bool | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    if final_evaluation is not None:
        config = {**(config or {}), "final_evaluation": final_evaluation}
    payload: JsonObject = {"project_id": str(project_id), "framework": framework}
    if config:
        payload["config"] = config
    if max_duration_seconds is not None:
        payload["max_duration_seconds"] = max_duration_seconds
    return resolve_client(client, api_key, api_url).training_compute_options(payload)


def create_training_job(
    project_id: str | UUID,
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    optimizer: str | None = None,
    loss_function: str | None = None,
    training_dataset_id: str | UUID | None = None,
    framework: str = "pytorch",
    validation_dataset_id: Optional[str | UUID] = None,
    test_dataset_id: Optional[str | UUID] = None,
    train_split: float | None = None,
    val_split: float | None = None,
    test_split: float | None = None,
    data: JsonObject | None = None,
    config_overrides: Optional[JsonObject] = None,
    final_evaluation: bool | None = None,
    max_duration_seconds: Optional[int] = None,
    confirm_resource_warning: bool | None = None,
    compute: JsonObject | None = None,
    rate_id: str | None = None,
    execution_mode: str | None = None,
    audit_id: str | None = None,
    init_from_version_id: str | UUID | None = None,
    max_credits: int | None = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Start a run, leaving omitted settings to the saved design.

    ``init_from_version_id`` starts a platform PyTorch run from the weights of a registry version
    whose design has the same parameters (see :func:`save_model`).
    A platform run ends with a priced pass over the test split; ``final_evaluation=False`` turns it
    off. ``max_credits`` is the most a platform run may be charged; left out, there is no limit.
    """
    resolved = resolve_client(client, api_key, api_url)

    config = build_training_config(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        optimizer=optimizer,
        loss_function=loss_function,
        training_dataset_id=training_dataset_id,
        validation_dataset_id=validation_dataset_id,
        test_dataset_id=test_dataset_id,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        data=data,
        config_overrides=config_overrides,
        final_evaluation=final_evaluation,
    )

    payload: JsonObject = {
        "project_id": _stringify_id(project_id),
        "framework": framework,
        "config": config or None,
        "compute": compute,
        "rate_id": rate_id,
        "execution_mode": execution_mode,
        "audit_id": audit_id,
        "confirm_resource_warning": confirm_resource_warning,
        "max_credits": max_credits,
    }
    if max_duration_seconds is not None:
        payload["max_duration_seconds"] = max_duration_seconds
    if init_from_version_id is not None:
        payload["init_from_version_id"] = str(init_from_version_id)

    return resolved.create_training_job({k: v for k, v in payload.items() if v is not None})


def get_training_job(
    job_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch a single training job record."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_training_job(_stringify_id(job_id))


def list_training_jobs(
    *,
    cursor: str | None = None,
    limit: int = 20,
    status: Optional[str | Sequence[str]] = None,
    project_id: Optional[str | UUID] = None,
    framework: str | None = None,
    device: str | None = None,
    created_after: str | None = None,
    kind: str | None = None,
    order: str = "desc",
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """List training jobs visible to the current credential.

    ``status`` accepts a single status or a sequence; it is sent to the backend
    as the comma-separated ``status`` query parameter.

    >>> dagnam.list_training_jobs(status=["running", "completed"])["items"]
    """
    resolved = resolve_client(client, api_key, api_url)
    params: dict[str, QueryValue] = {
        "cursor": cursor,
        "limit": limit,
        "framework": framework,
        "device": device,
        "created_after": created_after,
        "kind": kind,
        "order": order,
    }
    if status is not None:
        params["status"] = status if isinstance(status, str) else ",".join(status)
    if project_id is not None:
        params["project_id"] = _stringify_id(project_id)
    return resolved.list_training_jobs(**params)


def cancel_training_job(
    job_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Cancel a non-terminal training job."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.cancel_training_job(_stringify_id(job_id))


def delete_training_jobs(
    job_ids: Sequence[str | UUID],
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Delete one or more training jobs (1-100) in a single request."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.bulk_delete_training_jobs([_stringify_id(jid) for jid in job_ids])


def training_logs(
    job_id: str | UUID,
    *,
    log_level: Optional[str] = None,
    source: Optional[str] = None,
    cursor: str | None = None,
    limit: int = 100,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch historical logs for one training job."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_training_logs(
        _stringify_id(job_id),
        level=log_level,
        source=source,
        cursor=cursor,
        limit=limit,
    )


def training_metrics(
    job_id: str | UUID,
    *,
    metric_type: Optional[str] = None,
    epoch_start: Optional[int] = None,
    epoch_end: Optional[int] = None,
    epoch_summary: bool = False,
    cursor: str | None = None,
    limit: int = 100,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch historical metrics for one training job."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_training_metrics(
        _stringify_id(job_id),
        metric_type=metric_type,
        epoch_start=epoch_start,
        epoch_end=epoch_end,
        summary="epoch" if epoch_summary else None,
        cursor=cursor,
        limit=limit,
    )


def training_metrics_summary(
    job_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch aggregate historical metrics for one training job."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_training_metrics_summary(_stringify_id(job_id))


def restart(
    job_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Restart a terminal training job and return the new job record."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.restart_training_job(_stringify_id(job_id))


def pause_training_job(
    job_id: str | UUID,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    return resolve_client(client, api_key, api_url).pause_training_job(str(job_id))


OptimizerState = Literal["required", "weights_only"]


def _optimizer_settings(state: OptimizerState | None) -> JsonObject:
    return {} if state is None else {"optimizer_state": state}


def resume(
    job_id: str | UUID,
    *,
    optimizer_state: OptimizerState | None = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Start a new job from a paused job. Follow the returned id.

    ``optimizer_state="weights_only"`` accepts a fresh optimizer; a TensorFlow run, whose
    checkpoints hold no optimizer state, continues only with it. Not given, the platform
    applies ``"required"``.
    """
    resolved = resolve_client(client, api_key, api_url)
    settings = _optimizer_settings(optimizer_state)
    return resolved.resume_training_job(_stringify_id(job_id), **settings)


def restore_checkpoint(
    job_id: str | UUID,
    checkpoint_id: str | UUID,
    *,
    optimizer_state: OptimizerState | None = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Start a new job from one of a job's checkpoints and return the new job record.

    An API key with write access to training works, under the same checks as
    :func:`restart`. ``optimizer_state`` as in :func:`resume`.
    """
    resolved = resolve_client(client, api_key, api_url)
    settings = _optimizer_settings(optimizer_state)
    return resolved.restore_from_checkpoint(
        _stringify_id(job_id), _stringify_id(checkpoint_id), **settings
    )


def save_model(
    job_id: str | UUID,
    *,
    wait: bool = True,
    timeout: float = 300,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Save the model a completed platform run of your design made, as a registry version.

    Returns ``{"version_id", "status"}``. The platform checks the files first
    (``status: verifying``); ``wait`` asks again until it is ``ready`` and raises
    :class:`~dagnam.LROTimeoutError` after ``timeout`` seconds. Calling it again is safe: one run
    makes one version. Saving costs no credits; the copy counts toward your storage.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.save_model(str(job_id), wait=wait, timeout=timeout)


def estimate_resources(
    project_id: str | UUID,
    *,
    framework: str = "pytorch",
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    optimizer: str | None = None,
    loss_function: str | None = None,
    training_dataset_id: str | UUID | None = None,
    validation_dataset_id: Optional[str | UUID] = None,
    test_dataset_id: Optional[str | UUID] = None,
    train_split: float | None = None,
    val_split: float | None = None,
    test_split: float | None = None,
    data: JsonObject | None = None,
    config_overrides: Optional[JsonObject] = None,
    final_evaluation: bool | None = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Size a project with the same overrides as create."""
    resolved = resolve_client(client, api_key, api_url)
    config = build_training_config(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        optimizer=optimizer,
        loss_function=loss_function,
        training_dataset_id=training_dataset_id,
        validation_dataset_id=validation_dataset_id,
        test_dataset_id=test_dataset_id,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        data=data,
        config_overrides=config_overrides,
        final_evaluation=final_evaluation,
    )
    payload: JsonObject = {"project_id": str(project_id), "framework": framework}
    if config:
        payload["config"] = config
    return resolved.estimate_training_resources(payload)


def allowed_strategies(
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return the distribution strategies available to the current credential.

    A flat ``dict[str, bool]`` mapping each strategy label (e.g. ``"cpu"``,
    ``"single_gpu"``, ``"multi_gpu_ddp"``) to whether it is available, plus
    ``required_tiers`` ``{label: tier}``. A ``False`` label with no entry there
    is one no upgrade opens: its code is generated and downloaded only.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_allowed_strategies()


def download_code(
    job_id: str | UUID,
    out: Optional[str | Path] = None,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> Path:
    """Save the code a job was made with as a ZIP in ``out`` (default: cwd)."""
    job = _stringify_id(job_id)
    package = resolve_client(client, api_key, api_url).get_training_code(job)
    return write_job_zip(package, out or ".", quote_path_segment(job))


def download_dag(
    job_id: str | UUID,
    out: Optional[str | Path] = None,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> Path:
    """Save a job's DAG JSON in ``out`` (default: cwd)."""
    job = _stringify_id(job_id)
    package = resolve_client(client, api_key, api_url).get_training_code(job)
    return write_job_dag(package, out or ".", quote_path_segment(job))


__all__ = [
    "TrainingEvent",
    "allowed_strategies",
    "cancel_training_job",
    "create_training_job",
    "delete_training_jobs",
    "download_code",
    "download_dag",
    "estimate_resources",
    "get_training_job",
    "list_training_jobs",
    "restart",
    "restore_checkpoint",
    "resume",
    "save_model",
    "stream_training",
    "training_logs",
    "training_metrics",
    "training_metrics_summary",
]
