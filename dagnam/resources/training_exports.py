"""Getting a finished run's work out: a model from one checkpoint, or a ZIP of its files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from dagnam._core.client import DagnamClient
from dagnam._core.client.common import quote_path_segment
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject
from dagnam.resources.training_continue import cap_change


def continue_quote(
    job_id: str | UUID,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """What continuing a platform run costs, as ``export_checkpoint`` is billed.

    Answers ``class``, ``display_name``, ``gpu_count``, ``credits_per_hour`` (for all the
    GPUs) and ``rate_id``.

    >>> dagnam.continue_quote("job-1")["credits_per_hour"]
    """
    return resolve_client(client, api_key, api_url).get_continue_quote(str(job_id))


def export_checkpoint(
    job_id: str | UUID,
    checkpoint_id: str | UUID,
    *,
    rate_id: str | None = None,
    max_duration_seconds: int | None = None,
    max_credits: int | None = None,
    clear_max_credits: bool = False,
    idempotency_key: str | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Start a run that only turns one checkpoint into a final model. **This costs credits.**

    It trains nothing and is billed at the training price of its GPU class for the seconds it
    takes, at most ``max_duration_seconds`` (1 to 86400; 900 when left out). ``rate_id`` is the
    price :func:`continue_quote` showed: if another is in force the call is refused with a
    :class:`~dagnam.PriceChangedError`. Answers the new job; when it completes, save its model
    with :func:`~dagnam.resources.training.save_model`. Only who started the run may do this.

    With no answer the run may have started: the error names an idempotency key, and the same
    call with it as ``idempotency_key`` answers that run for 24 hours; after that it starts a new
    one. At another ``rate_id`` the key is refused (``idempotency_mismatch``).

    >>> rate = dagnam.continue_quote("job-1")["rate_id"]
    >>> job = dagnam.export_checkpoint("job-1", "ckpt-1", rate_id=rate)
    """
    return resolve_client(client, api_key, api_url).export_checkpoint(
        str(job_id),
        str(checkpoint_id),
        rate_id=rate_id,
        max_duration_seconds=max_duration_seconds,
        idempotency_key=idempotency_key,
        **cap_change(max_credits, clear_max_credits),
    )


def request_run_archive(
    job_id: str | UUID,
    parts: Sequence[str] | None = None,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Ask for a ZIP of a finished run's files.

    ``parts`` chooses what goes in: any of ``checkpoints``, ``model`` (of a fine-tuning run),
    ``code``, ``design``, ``metrics`` and ``logs``. Left out, it holds the checkpoints and the
    model. A record of the run's settings and results is always in it. Asking for the code of a
    run that is not PyTorch needs ``exports.advanced``
    (:class:`~dagnam.PermissionDeniedError` without it). The ZIP is made later and kept for 7
    days from when you ask, but deleting the run deletes it too, so download it first. Answers
    ``id``, ``status``, ``size_bytes``, ``created_at``, ``expires_at`` and ``parts``.

    A run that is still going is refused. You can have one ZIP being made at a time in a
    workspace, whichever run it is of, and ask for 3 a day (UTC).

    >>> dagnam.request_run_archive("job-1", ["model", "code"])["status"]
    """
    return resolve_client(client, api_key, api_url).request_run_archive(str(job_id), parts)


def get_run_archive(
    job_id: str | UUID,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Where the run's latest archive is.

    ``status`` is ``pending``, ``processing``, ``completed`` or ``failed``, with ``size_bytes``
    once made and ``expires_at``.

    >>> dagnam.get_run_archive("job-1")["status"]
    """
    return resolve_client(client, api_key, api_url).get_run_archive(str(job_id))


def download_run_archive(
    job_id: str | UUID,
    out: str | Path = ".",
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> Path:
    """Save the run's finished archive in the directory ``out`` and return the file.

    A file of the same name there (``run_<job id>.zip``) is replaced.

    Raises:
        APIError: ``status_code`` 409 while it is being made, 404 when there is none to give.

    >>> dagnam.download_run_archive("job-1", "downloads")
    """
    job = str(job_id)
    dest = Path(out) / f"run_{quote_path_segment(job)}.zip"
    return resolve_client(client, api_key, api_url).download_run_archive(job, dest)


__all__ = [
    "continue_quote",
    "download_run_archive",
    "export_checkpoint",
    "get_run_archive",
    "request_run_archive",
]
