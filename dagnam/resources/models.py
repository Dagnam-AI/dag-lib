"""Model registry — sync SDK surface: resolve, download, lineage (push: ``model_artifacts``).

Uses the same checksum-addressed local cache primitives as
``resources/checkpoints.py`` (``dagnam/data/cache.py``), under a sibling
root so model and dataset/checkpoint cache budgets never collide. Unlike
``checkpoints.py``, ``download()`` also serializes concurrent downloads of
the same artifact with ``dataset_lock`` and promotes the file atomically
(``os.replace`` from a same-directory ``.partial`` temp file) — matching
``data/load.py``'s dataset-cache security rules, since a model weight file
is loaded downstream (e.g. via ``torch.load``) and a reader must never
observe a partially-written or corrupted cache entry.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dagnam._core.client import DagnamClient
from dagnam._core.client.base import safe_download_basename
from dagnam._core.config import load_config
from dagnam._core.exceptions import ChecksumError, ModelNotFoundError
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject, ensure_json_array
from dagnam.data.cache import (
    cache_dir_name,
    compute_file_checksum,
    dataset_lock,
    evict_lru_locked,
    get_cache_size,
    touch_cache,
)
from dagnam.resources.model_artifacts import continue_push, push, push_run_artifacts

logger = logging.getLogger(__name__)

DEFAULT_MODEL_CACHE_DIR: Path = Path.home() / ".dagnam" / "models"


def _artifact_filename(artifact: JsonObject, artifact_id: str) -> str:
    """Local filename for a downloaded artifact.

    Prefers the artifact's real ``filename``, falling back to the last path
    segment of its ``logical_key`` (e.g. ``"weights/pytorch_model.bin"`` ->
    ``"pytorch_model.bin"``), and finally the artifact id -- so a
    HuggingFace-shaped multi-file release (config.json, tokenizer.json,
    adapter_model.safetensors) lands under its real names in the same version
    directory and stays reconstructable, instead of every file colliding on
    one generic ``"<id>.bin"``. Both fields are server-supplied strings
    landing in a local path, so they are routed through
    ``safe_download_basename`` (reduced to a bare basename -- no traversal,
    no absolute path, no Windows-reserved device name).
    """
    default = f"{cache_dir_name(artifact_id)}.bin"
    filename = artifact.get("filename")
    if isinstance(filename, str) and filename:
        return safe_download_basename(filename, default=default)
    logical_key = artifact.get("logical_key")
    if isinstance(logical_key, str) and logical_key:
        return safe_download_basename(logical_key, default=default)
    return default


def _resolve_model_cache_budget() -> int | None:
    """Return the positive configured model-cache budget, if any."""
    config = load_config()
    configured = (
        config["max_model_cache_size"]
        if "max_model_cache_size" in config
        else config.get("max_cache_size")
    )
    if isinstance(configured, bool) or not isinstance(configured, int) or configured <= 0:
        return None
    return configured


def resolve(
    version_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Fetch a model version's metadata (status, signature, runtime_manifest, ...).

    Raises:
        ModelNotFoundError: ``version_id`` does not exist.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_model_version(version_id)


def get_lineage(
    version_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Fetch a model version's lineage graph (parent runs/versions/datasets).

    Raises:
        ModelNotFoundError: ``version_id`` does not exist.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_model_version_lineage(version_id)


def list_artifacts(
    version_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """The page of a version's artifacts (``id``, ``artifact_type``, ``logical_key``, ...).

    The ``id`` of an entry is what :func:`download` takes as ``artifact_id``.

    Raises:
        ModelNotFoundError: ``version_id`` does not exist.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_model_version_artifacts(version_id)


def get_task_contract(
    key: str,
    version: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Fetch a versioned task contract by key.

    Raises:
        ModelError: no contract matches ``key``/``version`` — a bare error,
            since the endpoint threads no id for a typed
            ``ModelNotFoundError``.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_task_contract(key, version)


def download(
    version_id: str,
    artifact_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Download (or serve from cache) one artifact of a model version.

    Cached under ``~/.dagnam/models/{version_id}/`` as the artifact's real
    filename (its ``filename``, or ``logical_key``'s last segment, or
    ``{artifact_id}.bin`` when neither is present -- see
    :func:`_artifact_filename`). Verifies the artifact's checksum against the
    server-reported value on every call, including a cache hit — a model
    weight file is loaded downstream (e.g. via ``torch.load``), so a swapped
    or corrupted cache entry is a code-execution risk, not just a
    data-integrity nuisance. Concurrent downloads of the same artifact are
    serialized with ``dataset_lock`` and promoted atomically (``os.replace``
    from a same-directory ``.partial`` temp file), so a reader never observes
    a partially-written file.

    A best-effort LRU eviction sweep runs OUTSIDE the per-artifact lock, once
    a ``max_model_cache_size`` (falling back to the shared ``max_cache_size``)
    budget is explicitly configured; with no budget configured, nothing is
    ever evicted. The entry this call just wrote is never a candidate: the
    eviction budget is padded by that entry's own size, and it is always the
    most-recently-touched entry, so an LRU sweep can only reach it once every
    older entry is already gone -- which cannot happen under a padded budget.

    Raises:
        ModelNotFoundError: ``artifact_id`` has no matching artifact on
            ``version_id``.
        ChecksumError: no checksum is available to verify against, or the
            downloaded bytes do not match it.
    """
    resolved = resolve_client(client, api_key, api_url)
    base_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_MODEL_CACHE_DIR
    version_dir = base_dir / cache_dir_name(version_id)

    artifacts = ensure_json_array(resolved.list_model_version_artifacts(version_id).get("items"))
    artifact = next(
        (a for a in artifacts if isinstance(a, dict) and a.get("id") == artifact_id), None
    )
    if artifact is None:
        raise ModelNotFoundError(artifact_id)
    raw_sha = artifact.get("sha256")
    expected_sha = raw_sha if isinstance(raw_sha, str) else None
    dest_path = version_dir / _artifact_filename(artifact, artifact_id)

    def _cached() -> bool:
        return bool(
            expected_sha and dest_path.exists() and compute_file_checksum(dest_path) == expected_sha
        )

    if _cached():
        touch_cache(version_id, base_dir=base_dir)
        return dest_path

    with dataset_lock(f"{version_id}/{artifact_id}", base_dir=base_dir):
        if _cached():  # a peer finished downloading while we waited for the lock
            touch_cache(version_id, base_dir=base_dir)
            return dest_path

        version_dir.mkdir(parents=True, exist_ok=True)
        staging_path = dest_path.with_name(dest_path.name + ".partial")

        if expected_sha is None:
            raise ChecksumError(
                f"Artifact '{artifact_id}' has no server-reported checksum to verify "
                "against; refusing to cache an unverified model artifact."
            )
        try:
            written = resolved.download_model_artifact_stream(version_id, artifact_id, staging_path)
            actual_sha = compute_file_checksum(written)
            if actual_sha != expected_sha:
                raise ChecksumError(
                    f"Artifact '{artifact_id}' checksum mismatch: expected {expected_sha}, "
                    f"got {actual_sha}"
                )
            os.replace(written, dest_path)  # atomic promotion; never expose a partial file
        finally:
            staging_path.unlink(missing_ok=True)
        touch_cache(version_id, base_dir=base_dir)

    # Evict OUTSIDE the per-artifact lock, under evict_lru_locked's own global lock --
    # best-effort, and only when a budget is explicitly configured (never evict_lru's
    # default dataset budget). Padding the budget by the fresh entry's own size means
    # the sweep can evict every older entry but never this one.
    max_bytes = _resolve_model_cache_budget()
    if max_bytes is not None:
        try:
            evict_lru_locked(
                max_size_bytes=max_bytes + get_cache_size(version_dir), base_dir=base_dir
            )
        except Exception as exc:
            logger.warning("Model cache eviction failed: %s", exc)
    return dest_path


__all__ = [
    "continue_push",
    "download",
    "get_lineage",
    "get_task_contract",
    "list_artifacts",
    "push",
    "push_run_artifacts",
    "resolve",
]
