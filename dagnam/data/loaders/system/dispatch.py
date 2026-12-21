"""Descriptor-driven system dataset loading."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path, PurePosixPath
import random
import shutil
import time
from typing import Any, cast
from urllib.parse import urlparse

import requests

from dagnam._core._retry import RetryBudget, run_with_retry
from dagnam._core.client.base_download import resolve_max_download_bytes, scrub_secret_params
from dagnam._core.exceptions import APIError, DownloadTooLargeError
from dagnam._types import JsonObject
from dagnam.data.cache import cache_dir_name
from dagnam.data.dataset import DagnamDataset
from dagnam.data.loaders.system.bound_dataset import BoundNativeDataset
from dagnam.data.loaders.system.common import SYSTEM_CACHE_ROOT
from dagnam.data.loaders.system.decoders import get_decoder

_DOWNLOAD_TIMEOUT = (30, 60)
# Artifact URLs must be real network URLs. A non-http(s) value (a bare local
# path, file://, etc.) is treated as hostile: the descriptor comes from the
# server, and a local path would let it read/copy arbitrary local files.
_ALLOWED_ARTIFACT_SCHEMES = frozenset({"http", "https"})

# Module-level so tests can inject a no-op sleep / deterministic RNG. The budget
# is shared across artifact downloads, mirroring the client's per-instance one.
_RETRY_SLEEP = time.sleep
_RETRY_RNG = random.random
_DISPATCH_BUDGET = RetryBudget()
_HTTP_LOGGER = logging.getLogger("dagnam.http")


def _safe_artifact_filename(raw: str) -> str:
    """Reduce a server-supplied artifact filename to a safe basename.

    The descriptor is server-controlled, so ``raw`` may contain traversal
    (``../../.bashrc``), path separators, or a drive/stream prefix. Stripping to
    the bare basename guarantees the result joins strictly inside the cache dir.
    Returns ``""`` for a value that reduces to nothing usable so the caller can
    fall back to the cache directory rather than write a bogus file.
    """
    candidate = PurePosixPath(raw.replace("\\", "/")).name.rsplit(":", 1)[-1]
    if candidate in {"", ".", ".."}:
        return ""
    return candidate


def detect_installed_framework() -> str:
    """Return a compatibility value for callers that still probe this helper."""
    return "generic"


def _artifact_filename(meta: JsonObject) -> str | None:
    filename = meta.get("filename")
    if isinstance(filename, str) and filename:
        return filename
    artifact = meta.get("artifact")
    if isinstance(artifact, dict) and isinstance(artifact.get("filename"), str):
        return cast("str", artifact["filename"])
    file_path = meta.get("file_path")
    if isinstance(file_path, str) and file_path:
        return Path(file_path).name
    return None


def _artifact_source(meta: JsonObject) -> tuple[str | None, str | None]:
    artifact = meta.get("artifact")
    if isinstance(artifact, dict):
        url = artifact.get("download_url")
        checksum = artifact.get("checksum")
        return (
            url if isinstance(url, str) else None,
            checksum if isinstance(checksum, str) else None,
        )
    url = meta.get("download_url")
    checksum = meta.get("checksum")
    return (
        url if isinstance(url, str) else None,
        checksum if isinstance(checksum, str) else None,
    )


def _copy_local_artifact(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _open_artifact_response(url: str) -> requests.Response:
    """Open the artifact download, retrying only the connect/initial-response phase.

    Transport errors and transient (429/5xx) initial responses are retried via
    the shared retry policy and mapped to :class:`APIError`; a non-transient
    error status (e.g. 404) surfaces immediately. The streamed body is *not*
    retried by the caller — a mid-stream failure is never silently restarted.
    """

    def _attempt() -> requests.Response:
        try:
            response = requests.get(url, stream=True, timeout=_DOWNLOAD_TIMEOUT)
        except requests.RequestException as exc:
            # `exc` embeds the (possibly presigned) URL; scrub its signature/token
            # before it reaches the raised message or a --debug traceback.
            raise APIError(0, f"Artifact download failed: {scrub_secret_params(str(exc))}") from exc
        if not (200 <= response.status_code < 300):
            status = response.status_code
            response.close()
            raise APIError(status, f"Artifact download failed: HTTP {status}")
        return response

    return run_with_retry(
        _attempt,
        retryable=True,
        budget=_DISPATCH_BUDGET,
        sleep=_RETRY_SLEEP,
        rng=_RETRY_RNG,
        logger=_HTTP_LOGGER,
        # Pre-scrub the label: the retry logger redacts too, but a presigned
        # signature must never reach the log record in the first place.
        label=f"GET {scrub_secret_params(url)}",
    )


def _download_artifact(url: str, destination: Path) -> None:
    if urlparse(url).scheme not in _ALLOWED_ARTIFACT_SCHEMES:
        raise ValueError(f"Refusing to fetch system dataset artifact from non-http(s) URL: {url!r}")
    max_bytes = resolve_max_download_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        # Connect/initial-response phase is retried (transient 429/5xx + transport
        # errors) via _open_artifact_response; the streamed body is capped so a
        # hostile server cannot fill the disk. _open_artifact_response already
        # rejects a non-2xx status, so no separate raise_for_status() is needed.
        with _open_artifact_response(url) as response, tmp.open("wb") as handle:
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > max_bytes:
                raise DownloadTooLargeError(0, f"Artifact exceeds max_download_bytes={max_bytes}")
            written = 0
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    written += len(chunk)
                    if written > max_bytes:
                        raise DownloadTooLargeError(
                            0, f"Artifact exceeded max_download_bytes={max_bytes}"
                        )
                    handle.write(chunk)
        tmp.replace(destination)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_verified_file(url: str, destination: Path, expected_sha256: str) -> None:
    if destination.exists() and _sha256(destination) == expected_sha256:
        return
    destination.unlink(missing_ok=True)
    _download_artifact(url, destination)
    actual = _sha256(destination)
    if actual != expected_sha256:
        destination.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded system dataset checksum mismatch: expected {expected_sha256}, got {actual}"
        )


def _artifact_dir(meta: JsonObject) -> Path:
    """Resolve/download the local artifact directory for a system descriptor."""
    # dataset_id and filename come from the server descriptor; both are
    # sanitized so a hostile value can never escape SYSTEM_CACHE_ROOT.
    dataset_id = str(meta.get("id") or meta.get("name") or "system")
    cache = SYSTEM_CACHE_ROOT / cache_dir_name(dataset_id)
    cache.mkdir(parents=True, exist_ok=True)
    raw_filename = _artifact_filename(meta)
    if raw_filename is None:
        return cache
    filename = _safe_artifact_filename(raw_filename)
    if not filename:
        return cache

    destination = cache / filename
    file_path = meta.get("file_path")
    if isinstance(file_path, str) and file_path:
        source = Path(file_path)
        if source.exists():
            _copy_local_artifact(source, destination)
            return cache

    url, checksum = _artifact_source(meta)
    if url is None:
        return cache
    # A ``download_url`` is a network URL, never a local path: the removed
    # ``Path(url).exists()`` branch let a server-supplied path copy arbitrary
    # local files into the cache. Local artifacts arrive only via ``file_path``.
    if checksum:
        _ensure_verified_file(url, destination, checksum.removeprefix("sha256:"))
    elif not destination.exists():
        _download_artifact(url, destination)
    return cache


def load_system_dataset(
    meta: JsonObject,
    *,
    framework: str | None = None,
    transform: object | None = None,
    binding: dict[str, object] | None = None,
) -> DagnamDataset:
    """Load a system dataset from its served descriptor, independent of framework."""
    del framework, transform
    descriptor_format = str(meta["format"])
    raw_layout = meta.get("layout", {})
    if not isinstance(raw_layout, dict) or not raw_layout:
        raise ValueError(f"System dataset {meta.get('name')!r} has no layout descriptor")
    layout = cast("dict[str, object]", raw_layout)
    raw_columns = meta.get("columns", [])
    descriptor_columns = raw_columns if isinstance(raw_columns, list) else []
    columns = cast("list[dict[str, Any]]", descriptor_columns)
    raw_roles = meta.get("column_roles", {})
    column_roles = cast("dict[str, str]", raw_roles if isinstance(raw_roles, dict) else {})
    resolved_binding = cast("dict[str, Any]", binding or {})
    if descriptor_format == "text":
        layout = _text_layout_for_binding(layout, meta, resolved_binding)

    decoder = get_decoder(descriptor_format)
    artifact = _artifact_dir(meta)
    train_store = decoder.decode(artifact, layout, "train")
    test_store = decoder.decode(artifact, layout, "test")
    return DagnamDataset(
        meta,
        artifact,
        _native_train=BoundNativeDataset(train_store, resolved_binding, columns, column_roles),
        _native_test=BoundNativeDataset(test_store, resolved_binding, columns, column_roles),
    )


def _text_layout_for_binding(
    layout: dict[str, object],
    meta: JsonObject,
    binding: dict[str, Any],
) -> dict[str, object]:
    raw_text = layout.get("text")
    if not isinstance(raw_text, dict):
        return layout
    self_supervised = binding.get("self_supervised")
    is_next_token = (
        isinstance(self_supervised, dict)
        and self_supervised.get("kind") == "next_token"
        and self_supervised.get("where") == "loader"
    )
    task_hint = meta.get("task_type_hint") or meta.get("task_type")
    if not is_next_token or task_hint != "language_modeling":
        return layout

    text_spec = dict(cast("dict[str, Any]", raw_text))
    text_spec["self_supervised"] = "next_token"
    transform = binding.get("input_transform")
    params = transform.get("params") if isinstance(transform, dict) else None
    if isinstance(params, dict):
        sequence_length = params.get("sequence_length")
        vocab_size = params.get("vocab_size")
        if isinstance(sequence_length, int) and not isinstance(sequence_length, bool):
            text_spec["sequence_length"] = sequence_length
        if isinstance(vocab_size, int) and not isinstance(vocab_size, bool):
            text_spec["vocab_size"] = vocab_size
    updated = dict(layout)
    updated["text"] = text_spec
    return updated
