"""Dataset loading entry points.

Server mode contract:

``DAGNAM_INTERNAL``
    When set, bypass HTTP and load from sidecar metadata written by the
    backend training task.
``DAGNAM_META_DIR``
    Directory containing ``{dataset_id}.meta.json`` sidecar files.
"""

from __future__ import annotations

import atexit
from collections.abc import Sequence
from functools import cache
import json
import logging
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile

import filelock

from dagnam._core.auth import get_api_key, get_api_url
from dagnam._core.client import DagnamClient
from dagnam._core.config import get_config_value
from dagnam._core.exceptions import ChecksumError, DagnamError, DatasetNotFoundError
from dagnam._core.pagination import iter_items
from dagnam._types import JsonObject, ensure_json_object
from dagnam.data.cache import (
    DEFAULT_CACHE_DIR,
    STAGING_DIR_NAME,
    cache_dir_name,
    compute_file_checksum,
    dataset_lock,
    evict_lru_locked,
    get_cache_dir,
    load_metadata,
    save_checksum,
    save_metadata,
    touch_cache,
    verify_cached,
)
from dagnam.data.dataset import DagnamDataset

logger = logging.getLogger(__name__)
_CACHE_LOG = logging.getLogger("dagnam.cache")

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def _is_uuid(s: str) -> bool:
    """Return True if *s* looks like a standard UUID (8-4-4-4-12 hex)."""
    return bool(_UUID_RE.match(s))


def _system_dataset_id(client: DagnamClient, name: str) -> str:
    """Return the id of the built-in dataset called ``name`` (case-insensitive).

    The API addresses a dataset only by its id, so a name is looked up in the
    built-in catalog first; a name that is not there raises
    ``DatasetNotFoundError``.
    """
    wanted = name.casefold()
    for row in iter_items(
        lambda cursor: client.list_datasets(scope="all", source_type="system", cursor=cursor)
    ):
        if str(row.get("name", "")).casefold() == wanted:
            return str(row["id"])
    raise DatasetNotFoundError(
        name,
        hint='No built-in dataset has that name; dagnam.datasets.list(scope="all", source_type="system") lists them.',
    )


def _required_meta_str(meta: JsonObject, key: str) -> str:
    value = meta.get(key)
    if isinstance(value, str):
        return value
    raise ValueError(f"Dataset metadata field {key!r} must be a string")


def _optional_meta_str(meta: JsonObject, key: str) -> str | None:
    value = meta.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise ValueError(f"Dataset metadata field {key!r} must be a string when provided")


def _resolve_cache_budget() -> int | None:
    """Resolve the configured LRU cache budget in bytes.

    ``max_cache_size`` comes from a user-editable config file, so a corrupt
    value (a hand-typed string, a bool) must NOT crash a just-completed
    download. A non-int is treated as "unset" (``None``), which lets
    ``evict_lru`` fall back to its default budget.
    """
    configured = get_config_value("max_cache_size", None)
    if isinstance(configured, bool) or not isinstance(configured, int):
        return None
    return configured


def _finalize(ds: DagnamDataset, split: str | None) -> DagnamDataset:
    """Record the caller's requested split on *ds*.

    Set on the constructed ``DagnamDataset`` object -- never on the ``meta``
    dict, which may be persisted to the on-disk cache (see
    ``save_metadata`` on the download fall-through path in ``load_dataset``).
    Writing it into ``meta`` would bake a request-specific value into the
    cache, so a later split-less load reading that cached meta back would
    incorrectly report a requested split.
    """
    ds.requested_split = split
    return ds


def load_dataset(
    dataset_id: str,
    api_url: str | None = None,
    api_key: str | None = None,
    cache_dir: str | None = None,
    version: str | None = None,
    split: str | None = None,
    presigned_url: str | None = None,
    download_url: str | None = None,
    resume: bool = True,
    show_progress: bool = True,
    binding: dict[str, object] | None = None,
    verify: bool = False,
) -> DagnamDataset:
    """Load a dataset by id, or a built-in dataset by name. Downloads and caches it.

    In server mode (DAGNAM_INTERNAL=true), reads sidecar metadata from
    DAGNAM_META_DIR and loads directly from the filesystem. In client mode,
    resolves auth, checks cache, downloads if needed, and returns a dataset.

    ``split`` records the caller's intended split (e.g. "train", "val",
    "test") on the returned dataset's ``requested_split`` attribute. Row
    selection itself happens where the rows are read: the converters take
    their own ``split=`` argument and resolve it against the dataset's
    server-declared ``split_membership`` (falling back to the deterministic
    ratio partition when the dataset has none), so a run pulls exactly the
    rows the platform put in that split.
    """
    if os.environ.get("DAGNAM_INTERNAL"):
        return _finalize(_load_internal(dataset_id, binding=binding), split)

    resolved_key = get_api_key(override=api_key)
    resolved_url = get_api_url(override=api_url)
    client = DagnamClient(resolved_url, resolved_key)
    if not _is_uuid(dataset_id):
        dataset_id = _system_dataset_id(client, dataset_id)

    meta = client.get_dataset_meta(dataset_id, version=version)

    if meta.get("source_type") == "system":
        table = _table_meta(meta)
        if table is not None:
            meta = table
        else:
            try:
                from dagnam.data.loaders.system import load_system_dataset

                return _finalize(load_system_dataset(meta, binding=binding), split)
            except Exception as exc:
                # Native resolution is the preferred path; if it fails (e.g. the
                # framework library or tfds isn't installed) fall back to the
                # server-side download below, but surface the real cause first.
                logger.warning(
                    "Native system-dataset load failed for %r; falling back to download: %s",
                    dataset_id,
                    exc,
                )

    cache_dir_path: Path | None = Path(cache_dir) if cache_dir is not None else None
    cache_key = f"{dataset_id}@{version}" if version else dataset_id
    checksum = (
        None
        if "checksum" in meta and meta["checksum"] is None
        else _required_meta_str(meta, "checksum")
    )
    if checksum is None:
        logger.warning(
            "Downloading dataset %s without a checksum; verification unavailable", dataset_id
        )
    effective_download_url = presigned_url or download_url

    # Fast path: a valid cache hit (cheap size+mtime, or a full re-hash when
    # verify=True) skips the lock and download entirely.
    if verify_cached(cache_key, checksum, base_dir=cache_dir_path, full=verify):
        cached_meta = load_metadata(cache_key, base_dir=cache_dir_path)
        ds_cache_dir = get_cache_dir(cache_key, base_dir=cache_dir_path)
        return _finalize(DagnamDataset(cached_meta, ds_cache_dir), split)

    base = cache_dir_path if cache_dir_path is not None else DEFAULT_CACHE_DIR
    lock = dataset_lock(cache_key, base_dir=cache_dir_path)
    _CACHE_LOG.debug("waiting for dataset lock: %s", cache_key)
    try:
        with lock:
            final_dir = base / cache_dir_name(cache_key)
            staging_dir = base / STAGING_DIR_NAME / cache_dir_name(cache_key)

            # Re-check under the lock: a peer may have finished while we waited.
            if verify_cached(cache_key, checksum, base_dir=cache_dir_path, full=verify):
                _CACHE_LOG.debug("cache filled by peer for %s", cache_key)
                # A peer finished while we waited; drop any leftover staging dir
                # from an aborted attempt (no-op if absent).
                shutil.rmtree(staging_dir, ignore_errors=True)
                cached_meta = load_metadata(cache_key, base_dir=cache_dir_path)
                ds_cache_dir = get_cache_dir(cache_key, base_dir=cache_dir_path)
                return _finalize(DagnamDataset(cached_meta, ds_cache_dir), split)

            staging_dir.parent.mkdir(parents=True, exist_ok=True)
            # verify_cached just said this entry is invalid (and its get_cache_dir
            # call already created an empty final_dir) -- clear any stale/corrupt
            # leftover so os.replace's target is guaranteed absent, never a racy
            # overwrite. rmtree(ignore_errors) is a no-op if it is already gone.
            shutil.rmtree(final_dir, ignore_errors=True)

            downloaded_file = client.download_dataset(
                dataset_id,
                staging_dir,
                download_url=effective_download_url,
                filename=_optional_meta_str(meta, "filename"),
                version=version,
                # Without a checksum nothing would catch a wrong old partial.
                resume=resume and checksum is not None,
                show_progress=show_progress,
            )

            local_checksum = (
                compute_file_checksum(downloaded_file) if checksum is not None else None
            )
            expected_checksum = checksum.removeprefix("sha256:") if checksum is not None else None
            if local_checksum != expected_checksum:
                # Never resume from corrupt bytes.
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise ChecksumError(
                    f"Checksum mismatch for dataset '{dataset_id}': "
                    f"expected {checksum}, got {local_checksum}"
                )

            os.replace(staging_dir, final_dir)  # atomic promotion
            final_data_file = final_dir / downloaded_file.name
            _CACHE_LOG.debug(
                "staged->promoted %s (%d bytes)", cache_key, final_data_file.stat().st_size
            )
            # Stat the FINAL path, post-rename -- recording the staging path's
            # mtime would make the next verify_cached() cheap-check fail
            # spuriously (see cache.save_metadata's contract note).
            # A signed URL is a short-lived credential: never written to disk.
            kept = {k: v for k, v in meta.items() if not k.startswith("download_url")}
            save_metadata(cache_key, kept, base_dir=cache_dir_path, data_file=final_data_file)
            save_checksum(cache_key, checksum or "", base_dir=cache_dir_path)
            touch_cache(cache_key, base_dir=cache_dir_path)
    except filelock.Timeout as exc:
        raise DagnamError(f"Timed out acquiring cache lock for {cache_key}") from exc

    # Evict OUTSIDE the dataset lock, under the (separate) global eviction lock
    # -- best-effort, never raises.
    evicted = evict_lru_locked(max_size_bytes=_resolve_cache_budget(), base_dir=cache_dir_path)
    if evicted:
        _CACHE_LOG.debug("evicted %d cache dirs: %s", len(evicted), evicted)

    ds_cache_dir = get_cache_dir(cache_key, base_dir=cache_dir_path)
    return _finalize(DagnamDataset(meta, ds_cache_dir), split)


def _load_internal(
    dataset_id: str,
    *,
    binding: dict[str, object] | None = None,
) -> DagnamDataset:
    """Load dataset from sidecar metadata for server-side training."""
    _validate_internal_dataset_id(dataset_id)
    meta_dir_env = os.environ.get("DAGNAM_META_DIR", ".dagnam_meta")
    meta_dir = Path(meta_dir_env)
    meta_path = meta_dir / f"{dataset_id}.meta.json"

    if not meta_path.exists():
        storage_path = os.environ.get("DAGNAM_STORAGE_PATH", "/data/uploads/datasets")
        dataset_dir = Path(storage_path) / dataset_id
        legacy_meta = dataset_dir / "meta.json"
        if legacy_meta.exists():
            meta = ensure_json_object(json.loads(legacy_meta.read_text(encoding="utf-8")))
            return DagnamDataset(meta, dataset_dir)
        raise FileNotFoundError(
            f"Sidecar metadata not found at {meta_path} and no legacy meta.json at {legacy_meta}"
        )

    meta = ensure_json_object(json.loads(meta_path.read_text(encoding="utf-8")))

    if meta.get("source_type") == "system":
        table = _table_meta(meta)
        if table is None:
            # A native loader's sidecar need carry no real on-disk file (the
            # relative file_path is a codegen placeholder), so let any loader
            # error propagate with its real cause rather than masking it as a
            # FileNotFoundError below.
            from dagnam.data.loaders.system import load_system_dataset

            return load_system_dataset(meta, binding=binding)
        meta = table

    root, files = meta.get("root"), meta.get("files")
    if isinstance(root, str) and root and isinstance(files, list) and files:
        return DagnamDataset(meta, _listed_view(dataset_id, meta.get("format"), Path(root), files))

    file_path_str = meta.get("file_path")
    if isinstance(file_path_str, str) and file_path_str:
        file_path = Path(file_path_str)
        if file_path.exists():
            return DagnamDataset(meta, file_path.parent)

    raise FileNotFoundError(f"Dataset file not found for '{dataset_id}': file_path={file_path_str}")


#: The formats read as a table, and the file suffixes each is looked for under.
_TABLE_SUFFIXES = {
    "csv": (".csv",),
    "tsv": (".tsv",),
    "json": (".json", ".jsonl"),
    "jsonl": (".jsonl",),
}


def _table_meta(meta: JsonObject) -> JsonObject | None:
    """Return what a built-in table is loaded by, or ``None`` for a natively decoded dataset.

    A built-in dataset is loaded natively only when its ``format`` has a decoder.
    Any other is a table file, read like an upload: its ``format`` becomes the
    file's suffix.
    """
    from dagnam.data.loaders.system.decoders import DECODERS

    if str(meta.get("format")) in DECODERS:
        return None
    files = meta.get("files")
    entries = files if isinstance(files, list) else []
    listed = [entry.get("path") for entry in entries if isinstance(entry, dict)]
    for name in (*listed, meta.get("filename"), meta.get("file_path")):
        suffix = Path(name).suffix.lower().removeprefix(".") if isinstance(name, str) else ""
        if suffix in _TABLE_SUFFIXES:
            return {**meta, "format": suffix}
    return meta


def _listed_view(dataset_id: str, fmt: object, root: Path, files: Sequence[object]) -> Path:
    """Return a directory holding exactly the files the sidecar lists, linked from *root*.

    Loading searches its directory for data files, archives and class folders, so
    it is given one with nothing else in it.
    """
    names: set[str] = set()
    for entry in files:
        name = entry.get("path") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str)
            or not name
            # As Windows reads it, this also covers every POSIX absolute path.
            or PureWindowsPath(name).anchor
            or ".." in Path(name).parts
        ):
            raise ValueError(f"Unsafe file path in the sidecar of '{dataset_id}': {name!r}")
        if not (root / name).is_file():
            raise FileNotFoundError(f"Dataset file not found for '{dataset_id}': {root / name}")
        if not (root / name).resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Unsafe file path in the sidecar of '{dataset_id}': {name!r}")
        names.add(Path(name).as_posix())
    # A table is read from one file, so a second one would be silently left out.
    suffixes = _TABLE_SUFFIXES.get(str(fmt).lower(), ())
    if sum(name.lower().endswith(suffixes) for name in names) > 1:
        raise ValueError(f"The sidecar of '{dataset_id}' lists more than one data file.")
    return _link_folder(dataset_id, root.absolute(), tuple(sorted(names)))


@cache
def _link_folder(dataset_id: str, root: Path, names: tuple[str, ...]) -> Path:
    """Make the folder of links once per process, so an archive in it is extracted once.

    It is removed when the process exits; a killed process leaves it behind.
    """
    view = Path(tempfile.mkdtemp(prefix="dagnam-files-"))
    atexit.register(shutil.rmtree, view, ignore_errors=True)
    for name in names:
        link = view / name
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            # ponytail: symbolic links only; copy the files if a host cannot make them.
            link.symlink_to(root / name)
        except OSError as exc:
            raise DagnamError(
                f"Cannot link the files of dataset '{dataset_id}': {exc}. Server mode needs a "
                "filesystem and a user that may make symbolic links."
            ) from exc
    return view


def _validate_internal_dataset_id(dataset_id: str) -> None:
    raw = str(dataset_id)
    normalized = raw.replace("\\", "/")
    if raw in {"", ".", ".."} or "/" in normalized or ":" in raw or Path(raw).is_absolute():
        raise ValueError(f"Unsafe dataset_id for internal loading: {dataset_id!r}")


__all__ = ["load_dataset"]
