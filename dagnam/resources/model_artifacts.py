"""Model registry uploads: push local files, or a training run's own output."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os
from pathlib import Path
import re
import time
import warnings

from dagnam._core.client import DagnamClient
from dagnam._core.client.models import check_artifact_format
from dagnam._core.exceptions import (
    APIError,
    ChecksumError,
    DagnamError,
    ModelError,
    TrainingStateError,
)
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject, ensure_json_array, ensure_json_object
from dagnam.data.cache import compute_file_checksum

_ARTIFACT_TYPE_BY_NAME: dict[str, str] = {
    "adapter_model.safetensors": "adapter",
    "adapter_config.json": "adapter",
    "tokenizer.json": "tokenizer",
    "tokenizer_config.json": "tokenizer",
    "special_tokens_map.json": "tokenizer",
    "config.json": "architecture_config",
    "README.md": "readme",
}


def _infer_artifact_type(path: Path) -> str:
    """Infer an artifact's registry type from its filename.

    Table-driven lookup via ``_ARTIFACT_TYPE_BY_NAME``, falling back to
    ``"weights"`` for anything unmatched — new filename patterns extend the
    table, never an ``if name == X`` branch chain.
    """
    return _ARTIFACT_TYPE_BY_NAME.get(path.name, "weights")


def _wait_for_verification(
    resolved: DagnamClient,
    version_id: str,
    *,
    timeout: float,
    poll: float,
    sleep: Callable[[float], None],
    now: Callable[[], float],
) -> None:
    """Poll until no artifact is ``pending``; a ``failed`` one is a ``ChecksumError``."""
    deadline = now() + timeout
    while True:
        page = resolved.list_model_version_artifacts(version_id)
        rows = [ensure_json_object(row) for row in ensure_json_array(page.get("items"))]
        failed = [
            str(r.get("logical_key")) for r in rows if r.get("verification_status") == "failed"
        ]
        if failed:
            raise ChecksumError(
                f"Model version {version_id}: storage did not receive the declared bytes of "
                f"{', '.join(failed)}; push them again to the draft."
            )
        if not any(r.get("verification_status") == "pending" for r in rows):
            return
        if now() >= deadline:
            raise ModelError(
                f"Model version {version_id}: artifacts are still being verified after "
                f"{timeout:.0f} s. The draft is kept; finalize it once they are verified."
            )
        sleep(poll)


def push(
    *,
    name: str,
    slug: str,
    description: str,
    files: Sequence[str],
    origin: str = "imported",
    license: str = "mit",
    visibility: str = "private",
    inspection_timeout: float = 600.0,
    poll_seconds: float = 3.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Create a registry entry + draft version, then upload, verify and finalize.

    Uploads every file in ``files`` as an artifact — each one's registry
    ``artifact_type`` is inferred from its filename — waits for the platform to
    verify them, and finalizes the version. Returns the finalized version
    (``status == "ready"``).

    With ``visibility="public"``: Class names from your data may be downloadable with this model.

    Raises:
        FileNotFoundError: a path in ``files`` does not exist. Checked, like the
            formats, names and sizes, before any request, so a typo never leaves
            an orphaned draft.
        ValueError: a pickle or HDF5 file (convert it first), an empty file, or a
            name with characters other than letters, digits, ``.``, ``_``, ``-``.
        ModelError: two files under one name, the platform refused a request, or
            verification did not finish in ``inspection_timeout`` seconds.
        ChecksumError: an artifact failed verification.
        UploadError: storage did not take a file.

    A failure after the draft version exists carries a note naming it; continue it with
    :func:`continue_push`.
    """
    keys = _checked_files(files)
    resolved = resolve_client(client, api_key, api_url)
    entry = resolved.create_model_entry(
        {"name": name, "slug": slug, "description": description, "visibility": visibility}
    )
    version = resolved.create_model_version(
        str(entry["id"]), {"origin": origin, "license": license}
    )
    return _fill_draft(
        resolved,
        str(version["id"]),
        keys,
        timeout=inspection_timeout,
        poll=poll_seconds,
        sleep=sleep,
        now=now,
    )


def continue_push(
    version_id: str,
    *,
    files: Sequence[str],
    inspection_timeout: float = 600.0,
    poll_seconds: float = 3.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Finish a draft version a failed :func:`push` left: upload what it lacks and finalize.

    Give the same ``files`` as the push. One the platform has verified is not sent again; one
    still unverified is, since nothing says whether all its bytes arrived. A version that is
    already published is returned as it is, when it holds those files.

    Raises:
        FileNotFoundError, ValueError, ChecksumError, UploadError: as :func:`push`.
        ModelError: as :func:`push`; or the draft also holds a file that ``files`` does not name,
            which finalizing would publish with the others; or different content under a name.
    """
    keys = _checked_files(files)
    resolved = resolve_client(client, api_key, api_url)
    version = resolved.get_model_version(version_id)
    page = resolved.list_model_version_artifacts(version_id)
    rows = [ensure_json_object(row) for row in ensure_json_array(page.get("items"))]
    wanted = {f"{kind}/{path.name}": (kind, path) for kind, path in keys}
    sent: set[str] = set()
    unnamed: list[str] = []
    for row in rows:
        key = str(row.get("logical_key"))
        if key not in wanted:
            unnamed.append(key)
        elif row.get("verification_status") == "verified":  # anything else is sent again
            if row.get("sha256") not in (None, compute_file_checksum(wanted[key][1])):
                raise ModelError(
                    f"Model version {version_id} already holds different content as {key}; "
                    "push a new version instead"
                )
            sent.add(key)
    missing = [item for key, item in wanted.items() if key not in sent]
    if version.get("status") == "ready":
        if missing:
            names = ", ".join(path.name for _, path in missing)
            raise ModelError(
                f"Model version {version_id} is already published without {names}; "
                "push a new version instead"
            )
        return version
    if unnamed:
        raise ModelError(
            f"Model version {version_id} also holds {', '.join(sorted(unnamed))}, which would be "
            "published too: name every file of the draft, or push a new version"
        )
    return _fill_draft(
        resolved,
        version_id,
        missing,
        timeout=inspection_timeout,
        poll=poll_seconds,
        sleep=sleep,
        now=now,
    )


def _checked_files(files: Sequence[str]) -> list[tuple[str, Path]]:
    """``(artifact type, path)`` per file; refused here, so a typo never leaves an orphaned draft."""
    paths = [Path(file_str) for file_str in files]
    for path in paths:
        check_artifact_format(path)
        if not path.is_file():
            raise FileNotFoundError(f"artifact file not found: {path}")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", path.name):
            raise ValueError(f"{path.name!r}: use only letters, digits, '.', '_' and '-'")
        if path.stat().st_size == 0:
            raise ValueError(f"{path.name} is empty")
    keys = [(_infer_artifact_type(path), path) for path in paths]
    if len({f"{kind}/{path.name}" for kind, path in keys}) != len(paths):
        raise ModelError("two files would be stored under one name; rename one")
    return keys


def _fill_draft(
    resolved: DagnamClient,
    version_id: str,
    keys: Sequence[tuple[str, Path]],
    *,
    timeout: float,
    poll: float,
    sleep: Callable[[float], None],
    now: Callable[[], float],
) -> JsonObject:
    """Upload, verify and finalize; whatever stops it, the error names the draft."""
    try:
        for kind, path in keys:
            resolved.upload_model_artifact(
                version_id, path, artifact_type=kind, logical_key=f"{kind}/{path.name}"
            )
        _wait_for_verification(
            resolved, version_id, timeout=timeout, poll=poll, sleep=sleep, now=now
        )
        return _finalize(resolved, version_id)
    except BaseException as exc:
        exc.add_note(
            f"Draft version {version_id} is kept: finish it with "
            f"dagnam.models.continue_push({version_id!r}, files=[...])."
        )
        raise


def _finalize(resolved: DagnamClient, version_id: str) -> JsonObject:
    try:
        return resolved.finalize_model_version(version_id)
    except APIError as exc:
        # A lost answer: asking again is refused once the version left draft, so read it instead.
        if exc.status_code != 0 and exc.status_code < 500:
            raise
        found = resolved.get_model_version(version_id)
        if found.get("status") != "ready":
            raise
        return found


def _check_held(resolved: DagnamClient, run_id: str, name: str, path: Path) -> None:
    """A verified artifact counts as this push only if it holds this file.

    The run token opens no read, so inside the job the two cannot be compared: that warns.
    """
    held: object = None
    try:
        version_id = resolved.get_training_job(run_id).get("model_version_id")
        if isinstance(version_id, str):
            rows = resolved.list_model_version_artifacts(version_id).get("items")
            held = next(
                (
                    row.get("sha256")
                    for row in map(ensure_json_object, ensure_json_array(rows))
                    if row.get("logical_key") == name
                ),
                None,
            )
    except DagnamError:
        held = None
    if not isinstance(held, str):
        warnings.warn(
            f"The run already holds a verified {name!r}, which could not be compared with "
            f"{path}: that earlier file is the one published.",
            stacklevel=3,
        )
    elif held.lower() != compute_file_checksum(path):
        raise ModelError(
            f"The run already holds different content as {name!r}, and a verified file cannot "
            "be replaced: nothing was published"
        )


# The platform publishes only once it has checked every file: ask again, about four minutes in all.
_FINALIZE_WAITS = (5, 10, 20, 30, 30, 30, 30, 30, 30)


def push_run_artifacts(
    *,
    files: Sequence[str],
    job_id: str | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Publish a training run's own output to the registry, from inside the run.

    The narrow counterpart to :func:`push`: the caller declares only the files it
    produced, and the platform derives the registry entry and version from the
    training job. Each file is one artifact, its type read from its name
    (``model.safetensors`` is the weights), so two files of one type are refused.

    ``job_id`` defaults to ``DAGNAM_JOB_ID``. Inside that job the resolved
    credential is the run token; otherwise a run token is minted for the job.
    A ``client`` you pass must already hold one.

    Safe to run again: a file the platform has already verified is skipped, and
    a published version is answered unchanged.

    Returns ``{"version_id", "status": "ready"}``.

    Raises:
        FileNotFoundError: a path in ``files`` does not exist, before any request.
        ValueError: a pickle or HDF5 file, before any request.
        ModelError: no job id, two files of one artifact type, or a file the run's recipe
            expects was never pushed.
        UploadError: storage did not take a file.
        AuthError: no usable run token.
        TrainingJobNotFoundError: no such job, or the run token opens nothing now.
        TrainingStateError: the job takes no artifacts.
        APIError: any other refusal, including a model still unverified after the waits.
    """
    paths = [Path(file_str) for file_str in files]
    for path in paths:
        check_artifact_format(path)
        if not path.is_file():
            raise FileNotFoundError(f"artifact file not found: {path}")

    run_id = job_id if job_id is not None else os.environ.get("DAGNAM_JOB_ID")
    if not run_id:
        raise ModelError(
            "no training job id: pass job_id=... or set DAGNAM_JOB_ID in the run's environment"
        )

    typed = {_infer_artifact_type(path): path for path in paths}
    if len(typed) != len(paths):
        raise ModelError("two files are the same artifact type; push one file of each type")

    resolved = resolve_client(client, api_key, api_url)
    if client is None:
        if run_id == os.environ.get("DAGNAM_JOB_ID"):
            resolved.bind_run_token(run_id, resolved.api_key)
        else:
            resolved.mint_run_token(run_id)

    for name, path in typed.items():
        try:
            resolved.upload_run_artifact(
                run_id, path, name=name, sha256=compute_file_checksum(path)
            )
        except TrainingStateError as exc:
            if exc.reason != "duplicate_artifact":
                raise
            _check_held(resolved, run_id, name, path)

    waits = iter(_FINALIZE_WAITS)
    while True:
        try:
            return resolved.finalize_run_artifacts(run_id)
        except APIError as exc:
            # A dropped connection and a server error are as worth asking again as "not yet".
            # The platform names ``artifacts`` for a file never pushed: waiting cannot help.
            if exc.status_code == 422 and exc.message == "artifacts":
                raise ModelError(
                    "a file this run's recipe expects was never pushed: name every expected "
                    "file in `files` and push again"
                ) from exc
            wait = next(waits, None)
            if wait is None or (exc.status_code not in (0, 422) and exc.status_code < 500):
                raise
        time.sleep(wait)


__all__ = ["continue_push", "push", "push_run_artifacts"]
