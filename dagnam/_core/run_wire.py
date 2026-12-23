"""Run credentials, bounded event batches and streaming upload metadata."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import secrets
from typing import Any
import uuid
import warnings

from dagnam._core.exceptions import AuthError, ResponseError
from dagnam._core.tar_stream import FileStream
from dagnam._core.transfer import Presigned, Source, parse_ticket
from dagnam._types import JsonObject, ensure_json_array, ensure_json_object

MAX_EVENTS = 100
MAX_BYTES = 1024 * 1024
# A platform run names its container. One name per process: a second name ends the run.
_INSTANCE = secrets.token_hex(8)


class RunCredential:
    """Scope a report credential to one job. Never fall back to the account key."""

    _run_auth: tuple[str, str] | None = None
    _instance: str | None = None

    def bind_run_token(self, job_id: str, token: str, *, platform: bool = False) -> None:
        if not token:
            raise AuthError("Missing run token")
        self._run_auth = (job_id, token)
        self._instance = _INSTANCE if platform else None

    def run_headers(self, job_id: str) -> dict[str, str]:
        auth = self._run_auth
        if not auth or auth[0] != job_id:
            raise AuthError("Mint a run token for this job before reporting")
        return {"Authorization": f"Bearer {auth[1]}", "Content-Type": "application/json"}


def stamp(event: dict[str, Any]) -> dict[str, Any]:
    """Fill *event* in place, so that sending the same dict again sends the same bytes."""
    if not event.get("timestamp"):
        event["timestamp"] = datetime.now(UTC).isoformat()
    if not event.get("event_id"):
        event["event_id"] = str(uuid.uuid4())
    event.setdefault("schema_version", "1")
    return event


def batches(
    events: list[dict], source: dict | None, instance: str | None = None
) -> Iterator[dict[str, Any]]:
    if source is None:
        try:
            version = metadata.version("dagnam")
        except metadata.PackageNotFoundError:
            version = "0+unknown"
        source = {"kind": "local_attach", "sdk_version": version}
    envelope: dict[str, Any] = {"source": source}
    if instance:
        envelope["instance"] = instance
    # requests uses the default JSON separators. HTTPX's compact encoding is no larger.
    overhead = len(json.dumps({**envelope, "events": []}))
    rows: list[dict] = []
    size = overhead
    for event in events:
        row = stamp(event)
        length = len(json.dumps(row, allow_nan=False))
        if length + overhead > MAX_BYTES:  # never accepted: waiting would block what follows
            warnings.warn("Dropped a training event over one MiB", stacklevel=2)
            continue
        if rows and (len(rows) == MAX_EVENTS or size + 2 + length > MAX_BYTES):
            yield {**envelope, "events": rows}
            rows = []
            size = overhead
        size += length + (2 if rows else 0)
        rows.append(row)
    if rows:
        yield {**envelope, "events": rows}


def accumulate(previous: dict | None, result: JsonObject) -> dict:
    if previous is None:
        return result
    return {
        **result,
        **{
            key: previous.get(key, 0) + result.get(key, 0)
            for key in ("accepted", "duplicates", "dropped_metrics")
        },
    }


def ending(status: str, error: str | None, exit_code: int = 1) -> JsonObject:
    if status == "completed":
        return {"status": status, "final_metrics": {}}
    if status == "failed":
        tail = error or ""
        return {"status": status, "phase": "train", "exit_code": exit_code, "output_tail": tail}
    raise ValueError("Expected completed or failed")


def signed_parts(body: JsonObject) -> list[tuple[int, Presigned]]:
    result: list[tuple[int, Presigned]] = []
    for item in ensure_json_array(body["parts"]):
        row = ensure_json_object(item)
        number = row.get("part_number")
        if type(number) is not int or number < 1:
            raise ResponseError(200, "Invalid part number")
        put = parse_ticket({"upload": {"id": str(number)}, "put": row.get("put")}).put
        assert put is not None  # parse_ticket refuses a ticket with neither a PUT nor parts
        result.append((number, put))
    return result


def artifact_body(path: Path) -> FileStream:
    """The file to upload, a link resolved first (``FileStream`` refuses to follow one)."""
    return FileStream(os.path.realpath(path))


class CheckpointBody:
    """Hash the bytes consumed by storage, restarting the digest on a PUT retry."""

    def __init__(self, source: Source) -> None:
        self.source = source
        self.digest = hashlib.sha256()

    def __len__(self) -> int:
        return len(self.source)

    def __iter__(self) -> Iterator[bytes]:
        self.digest = hashlib.sha256()
        for chunk in self.source:
            self.digest.update(chunk)
            yield chunk
