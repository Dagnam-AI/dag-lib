"""Shared JSONL tail, batch, and retry engine for training metrics."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import sys
import time
from typing import Any, Protocol

from dagnam._core.exceptions import APIError, AuthError, TrainingJobNotFoundError
from dagnam._core.metrics_wire import wire_events
from dagnam.training_attach import MetricsJsonlTailer, event_with_id

# The ingest endpoint's per-request limit; more is a 422, which is terminal.
MAX_EVENTS_PER_REQUEST = 100
# The platform fails a local run after three minutes without a report.
HEARTBEAT_SECONDS = 60.0


class Sink(Protocol):
    """Transport boundary for a batch of metric events."""

    def send(self, events: list[dict[str, Any]]) -> None: ...


class ListSink:
    """In-memory sink used by focused tests."""

    def __init__(self) -> None:
        self.batches: list[list[dict[str, Any]]] = []

    def send(self, events: list[dict[str, Any]]) -> None:
        if events:
            self.batches.append([dict(event) for event in events])


class HTTPSink:
    """Send batches through a configured ``DagnamClient``."""

    def __init__(
        self,
        client: Any,
        job_id: str,
        *,
        source: dict[str, Any] | None = None,
        refresh_client: Callable[[], Any] | None = None,
    ) -> None:
        self._client = client
        self._job_id = job_id
        self._source = source
        self._refresh_client = refresh_client

    def send(self, events: list[dict[str, Any]]) -> None:
        if events:
            self._with_token(lambda: self._send(events))

    def end(self, status: str, exit_code: int = 0) -> None:
        """Tell the platform how the run ended: ``completed`` or ``failed`` (with its code)."""
        code: dict[str, int] = {"exit_code": exit_code} if exit_code else {}
        self._with_token(lambda: self._client.end_run(self._job_id, status=status, **code))

    def _with_token(self, call: Callable[[], object]) -> None:
        try:
            call()
        except (AuthError, TrainingJobNotFoundError):
            # An expired run token is answered like a job that is not there.
            if self._refresh_client is None:
                raise
            self._client = self._refresh_client()
            call()

    def _send(self, events: list[dict[str, Any]]) -> None:
        """Send one batch with the current client."""
        if events:
            if self._source is None:
                self._client.upload_training_events(self._job_id, events)
            else:
                self._client.upload_training_events(self._job_id, events, source=self._source)


class UploadRetriesExhaustedError(Exception):
    """Final metric drain still has pending events after bounded retries."""


def is_terminal_upload_error(exc: Exception) -> bool:
    """Return whether retrying an upload cannot recover."""
    if isinstance(exc, (AuthError, TrainingJobNotFoundError)):
        return True
    return isinstance(exc, APIError) and 400 <= exc.status_code < 500 and exc.status_code != 429


def claim_log(path: str, job_id: str, offset: int) -> int:
    """Return where *job_id*'s lines begin in the log at *path*.

    The log's lines do not name their run, so ``<path>.job`` records who last wrote
    from where. The same job gets that position back (a restart re-sends what never
    arrived); any other job begins at *offset*, past every line it did not write.
    """
    marker = f"{path}.job"
    try:
        with open(marker, encoding="utf-8") as fh:
            claim = json.load(fh)
        start = claim["start"]
        if claim["job_id"] == job_id and type(start) is int and 0 <= start <= offset:
            return start
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass  # no usable marker: nothing earlier is known to be this job's
    try:
        with open(f"{marker}.tmp", "w", encoding="utf-8") as fh:
            json.dump({"job_id": job_id, "start": offset}, fh)
        os.replace(f"{marker}.tmp", marker)
    except OSError as exc:
        sys.stderr.write(
            f"Dagnam: could not write {marker} ({exc}); unsent metrics "
            "will not be re-sent after a restart.\n"
        )
    return offset


def run_upload_loop(
    *,
    path: str | os.PathLike[str],
    job_id: str,
    sink: Sink,
    should_continue: Callable[[], bool],
    replay: bool = False,
    replay_existing: bool = False,
    start_offset: int = 0,
    poll_interval: float = 1.0,
    batch_size: int = 50,
    retry_initial_interval: float = 1.0,
    retry_max_interval: float = 30.0,
    max_pending: int = 10000,
    final_upload_attempts: int = 3,
) -> int:
    """Tail complete JSONL events and upload batches until told to stop."""
    tailer = MetricsJsonlTailer(path, replay=replay or replay_existing, start_offset=start_offset)
    pending: list[dict[str, Any]] = []
    upload_backoff = retry_initial_interval
    overflow_warned = False
    sent = 0
    heartbeats = True
    last_sent = time.monotonic()

    def cap_pending() -> None:
        nonlocal overflow_warned
        overflow = len(pending) - max_pending
        if overflow <= 0:
            return
        del pending[:overflow]
        if not overflow_warned:
            overflow_warned = True
            sys.stderr.write(
                f"Dagnam metrics upload backlog exceeded {max_pending} events; "
                "dropping oldest events to bound memory while retries continue.\n"
            )

    def flush_once() -> bool:
        nonlocal sent, upload_backoff, heartbeats, last_sent
        while pending:
            batch = pending[:MAX_EVENTS_PER_REQUEST]
            try:
                sink.send(batch)
            except Exception as exc:
                if is_terminal_upload_error(exc):
                    if any(event.get("type") != "heartbeat" for event in batch):
                        raise
                    # A run that has ended takes no heartbeat; that is not a failure.
                    heartbeats = False
                    pending.clear()
                    return True
                sys.stderr.write(f"Failed to upload Dagnam training metrics; retrying: {exc}\n")
                if upload_backoff > 0:
                    time.sleep(upload_backoff)
                upload_backoff = min(
                    max(upload_backoff * 2, retry_initial_interval),
                    retry_max_interval,
                )
                return False
            last_sent = time.monotonic()
            sent += sum(event.get("type") != "heartbeat" for event in batch)
            del pending[: len(batch)]
            upload_backoff = retry_initial_interval
        return True

    def flush_final() -> bool:
        for _ in range(final_upload_attempts):
            if flush_once():
                return True
        return not pending

    def drain_once() -> None:
        for item in tailer.read_available():
            for event in wire_events(event_with_id(job_id, item)):
                pending.append(event)
                cap_pending()
                if len(pending) >= batch_size:
                    flush_once()

    if replay:
        drain_once()
        if not flush_final():
            raise UploadRetriesExhaustedError
        return sent

    try:
        while should_continue():
            drain_once()
            if heartbeats and not pending and time.monotonic() - last_sent >= HEARTBEAT_SECONDS:
                pending.append({"type": "heartbeat"})
            flush_once()
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        drain_once()
        flush_once()
        raise

    drain_once()
    if not flush_final():
        raise UploadRetriesExhaustedError
    return sent


def drain_jsonl_to_sink(
    *,
    path: str | os.PathLike[str],
    job_id: str,
    sink: Sink,
    replay: bool = True,
) -> int:
    """Drain existing JSONL content once."""
    return run_upload_loop(
        path=path,
        job_id=job_id,
        sink=sink,
        should_continue=lambda: False,
        replay=replay,
    )
