"""Authenticated local training metrics attach/upload helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from dagnam._core._retry import TRANSIENT_STATUS
from dagnam._core.auth import get_api_key, get_api_url
from dagnam._core.client import DagnamClient
from dagnam._core.config import get_config_value
from dagnam._core.exceptions import APIError

DEFAULT_ATTACH_METRICS_PATH = "dagnam_metrics.jsonl"
_MARK_BYTES = 64  # how much of what was last read is compared to notice a rewritten file


class MetricsJsonlTailer:
    """Read complete JSONL events from a metrics file without losing partial lines."""

    def __init__(
        self, path: str | os.PathLike[str], *, replay: bool = False, start_offset: int = 0
    ) -> None:
        self.path = Path(path)
        self._offset = start_offset  # where a replay begins
        self._partial = b""
        self._mark = b""  # the bytes just before the offset
        if self.path.exists():
            if not replay:
                self._offset = self.path.stat().st_size
            with self.path.open("rb") as fh:
                fh.seek(max(0, self._offset - _MARK_BYTES))
                self._mark = fh.read(min(_MARK_BYTES, self._offset))

    def read_available(self) -> Iterator[dict[str, Any]]:
        """Yield newly available complete JSONL object events."""
        if not self.path.exists():
            return

        with self.path.open("rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            fh.seek(max(0, self._offset - len(self._mark)))
            # A command that opens the file with "w" leaves it shorter, or different where we
            # had read. ponytail: a rewrite with the same last bytes is read on as an append.
            if size < self._offset or fh.read(len(self._mark)) != self._mark:
                self._offset, self._partial, self._mark = 0, b"", b""
                fh.seek(0)
            data = fh.read()

        if not data:
            return

        base_offset = self._offset - len(self._partial)
        combined = self._partial + data
        self._partial = b""
        cursor = base_offset

        parts = combined.split(b"\n")
        complete_parts = parts[:-1]
        if parts[-1]:
            self._partial = parts[-1]
        else:
            self._partial = b""

        for raw_bytes in complete_parts:
            line_len = len(raw_bytes) + 1
            event_offset = cursor
            cursor += line_len
            if event_offset == 0:
                raw_bytes = raw_bytes.removeprefix(b"\xef\xbb\xbf")
            raw = raw_bytes.rstrip(b"\r").decode("utf-8", errors="replace")
            if not raw.strip():
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                sys.stderr.write(
                    f"Skipping malformed metrics JSONL line at offset {event_offset}\n"
                )
                continue
            if isinstance(event, dict):
                yield {"offset": event_offset, "event": event}
            else:
                sys.stderr.write(
                    f"Skipping non-object metrics JSONL line at offset {event_offset}\n"
                )

        self._offset = cursor + len(self._partial)
        self._mark = (self._mark + data)[-_MARK_BYTES:]


def resolve_attach_metrics_path(
    explicit: str | None = None,
    *,
    require_existing_source: bool = False,
) -> Path:
    """Resolve attach metrics path using CLI/env/config/default rules."""
    if explicit:
        return Path(explicit)

    env_path = os.environ.get("DAGNAM_METRICS_PATH")
    if env_path:
        return Path(env_path)

    config_path = get_config_value("training_metrics_path")
    if isinstance(config_path, str) and config_path:
        return Path(config_path)

    if require_existing_source:
        raise FileNotFoundError(
            "Metrics path is not configured. Run: dagnam training attach <job-id> "
            "--metrics-path ./dagnam_metrics.jsonl"
        )

    path = Path.cwd() / DEFAULT_ATTACH_METRICS_PATH
    sys.stdout.write(f"Using local metrics path: {path}\n")
    return path


def event_with_id(job_id: str, item: dict[str, Any]) -> dict[str, Any]:
    """Return an uploaded event with a stable file-offset identifier."""
    event = dict(item["event"])
    event.setdefault("event_id", f"{job_id}:{item['offset']}")
    return event


def _reporting_client(job_id: str) -> tuple[DagnamClient, Callable[[], DagnamClient] | None]:
    """A client holding the job's run token, and how to get a fresh one.

    Inside the job (``DAGNAM_JOB_ID``) the configured key is its run token;
    elsewhere one is minted, which the platform grants for a local run only.
    """
    key = get_api_key()
    client = DagnamClient(get_api_url(), key)
    if os.environ.get("DAGNAM_JOB_ID") == job_id:
        client.bind_run_token(job_id, key, platform=True)
        return client, None

    def mint() -> DagnamClient:
        client.mint_run_token(job_id)
        return client

    return mint(), mint


def run_training_attach(
    *,
    job_id: str,
    metrics_path: str | os.PathLike[str] | None,
    command: Sequence[str] | None = None,
    replay: bool = False,
    client: Any | None = None,
    poll_interval: float = 1.0,
    batch_size: int = 50,
    retry_initial_interval: float = 1.0,
    retry_max_interval: float = 30.0,
    max_pending: int = 10000,
    final_upload_attempts: int = 3,
    child_shutdown_timeout: float = 5.0,
) -> int:
    """Run an attach session, optionally launching a child training command.

    A ``client`` you pass must already hold the job's run token.
    """
    command = list(command or [])
    path = (
        Path(metrics_path)
        if metrics_path is not None
        else resolve_attach_metrics_path(None, require_existing_source=not command)
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    from dagnam._core.metrics_uploader import (
        HEARTBEAT_SECONDS,
        HTTPSink,
        UploadRetriesExhaustedError,
        run_upload_loop,
    )

    resolved_client, refresh_client = (client, None) if client else _reporting_client(job_id)
    sink = HTTPSink(resolved_client, job_id, refresh_client=refresh_client)
    process = None
    # Read before the command starts: what it writes before the tailer opens is its own.
    start_offset = path.stat().st_size if command and not replay and path.exists() else 0
    if command:
        env = dict(os.environ)
        env["DAGNAM_METRICS_PATH"] = str(path)
        env["DAGNAM_ATTACH_JOB_ID"] = job_id  # so its init() opens no run of its own
        process = subprocess.Popen(command, env=env)  # noqa: S603

    def wait_keeping_the_run_alive() -> int:
        # A refused batch ends metric reporting, not the run: keep saying it is alive.
        assert process is not None
        while True:
            try:
                return int(process.wait(timeout=HEARTBEAT_SECONDS))
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    sink.send([{"type": "heartbeat"}])

    def end_the_run(exit_code: int) -> None:
        # No idempotency key, so the client sends once; a repeat is safe, a run ends once.
        delay = retry_initial_interval
        attempt = 1
        while True:
            try:
                if not exit_code:  # no report yet means a pending run, which cannot complete
                    sink.send([{"type": "heartbeat"}])
                sink.end("failed" if exit_code else "completed", exit_code)
                return
            except Exception as exc:
                if isinstance(exc, APIError) and exc.status_code == 409:
                    sys.stderr.write(
                        f"Dagnam: the run is already marked as ended (exit code {exit_code}).\n"
                    )
                    return
                transient = isinstance(exc, APIError) and exc.status_code in TRANSIENT_STATUS
                if not transient or attempt >= final_upload_attempts:
                    sys.stderr.write(f"Dagnam: the run's ending was not recorded ({exc}).\n")
                    return
            time.sleep(delay)
            delay = min(delay * 2, retry_max_interval)
            attempt += 1

    def terminate_child() -> None:
        if process is None:
            return  # pragma: no cover -- unreachable: sole caller (L220) guards `process is not None`; `process` is assigned only at L147/151
        if sys.platform == "win32" and getattr(process, "pid", None) is not None:
            subprocess.run(  # noqa: S603
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],  # noqa: S607
                capture_output=True,
                check=False,
            )
            wait = getattr(process, "wait", None)
            if wait is not None:
                wait()
            return
        process.terminate()
        wait = getattr(process, "wait", None)
        if wait is None:
            return
        try:
            wait(timeout=child_shutdown_timeout)
        except TypeError:
            wait()
        except subprocess.TimeoutExpired:
            process.kill()
            wait()

    process_reaped = False
    try:
        if process is None:
            sys.stdout.write(
                f"Watching {path} for Dagnam training metrics. Press Ctrl+C to stop.\n"
            )
            run_upload_loop(
                path=path,
                job_id=job_id,
                sink=sink,
                should_continue=lambda: True,
                replay=replay,
                poll_interval=poll_interval,
                batch_size=batch_size,
                retry_initial_interval=retry_initial_interval,
                retry_max_interval=retry_max_interval,
                max_pending=max_pending,
                final_upload_attempts=final_upload_attempts,
            )
            return 0

        reporting_stopped = False
        try:
            run_upload_loop(
                path=path,
                job_id=job_id,
                sink=sink,
                should_continue=lambda: process.poll() is None,
                replay_existing=True,
                start_offset=start_offset,
                poll_interval=poll_interval,
                batch_size=batch_size,
                retry_initial_interval=retry_initial_interval,
                retry_max_interval=retry_max_interval,
                max_pending=max_pending,
                final_upload_attempts=final_upload_attempts,
            )
        except Exception as exc:  # reporting must never stop the command being reported on
            sys.stderr.write(
                f"Dagnam: reporting stopped ({str(exc) or type(exc).__name__}); "
                "the command keeps running.\n"
            )
            reporting_stopped = True
        exit_code = int(wait_keeping_the_run_alive() if reporting_stopped else process.wait())
        process_reaped = True
        # Inside the job the platform's runner ends the run, not this process.
        if os.environ.get("DAGNAM_JOB_ID") != job_id:
            end_the_run(exit_code)
        return exit_code
    except UploadRetriesExhaustedError:
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if process is not None and not process_reaped:
            terminate_child()
