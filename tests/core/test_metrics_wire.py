"""What the reporters write reaches the ingest endpoint in a shape it accepts."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest
from tests.typing_helpers import PytestMonkeyPatch

from dagnam._core.exceptions import APIError
from dagnam._core.metrics_uploader import run_upload_loop
from dagnam._core.metrics_wire import wire_events

# The endpoint's contract: unknown fields and anything past these limits are a 422.
_FIELDS = {
    *("event_id", "type", "timestamp", "schema_version", "epoch", "step", "total_epochs"),
    *("total_steps", "metrics", "level", "message", "category", "technical_summary"),
    *("gpu_utilization", "gpu_memory_used", "gpu_memory_total", "cpu_percent"),
    *("memory_used", "memory_total"),
}
_LIMITS = {"message": 5000, "category": 80, "technical_summary": 500, "level": 20, "event_id": 200}


def _refusal(event: dict[str, Any]) -> str | None:
    if unknown := set(event) - _FIELDS:
        return f"unknown fields {unknown}"
    for key, limit in _LIMITS.items():
        if event.get(key) is not None and len(event[key]) > limit:
            return f"{key} over {limit}"
    for key in ("epoch", "step", "total_epochs", "total_steps"):
        if event.get(key) is not None and not (isinstance(event[key], int) and event[key] >= 0):
            return f"{key} is not a count"
    for key in ("gpu_memory_used", "gpu_memory_total", "memory_used", "memory_total"):
        if event.get(key) is not None and not isinstance(event[key], int):
            return f"{key} is not an integer"
    if event["type"] == "metric":
        if event.get("epoch") is None or event.get("step") is None or not event["metrics"]:
            return "metric without epoch, step and metrics"
        if any(len(name) > 100 for name in event["metrics"]):
            return "metric name too long"
    return None


class _StrictSink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def send(self, events: list[dict[str, Any]]) -> None:
        for event in events:
            json.dumps(event, allow_nan=False)  # the transport refuses NaN and infinity
            if why := _refusal(event):
                raise APIError(422, why)
        self.events += events


def test_every_reporter_value_is_accepted_and_only_the_traceback_stays_local(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(path))
    import dagnam.training as training

    importlib.reload(training)
    training._reset()
    traceback = "Traceback (most recent call last):\n" + "x" * 8000 + "\nValueError: END"
    long_log = "y" * 11000 + "END"

    training.report_error("c" * 90, "boom", epoch=1, step=2, traceback=traceback)
    training.report_log("l" * 30, long_log)
    training.report_metric(0, 0, {"loss": float("nan"), "acc": 0.5, "m" * 120: 2.0})
    training.report_metric(0, -1, {"loss": 1.25})
    training.report_metric(0, 1, {})
    training.report_metric(None, 3, {"loss": 3.5})  # pyright: ignore[reportArgumentType] -- an unset counter
    training.report_metric(4, None, {"loss": 4.5})  # pyright: ignore[reportArgumentType] -- an unset counter
    training.report_progress(0, 1, -1, 10)
    training.report_system(gpu_utilization=float("inf"), gpu_memory_used=1234.5)  # pyright: ignore[reportArgumentType] -- what a script passing MB sends
    training._reset()
    sink = _StrictSink()

    run_upload_loop(path=path, job_id="run", sink=sink, should_continue=lambda: False, replay=True)

    ids = [event["event_id"] for event in sink.events]
    assert len(set(ids)) == len(ids)
    logs = [event for event in sink.events if event["type"] == "log"]
    # The traceback holds local paths and source lines: it stays on this machine.
    assert "Traceback" not in json.dumps(sink.events)
    assert "x" * 100 not in json.dumps(sink.events)
    assert [e["technical_summary"] for e in sink.events if e["type"] == "error"] == ["boom"]
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["traceback"] == traceback
    assert "".join(e["message"] for e in logs if e["level"] == "l" * 20) == long_log
    notes = " | ".join(e["message"] for e in logs if e["level"] == "warning")
    for lost in (
        "loss=nan",
        "m" * 120,
        "step=-1",
        "gpu_utilization=inf",
        "1.25",
        "'metrics': {}",
        "3.5",
        "4.5",
    ):
        assert lost in notes
    assert [e["metrics"] for e in sink.events if e["type"] == "metric"] == [{"acc": 0.5}]
    assert [e["gpu_memory_used"] for e in sink.events if e["type"] == "system"] == [1234]


@pytest.mark.parametrize(
    "event",
    [
        {"event_id": "run:0", "type": "metric", "epoch": 0, "step": 0, "metrics": {"loss": 0.5}},
        {"event_id": "run:0", "type": "log", "level": "info", "message": ""},
        {"event_id": "run:0", "type": "complete"},
    ],
)
def test_an_acceptable_event_is_sent_as_written(event: dict[str, Any]):
    assert wire_events(event) == [event]


@pytest.mark.parametrize("metrics", [[1], {"loss": "high"}, {"loss": None}])
def test_a_metric_with_nothing_numeric_is_reported_as_text(metrics: object):
    event = {"event_id": "run:0", "type": "metric", "epoch": 0, "step": 0, "metrics": metrics}

    sent = wire_events(event)

    assert sent[0]["event_id"] == "run:0"
    assert {e["type"] for e in sent} == {"log"}


def test_a_data_record_stays_in_the_log() -> None:
    # The ingest endpoint refuses a whole request over one unknown type: never upload it.
    record = {"event_id": "job:0", "type": "data", "position": 0, "rows": {}, "fingerprint": {}}
    assert wire_events(record) == []
