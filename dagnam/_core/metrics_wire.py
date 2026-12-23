"""Shape a logged metrics event into what the ingest endpoint accepts.

The endpoint refuses a whole request (422, terminal) over one unknown field or bad
value. Only the upload is reshaped: bad values travel as log text, and a traceback
is not uploaded at all. The log on disk keeps what the script reported. Any other
unknown key is sent as written, and refused.
"""

from __future__ import annotations

import math
from typing import Any, cast

_MESSAGE_LIMIT = 5000
_TEXT_LIMITS = {"category": 80, "technical_summary": 500, "level": 20}
_METRIC_NAME_LIMIT = 100
_METRICS_PER_EVENT = 256
_COUNTERS = ("epoch", "step", "total_epochs", "total_steps")  # never negative
_BYTE_COUNTS = ("gpu_memory_used", "gpu_memory_total", "memory_used", "memory_total")
_PERCENTS = ("gpu_utilization", "cpu_percent")


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _chunks(text: str) -> list[str]:
    return [text[i : i + _MESSAGE_LIMIT] for i in range(0, len(text), _MESSAGE_LIMIT)] or [""]


def wire_events(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the events to upload for one logged *event* (which has its ``event_id``)."""
    wire = dict(event)
    notes: list[tuple[str, str]] = []  # (level, text) for what no field can carry
    wire.pop("traceback", None)  # local paths and source lines: never leaves this machine

    for key in (*_COUNTERS, *_BYTE_COUNTS, *_PERCENTS):
        value = wire.get(key)
        if value is None:
            continue
        number = _finite(value)
        top = 100 if key in _PERCENTS else math.inf
        if number is None or not 0 <= number <= top:
            notes.append(("warning", f"{key}={wire.pop(key)} could not be sent"))
        elif not isinstance(value, int):
            wire[key] = number if key in _PERCENTS else int(number)
    for key, limit in _TEXT_LIMITS.items():
        if wire.get(key) is not None:
            wire[key] = str(wire[key])[:limit]

    sent = [wire]
    if wire.get("type") == "metric":
        metrics = wire.get("metrics")
        sendable: dict[str, float] = {}
        if isinstance(metrics, dict):
            for name, value in cast("dict[str, Any]", metrics).items():
                number = _finite(value)
                if number is None or len(name) > _METRIC_NAME_LIMIT:
                    notes.append(("warning", f"metric {name}={value} could not be sent"))
                else:
                    sendable[name] = number
        wire["metrics"] = sendable
        if not sendable or wire.get("epoch") is None or wire.get("step") is None:
            lost = {key: event.get(key) for key in ("epoch", "step", "metrics")}
            notes.append(("warning", f"metric event could not be sent: {lost}"))
            sent = []
        else:
            names = list(sendable)
            sent = [
                {**wire, "metrics": {n: sendable[n] for n in names[i : i + _METRICS_PER_EVENT]}}
                for i in range(0, len(names), _METRICS_PER_EVENT)
            ]
    elif wire.get("type") == "log" and wire.get("message") is not None:
        sent = [{**wire, "message": part} for part in _chunks(str(wire["message"]))]

    shared = {k: wire[k] for k in ("event_id", "timestamp", "schema_version") if k in wire}
    for level, text in notes:
        sent += [{**shared, "type": "log", "level": level, "message": p} for p in _chunks(text)]
    for index, item in enumerate(sent[1:], start=1):
        item["event_id"] = f"{event['event_id']}:{index}"
    return sent
