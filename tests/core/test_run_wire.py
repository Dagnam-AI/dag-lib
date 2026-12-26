"""Run wire bounds and required metadata."""

import json

import pytest

from dagnam._core.exceptions import ResponseError
from dagnam._core.run_wire import accumulate, batches, ending, signed_parts


def test_events_go_in_batches_of_at_most_100_and_one_mebibyte() -> None:
    events = [{"type": "heartbeat"} for _ in range(101)] + [
        {"type": "log", "message": "a" * 540000}
    ] * 2
    payloads = list(batches(events, None))
    assert [len(p["events"]) for p in payloads] == [100, 2, 1]
    assert all(len(json.dumps(p).encode()) <= 1048576 for p in payloads)
    with pytest.warns(UserWarning, match="over one MiB"):
        assert list(batches([{"type": "log", "message": "x" * 1048576}], None)) == []


def test_every_event_carries_its_own_timestamp_and_schema_version() -> None:
    [batch] = batches(
        [{"event_id": "e", "timestamp": "2026-01-01T00:00:00Z"}, {"type": "heartbeat"}], None
    )
    first, second = batch["events"]
    assert first["timestamp"] == "2026-01-01T00:00:00Z"
    assert second["timestamp"]
    assert first["schema_version"] == second["schema_version"] == "1"
    assert first["event_id"] != second["event_id"]


def test_bad_parts_and_status() -> None:
    with pytest.raises(ResponseError):
        signed_parts({"parts": [{"part_number": 0}]})
    with pytest.raises(ValueError):
        ending("running", None)


def test_a_failed_run_carries_its_exit_code() -> None:
    assert ending("failed", None, -9)["exit_code"] == -9
    assert ending("failed", None)["exit_code"] == 1
    assert ending("completed", None, 3) == {"status": "completed", "final_metrics": {}}


def test_the_counts_of_every_batch_are_added_up() -> None:
    total = accumulate({}, {"accepted": 1, "duplicates": 2})
    assert accumulate(total, {"duplicates": 3, "dropped_metrics": 1}) == {
        "accepted": 1,
        "duplicates": 5,
        "dropped_metrics": 1,
    }
