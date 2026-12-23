"""A metrics file the command rewrites is read again from its start."""

from __future__ import annotations

from pathlib import Path

import pytest

from dagnam.training_attach import MetricsJsonlTailer

_OLD = '{"step": 1, "run": "old"}\n{"step": 2, "run": "old"}\n'


@pytest.mark.parametrize(
    "steps",
    [[7], [7, 8, 9]],  # shorter than what was there, and already longer
)
def test_a_rewritten_file_loses_no_metrics(tmp_path: Path, steps: list[int]) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(_OLD, encoding="utf-8")
    tailer = MetricsJsonlTailer(path)
    assert list(tailer.read_available()) == []

    path.write_text("".join(f'{{"step": {step}}}\n' for step in steps), encoding="utf-8")

    assert [item["event"]["step"] for item in tailer.read_available()] == steps


def test_a_rewrite_drops_the_old_partial_line(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 1}\n{"step":', encoding="utf-8")
    tailer = MetricsJsonlTailer(path, replay=True)
    assert [item["event"]["step"] for item in tailer.read_available()] == [1]

    path.write_text("", encoding="utf-8")
    assert list(tailer.read_available()) == []
    path.write_text('{"step": 5}\n', encoding="utf-8")

    assert list(tailer.read_available()) == [{"offset": 0, "event": {"step": 5}}]


def test_a_start_past_the_end_reads_from_the_beginning(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 3}\n', encoding="utf-8")
    tailer = MetricsJsonlTailer(path, replay=True, start_offset=500)
    assert [item["event"]["step"] for item in tailer.read_available()] == [3]
