"""A stand-in for ``sacrebleu``, which the SDK does not depend on."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest


class FakeMetric:
    """Scores 100 for a corpus that equals its single reference stream, else 0."""

    def corpus_score(self, hypotheses: list[str], references: list[list[str]]) -> SimpleNamespace:
        (stream,) = references
        assert len(stream) == len(hypotheses)
        return SimpleNamespace(score=100.0 if hypotheses == stream else 0.0)

    def get_signature(self) -> SimpleNamespace:
        return SimpleNamespace(format=lambda: "fake|nrefs:1")


@pytest.fixture
def sacrebleu(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = ModuleType("sacrebleu.metrics")
    metrics.__dict__.update(BLEU=FakeMetric, CHRF=FakeMetric)
    monkeypatch.setitem(sys.modules, "sacrebleu.metrics", metrics)
