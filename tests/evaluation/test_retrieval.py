"""Embedding retrieval metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dagnam_contracts.audit.scoring import wilson_interval
import numpy as np
import pytest

from dagnam.evaluation import retrieval, score, scorer

DATA = json.loads(
    (Path(__file__).parent / "vectors" / "retrieval.json").read_text(encoding="utf-8")
)
IDS = [f"{c['key']}-{c['input']}-{c['params']}" for c in DATA["cases"]]


@pytest.mark.parametrize("case", DATA["cases"], ids=IDS)
def test_retrieval_scorers_match_their_vectors(case: dict[str, Any]) -> None:
    inputs = DATA["inputs"][case["input"]]
    result = score(case["key"], inputs["predictions"], inputs["references"], case["params"])
    assert result.value == pytest.approx(case["value"])


def test_k_larger_than_the_pool_is_clamped() -> None:
    vectors = np.eye(3)
    result = score("pair-recall@1", vectors, vectors, {"k": 1000})
    assert result.value == 1.0
    assert result.detail == {"k": 3}
    assert result.interval == wilson_interval(3, 3)
    assert score("mrr@1", vectors, vectors).interval is None


def test_a_tie_counts_against_the_model() -> None:
    alike = np.ones((4, 3))
    assert score("pair-recall@1", alike, alike, {"k": 3}).value == 0.0
    assert score("mrr@1", alike, alike).value == 0.25
    assert score("triplet-accuracy@1", alike, (alike, alike)).value == 0.0


def test_length_does_not_matter_to_cosine() -> None:
    assert (
        score("pair-recall@1", [[9.0, 0.0], [0.0, 0.1]], [[0.1, 0.0], [0.0, 7.0]], {"k": 1}).value
        == 1.0
    )


def test_blocks_equal_one_block(monkeypatch: pytest.MonkeyPatch) -> None:
    random = np.random.default_rng(3)
    anchors = random.normal(size=(2500, 8))
    positives = anchors + random.normal(0, 0.5, size=(2500, 8))
    blocked = score("mrr@1", anchors, positives)
    monkeypatch.setattr(retrieval, "BLOCK", 2500)
    whole = score("mrr@1", anchors, positives)
    assert blocked.value == pytest.approx(whole.value)
    assert blocked.sample_count == 2500


@pytest.mark.parametrize("k", [0, 1001])
def test_k_bounds(k: int) -> None:
    with pytest.raises(ValueError, match="'k' must be from 1 to 1000"):
        scorer("ndcg@1", {"k": k})


@pytest.mark.parametrize(
    ("predictions", "references", "message"),
    [
        (np.eye(2), np.eye(3), "2 predictions but 3 references"),
        (np.eye(2), np.ones((2, 3)), "have shape"),
        (np.zeros((2, 2)), np.eye(2), "anchors hold a zero vector"),
        (np.eye(2), np.zeros((2, 2)), "positives hold a zero vector"),
        (np.ones(2), np.ones(2), "2 dimension"),
    ],
)
def test_malformed_pairs_raise(predictions: Any, references: Any, message: str) -> None:
    for key in ("pair-recall@1", "mrr@1", "ndcg@1"):
        with pytest.raises(ValueError, match=message):
            score(key, predictions, references)


@pytest.mark.parametrize(
    ("references", "message"),
    [
        ((np.eye(2),), r"\(positives, negatives\)"),
        ((np.eye(2), np.eye(3)), "2 predictions but 3 references"),
        ((np.eye(3), np.eye(2)), "2 predictions but 3 references"),
        ((np.eye(2), np.zeros((2, 2))), "negatives hold a zero vector"),
    ],
)
def test_triplet_accuracy_refuses_malformed_references(references: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        score("triplet-accuracy@1", np.eye(2), references)
