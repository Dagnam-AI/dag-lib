"""Embedding retrieval metrics, by cosine similarity.

For the pair scorers ``predictions`` are the anchor embeddings ``[rows, width]``
and ``references`` the positives of the same rows. Every anchor is ranked against
every positive of the whole set, and its own positive is the one relevant item.
For ``triplet-accuracy@1`` ``references`` is ``(positives, negatives)``.

A tie counts against the model: a positive as similar as the right one ranks
above it, so embeddings that are all alike score nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dagnam.evaluation._base import (
    Outcome,
    Pooled,
    Scorer,
    numbers,
    proportion,
    same_length,
)

BLOCK = 1024
"""Anchors ranked at once, so memory stays bounded."""
TIE = 1e-9
"""Similarities this close are a tie: equal vectors need not multiply to equal bits."""

Values = NDArray[np.float64]
Factory = Callable[[str, Mapping[str, Any]], Scorer]


def _unit(values: Any, name: str) -> Values:
    vectors = numbers(values, name, ndim=2)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError(f"{name} hold a zero vector, which has no direction")
    return vectors / lengths


def _matching(anchors: Values, others: Values) -> None:
    same_length(anchors, others)
    if anchors.shape != others.shape:
        raise ValueError(f"predictions have shape {anchors.shape} but references {others.shape}")


def _pairs(predictions: Any, references: Any) -> tuple[Values, Values]:
    anchors, positives = _unit(predictions, "anchors"), _unit(references, "positives")
    _matching(anchors, positives)
    return anchors, positives


def _ranks(anchors: Values, positives: Values) -> NDArray[np.int64]:
    """Where each anchor's own positive lands among all positives, 1 being first."""
    ranks: list[NDArray[np.int64]] = []
    for start in range(0, len(anchors), BLOCK):
        similarities = anchors[start : start + BLOCK] @ positives.T
        rows = np.arange(len(similarities))
        own = similarities[rows, start + rows]
        ranks.append((similarities >= own[:, None] - TIE).sum(axis=1))
    return np.concatenate(ranks)


def _cut_off(
    measure: Callable[[NDArray[np.int64], NDArray[np.bool_]], Outcome],
) -> Factory:
    def make(key: str, params: Mapping[str, Any]) -> Scorer:
        k: int = params["k"]

        def compute(anchors: Values, positives: Values) -> Outcome:
            ranks = _ranks(anchors, positives)
            value, count, interval, _ = measure(ranks, ranks <= k)
            return value, count, interval, {"k": min(k, len(ranks))}

        return Pooled(key, _pairs, compute)

    return make


def _recall(ranks: NDArray[np.int64], within: NDArray[np.bool_]) -> Outcome:
    return proportion(within)


def _reciprocal_rank(ranks: NDArray[np.int64], within: NDArray[np.bool_]) -> Outcome:
    return float(np.where(within, 1 / ranks, 0).mean()), len(ranks), None, None


def _ndcg(ranks: NDArray[np.int64], within: NDArray[np.bool_]) -> Outcome:
    # With one relevant item the ideal DCG is 1.
    return float(np.where(within, 1 / np.log2(ranks + 1), 0).mean()), len(ranks), None, None


PAIR_SCORERS = {
    "pair-recall@1": _cut_off(_recall),
    "mrr@1": _cut_off(_reciprocal_rank),
    "ndcg@1": _cut_off(_ndcg),
}


def _closer(predictions: Any, references: Any) -> tuple[NDArray[np.bool_]]:
    if len(references) != 2:
        raise ValueError("triplet references are (positives, negatives)")
    anchors = _unit(predictions, "anchors")
    positives = _unit(references[0], "positives")
    negatives = _unit(references[1], "negatives")
    _matching(anchors, positives)
    _matching(anchors, negatives)
    return ((anchors * positives).sum(axis=1) > (anchors * negatives).sum(axis=1) + TIE,)


def triplet_accuracy(key: str, params: Mapping[str, Any]) -> Scorer:
    """The share of rows whose anchor is closer to the positive than to the negative."""
    return Pooled(key, _closer, proportion)
