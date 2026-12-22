"""Single-label classification metrics, defined as scikit-learn defines them.

``predictions`` is a ``[rows, classes]`` array of scores (logits or probabilities)
and ``references`` an integer array ``[rows]`` of class indices. The predicted
class is the highest score, the lowest index on a tie. A class average runs over
the classes that occur as a reference or a prediction, and a ratio with a zero
denominator counts as 0.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import math
from typing import Any

from dagnam_contracts.audit.scoring import wilson_interval
import numpy as np
from numpy.typing import NDArray

from dagnam.evaluation._base import (
    DETAIL_MAX,
    Outcome,
    Pooled,
    Score,
    Scorer,
    finite_score,
    integers,
    no_samples,
    numbers,
    proportion,
    same_length,
)

PER_CLASS_MAX = 200
CONFUSION_MAX = 50

Matrix = NDArray[np.int64]
"""Rows are reference classes, columns predicted classes."""


def _batch(predictions: Any, references: Any) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    scores = numbers(predictions, "class scores", ndim=2)
    labels = integers(references, "references", ndim=1)
    same_length(scores, labels)
    classes = scores.shape[1]
    if classes < 2:
        raise ValueError("class scores need at least 2 classes")
    if labels.size and (labels.min() < 0 or labels.max() >= classes):
        raise ValueError(f"a reference label is outside the {classes} classes")
    return scores, labels


def _probabilities(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Softmax each row that is not already a distribution."""
    already = (scores >= 0).all(axis=1) & (np.abs(scores.sum(axis=1) - 1) <= 1e-5)
    exponent = np.exp(scores - scores.max(axis=1, keepdims=True))
    return np.where(already[:, None], scores, exponent / exponent.sum(axis=1, keepdims=True))


class _Confusion:
    """Accumulates the confusion matrix the label metrics are read from."""

    def __init__(self, key: str, derive: Callable[[Matrix], Outcome]) -> None:
        self._key = key
        self._derive = derive
        self._matrix: Matrix | None = None

    def update(self, predictions: Any, references: Any) -> None:
        """Add one batch."""
        scores, labels = _batch(predictions, references)
        classes = scores.shape[1]
        if self._matrix is None:
            self._matrix = np.zeros((classes, classes), dtype=np.int64)
        elif len(self._matrix) != classes:
            raise ValueError(f"{classes} classes after batches of {len(self._matrix)}")
        np.add.at(self._matrix, (labels, scores.argmax(axis=1)), 1)

    def result(self) -> Score:
        """The metric over every batch."""
        if self._matrix is None or not self._matrix.sum():
            raise no_samples(self._key)
        return finite_score(self._key, self._derive(self._matrix))


def _per_class(
    matrix: Matrix,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``(precision, recall, f1)`` of every class."""
    hits = np.diag(matrix)
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    return (
        hits / np.maximum(predicted, 1),
        hits / np.maximum(support, 1),
        2 * hits / np.maximum(support + predicted, 1),
    )


def _observed(matrix: Matrix) -> NDArray[np.bool_]:
    return (matrix.sum(axis=0) + matrix.sum(axis=1)) > 0


def _accuracy(matrix: Matrix) -> Outcome:
    hits, total = int(np.trace(matrix)), int(matrix.sum())
    majority = int(matrix.sum(axis=1).max()) / total
    return hits / total, total, wilson_interval(hits, total), {"majority_class": majority}


def _class_detail(matrix: Matrix) -> dict[str, Any]:
    precision, recall, f1 = _per_class(matrix)
    support = matrix.sum(axis=1)
    rows = [
        {
            "label": int(c),
            "precision": round(float(precision[c]), 4),
            "recall": round(float(recall[c]), 4),
            "f1": round(float(f1[c]), 4),
            "support": int(support[c]),
        }
        for c in np.flatnonzero(_observed(matrix))[:PER_CLASS_MAX]
    ]
    detail: dict[str, Any] = {"per_class": rows}
    if len(matrix) <= CONFUSION_MAX:
        detail["confusion"] = matrix.tolist()
    while len(json.dumps(detail)) > DETAIL_MAX:
        if detail.pop("confusion", None) is None:
            rows.pop()
    return detail


def _macro_f1(matrix: Matrix) -> Outcome:
    value = float(_per_class(matrix)[2][_observed(matrix)].mean())
    return value, int(matrix.sum()), None, _class_detail(matrix)


def _micro_f1(matrix: Matrix) -> Outcome:
    # With one label per row every false positive is another class's false
    # negative, so micro-averaged F1 is the accuracy.
    total = int(matrix.sum())
    return int(np.trace(matrix)) / total, total, None, None


def _weighted_f1(matrix: Matrix) -> Outcome:
    total = int(matrix.sum())
    return float(_per_class(matrix)[2] @ matrix.sum(axis=1)) / total, total, None, None


def _macro_precision(matrix: Matrix) -> Outcome:
    value = float(_per_class(matrix)[0][_observed(matrix)].mean())
    return value, int(matrix.sum()), None, None


def _macro_recall(matrix: Matrix) -> Outcome:
    value = float(_per_class(matrix)[1][_observed(matrix)].mean())
    return value, int(matrix.sum()), None, None


def _balanced_accuracy(matrix: Matrix) -> Outcome:
    # Unlike macro recall, a class that is only ever predicted is left out.
    value = float(_per_class(matrix)[1][matrix.sum(axis=1) > 0].mean())
    return value, int(matrix.sum()), None, None


def _mcc(matrix: Matrix) -> Outcome:
    """The multiclass Matthews correlation (Gorodkin); 0 when either side is one class."""
    # Python integers: the products overflow int64 on a large split.
    truth = [int(n) for n in matrix.sum(axis=1)]
    predicted = [int(n) for n in matrix.sum(axis=0)]
    total = sum(truth)
    covariance = int(np.trace(matrix)) * total - sum(
        t * p for t, p in zip(truth, predicted, strict=True)
    )
    spread = (total**2 - sum(t * t for t in truth)) * (total**2 - sum(p * p for p in predicted))
    return (covariance / math.sqrt(spread) if spread else 0.0), total, None, None


def _labels(derive: Callable[[Matrix], Outcome]) -> Callable[[str, Mapping[str, Any]], Scorer]:
    def make(key: str, params: Mapping[str, Any]) -> Scorer:
        return _Confusion(key, derive)

    return make


LABEL_SCORERS = {
    "accuracy@1": _labels(_accuracy),
    "macro-f1@1": _labels(_macro_f1),
    "micro-f1@1": _labels(_micro_f1),
    "weighted-f1@1": _labels(_weighted_f1),
    "macro-precision@1": _labels(_macro_precision),
    "macro-recall@1": _labels(_macro_recall),
    "balanced-accuracy@1": _labels(_balanced_accuracy),
    "mcc@1": _labels(_mcc),
}


def top_k_accuracy(key: str, params: Mapping[str, Any]) -> Scorer:
    """The share of rows whose reference is among the ``k`` highest scores."""
    k: int = params["k"]

    def prepare(predictions: Any, references: Any) -> tuple[NDArray[Any]]:
        scores, labels = _batch(predictions, references)
        best = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return ((best == labels[:, None]).any(axis=1),)

    return Pooled(key, prepare, proportion)


def log_loss(key: str, params: Mapping[str, Any]) -> Scorer:
    """Mean negative log probability of the reference class, clipped as scikit-learn clips."""

    def prepare(predictions: Any, references: Any) -> tuple[NDArray[Any]]:
        scores, labels = _batch(predictions, references)
        eps = np.finfo(np.float64).eps
        chosen = _probabilities(scores)[np.arange(len(labels)), labels]
        return (-np.log(np.clip(chosen, eps, 1 - eps)),)

    def compute(losses: NDArray[np.float64]) -> Outcome:
        return float(losses.mean()), len(losses), None, None

    return Pooled(key, prepare, compute)


def _auc(scores: NDArray[np.float64], positive: NDArray[np.bool_]) -> float:
    """Area under the ROC curve as the Mann-Whitney statistic, ties given their mean rank."""
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    positives = int(positive.sum())
    negatives = len(positive) - positives
    above = float(ranks[positive].sum()) - positives * (positives + 1) / 2
    return above / (positives * negatives)


def roc_auc(key: str, params: Mapping[str, Any]) -> Scorer:
    """Macro one-vs-rest ROC AUC; like scikit-learn it needs every class to occur."""

    def prepare(predictions: Any, references: Any) -> tuple[NDArray[Any], ...]:
        scores, labels = _batch(predictions, references)
        return _probabilities(scores), labels

    def compute(scores: NDArray[np.float64], labels: NDArray[np.int64]) -> Outcome:
        classes = scores.shape[1]
        missing = int((np.bincount(labels, minlength=classes) == 0).sum())
        if missing:
            raise ValueError(
                f"{key} needs an example of every class; {missing} of {classes} have none"
            )
        areas = [_auc(scores[:, c], labels == c) for c in range(classes)]
        return sum(areas) / classes, len(labels), None, None

    return Pooled(key, prepare, compute)


def expected_calibration_error(key: str, params: Mapping[str, Any]) -> Scorer:
    """Gap between confidence and accuracy over ``bins`` equal bins ``(a, b]`` (Guo et al. 2017)."""
    bins: int = params["bins"]

    def prepare(predictions: Any, references: Any) -> tuple[NDArray[Any], ...]:
        scores, labels = _batch(predictions, references)
        probabilities = _probabilities(scores)
        return probabilities.max(axis=1), probabilities.argmax(axis=1) == labels

    def compute(confidence: NDArray[np.float64], correct: NDArray[np.bool_]) -> Outcome:
        edges = np.linspace(0, 1, bins + 1)
        index = np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, bins - 1)
        gaps = np.bincount(index, weights=correct - confidence, minlength=bins)
        return float(np.abs(gaps).sum()) / len(confidence), len(confidence), None, None

    return Pooled(key, prepare, compute)
