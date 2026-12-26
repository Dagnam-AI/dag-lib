"""Scores of generated text against a reference; both sides are lists of strings.

"Normalized" is :func:`dagnam_contracts.audit.scoring.normalize_label` (casefolded,
surrounding punctuation dropped), then split on whitespace. ``wer@1`` and ``cer@1``
compare the text as it is. ``bleu@1`` and ``chrf@1`` are sacrebleu's corpus scores
with its defaults, on its 0 to 100 scale, and need the ``sacrebleu`` package.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import importlib
from typing import Any

from dagnam_contracts.audit.scoring import modal_keys, normalize_label, score_json
import numpy as np
from numpy.typing import NDArray

from dagnam.evaluation._base import Outcome, Pooled, Scorer, proportion, same_length

Texts = NDArray[np.object_]
Factory = Callable[[str, Mapping[str, Any]], Scorer]


def _texts(values: Any, name: str) -> Texts:
    if isinstance(values, str) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{name} must be a list of strings")
    return np.asarray(values, dtype=object)


def _batch(predictions: Any, references: Any) -> tuple[Texts, Texts]:
    predicted, truth = _texts(predictions, "predictions"), _texts(references, "references")
    same_length(predicted, truth)
    return predicted, truth


def _words(text: str) -> list[str]:
    return normalize_label(text).split()


def _codes(a: Sequence[str], b: Sequence[str]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Both sequences over one integer vocabulary, so they compare as arrays."""
    vocabulary: dict[str, int] = {}
    first, second = (
        np.array([vocabulary.setdefault(u, len(vocabulary)) for u in units], dtype=np.int64)
        for units in (a, b)
    )
    return first, second


def _edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance, one row of the table per unit of ``a``."""
    first, second = _codes(a, b)
    positions = np.arange(len(second) + 1)
    row = positions
    for i, unit in enumerate(first, 1):
        step = np.minimum(row[1:] + 1, row[:-1] + (second != unit))
        # The running minimum of (cost - position) applies every insertion at once.
        row = np.minimum.accumulate(np.concatenate(([i], step)) - positions) + positions
    return int(row[-1])


def _common_subsequence(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence."""
    first, second = _codes(a, b)
    row = np.zeros(len(second) + 1, dtype=np.int64)
    for unit in first:
        row[1:] = np.maximum.accumulate(np.where(second == unit, row[:-1] + 1, row[1:]))
    return int(row[-1])


def _exact_match(predictions: Texts, references: Texts) -> Outcome:
    hits = [
        normalize_label(p) == normalize_label(r)
        for p, r in zip(predictions, references, strict=True)
    ]
    return proportion(np.array(hits, dtype=bool))


def _row_token_f1(prediction: str, reference: str) -> float:
    """SQuAD's token F1: two empty answers agree, one empty answer does not."""
    predicted, truth = _words(prediction), _words(reference)
    if not predicted or not truth:
        return float(predicted == truth)
    common = sum((Counter(predicted) & Counter(truth)).values())
    return 2 * common / (len(predicted) + len(truth))


def _row_rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F-measure; 0 when either side is empty, as ``rouge-score`` has it."""
    predicted, truth = _words(prediction), _words(reference)
    if not predicted or not truth:
        return 0.0
    return 2 * _common_subsequence(predicted, truth) / (len(predicted) + len(truth))


def _mean_of_rows(row: Callable[[str, str], float]) -> Callable[[Texts, Texts], Outcome]:
    def compute(predictions: Texts, references: Texts) -> Outcome:
        values = [row(p, r) for p, r in zip(predictions, references, strict=True)]
        return sum(values) / len(values), len(values), None, None

    return compute


def _error_rate(units: Callable[[str], list[str]]) -> Callable[[Texts, Texts], Outcome]:
    """Edits over reference length, both summed over the corpus."""

    def compute(predictions: Texts, references: Texts) -> Outcome:
        errors = total = 0
        for prediction, reference in zip(predictions, references, strict=True):
            truth = units(reference)
            errors += _edit_distance(units(prediction), truth)
            total += len(truth)
        if not total:
            raise ValueError("an error rate is undefined for empty references")
        return errors / total, len(references), None, None

    return compute


def _plain(compute: Callable[[Texts, Texts], Outcome]) -> Factory:
    def make(key: str, params: Mapping[str, Any]) -> Scorer:
        return Pooled(key, _batch, compute)

    return make


def _sacrebleu(metric_name: str) -> Factory:
    def make(key: str, params: Mapping[str, Any]) -> Scorer:
        try:
            # An optional run-time dependency of these two scorers, so not hoisted.
            metrics = importlib.import_module("sacrebleu.metrics")
        except ImportError as error:
            raise RuntimeError(f"{key} needs the sacrebleu package") from error

        def compute(predictions: Texts, references: Texts) -> Outcome:
            metric = getattr(metrics, metric_name)()
            result = metric.corpus_score(predictions.tolist(), [references.tolist()])
            detail = {"signature": metric.get_signature().format()}
            return float(result.score), len(predictions), None, detail

        return Pooled(key, _batch, compute)

    return make


def _tool_call_match(predictions: Texts, references: Texts) -> Outcome:
    truth = references.tolist()
    agreement = score_json(predictions.tolist(), truth, modal_keys(truth))
    if agreement.metric != "tool_call":
        raise ValueError("tool-call-match@1 needs references that are tool calls")
    return agreement.value, agreement.n, agreement.ci95, None


def _json_field_f1(predictions: Texts, references: Texts) -> Outcome:
    truth = references.tolist()
    keys = modal_keys(truth)
    agreement = score_json(predictions.tolist(), truth, keys)
    if agreement.metric != "field_f1" or not keys:
        raise ValueError("json-field-f1@1 needs references that are JSON objects, not tool calls")
    detail = {
        "field_precision": agreement.field_precision,
        "field_recall": agreement.field_recall,
    }
    return agreement.value, agreement.n, agreement.ci95, detail


SCORERS: dict[str, Factory] = {
    "exact-match@1": _plain(_exact_match),
    "token-f1@1": _plain(_mean_of_rows(_row_token_f1)),
    "rouge-l@1": _plain(_mean_of_rows(_row_rouge_l)),
    "bleu@1": _sacrebleu("BLEU"),
    "chrf@1": _sacrebleu("CHRF"),
    "wer@1": _plain(_error_rate(str.split)),
    "cer@1": _plain(_error_rate(list)),
    "tool-call-match@1": _plain(_tool_call_match),
    "json-field-f1@1": _plain(_json_field_f1),
}
