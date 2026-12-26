"""Label metrics against hand-computed and reference values, and their refusals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dagnam_contracts.audit.scoring import wilson_interval
import numpy as np
import pytest

from dagnam.evaluation import classification, score, scorer

VECTORS = Path(__file__).parent / "vectors"
DATA = json.loads((VECTORS / "classification.json").read_text(encoding="utf-8"))
OLD = json.loads((VECTORS / "old_platform.json").read_text(encoding="utf-8"))


def one_hot(labels: list[int], classes: int = 3) -> np.ndarray[Any, Any]:
    return np.eye(classes)[labels]


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: f"{c['key']}-{c['input']}")
def test_each_label_scorer_matches_its_vector(case: dict[str, Any]) -> None:
    inputs = DATA["inputs"][case["input"]]
    result = score(case["key"], inputs["predictions"], inputs["references"], case["params"])
    assert result.value == pytest.approx(case["value"])
    assert result.key == case["key"]
    assert result.sample_count == len(inputs["references"])


@pytest.mark.parametrize("case", OLD["cases"], ids=lambda c: c["name"])
def test_accuracy_and_macro_f1_match_the_old_platform_vectors(case: dict[str, Any]) -> None:
    predicted = one_hot(case["predictions"])
    for key in ("accuracy@1", "macro-f1@1"):
        assert score(key, predicted, case["references"]).value == pytest.approx(case[key])


def test_binary_and_multiclass_roc_auc_match() -> None:
    # Column 1 as the positive score gives 3 of 4 pairs ordered; column 0 mirrors it.
    scores = [[0.9, 0.1], [0.6, 0.4], [0.65, 0.35], [0.2, 0.8]]
    assert score("roc-auc@1", scores, [0, 0, 1, 1]).value == pytest.approx(0.75)


def test_roc_auc_gives_ties_half_credit() -> None:
    assert score("roc-auc@1", [[0.5, 0.5], [0.5, 0.5]], [0, 1]).value == pytest.approx(0.5)


def test_roc_auc_with_one_class_present_raises() -> None:
    with pytest.raises(ValueError, match="1 of 2 have none"):
        score("roc-auc@1", [[0.9, 0.1], [0.2, 0.8]], [0, 0])


def test_roc_auc_with_one_of_three_classes_absent_raises() -> None:
    with pytest.raises(ValueError, match="1 of 3 have none"):
        score("roc-auc@1", one_hot([0, 1]), [0, 1])


def test_logits_are_softmaxed_and_probabilities_left() -> None:
    # Softmax of [ln 3, 0] is [0.75, 0.25]; the probabilities are used as given.
    logits = score("log-loss@1", [[np.log(3), 0.0]], [0])
    probabilities = score("log-loss@1", [[0.75, 0.25]], [0])
    assert logits.value == pytest.approx(-np.log(0.75))
    assert probabilities.value == pytest.approx(-np.log(0.75))


def test_a_row_summing_to_one_with_a_negative_entry_is_a_logit_row() -> None:
    result = score("log-loss@1", [[2.0, -1.0]], [0])
    assert result.value == pytest.approx(np.log(1 + np.exp(-3.0)))


def test_log_loss_clips_a_certain_miss() -> None:
    result = score("log-loss@1", [[1.0, 0.0]], [1])
    assert result.value == pytest.approx(-np.log(np.finfo(np.float64).eps))


def test_ece_of_two_bins_nets_the_gaps_inside_a_bin() -> None:
    # Every confidence is above 0.5: |0.1 + 0.4 - 0.65 + 0.2| / 4.
    scores = [[0.9, 0.1], [0.6, 0.4], [0.65, 0.35], [0.2, 0.8]]
    assert score("ece@1", scores, [0, 0, 1, 1], {"bins": 2}).value == pytest.approx(0.0125)


def test_ece_puts_a_certain_answer_in_the_last_bin() -> None:
    assert score("ece@1", [[1.0, 0.0]], [1], {"bins": 2}).value == pytest.approx(1.0)


def test_top_k_breaks_ties_to_the_lower_class() -> None:
    tied = [[1.0, 1.0, 1.0]]
    assert score("top-k-accuracy@1", tied, [1], {"k": 2}).value == 1.0
    assert score("top-k-accuracy@1", tied, [2], {"k": 2}).value == 0.0


def test_top_k_bounds() -> None:
    assert score("top-k-accuracy@1", [[0.1, 0.9]], [0], {"k": 100}).value == 1.0
    for k in (1, 101):
        with pytest.raises(ValueError, match="'k' must be from 2 to 100"):
            scorer("top-k-accuracy@1", {"k": k})


def test_ece_bins_bounds() -> None:
    for bins in (1, 101):
        with pytest.raises(ValueError, match="'bins' must be from 2 to 100"):
            scorer("ece@1", {"bins": bins})


def test_the_proportions_carry_a_wilson_interval() -> None:
    predicted = one_hot([0, 0, 1])
    assert score("accuracy@1", predicted, [0, 0, 0]).interval == wilson_interval(2, 3)
    assert score("top-k-accuracy@1", predicted, [0, 0, 0], {"k": 2}).interval == wilson_interval(
        3, 3
    )
    assert score("macro-f1@1", predicted, [0, 0, 0]).interval is None


def test_accuracy_detail_holds_the_majority_class_share() -> None:
    assert score("accuracy@1", one_hot([1, 1, 1, 1]), [0, 0, 0, 1]).detail == {
        "majority_class": 0.75
    }


def test_balanced_accuracy_leaves_out_a_class_that_is_only_predicted() -> None:
    # Class 2 has no reference: macro recall averages it as 0, balanced accuracy does not.
    predicted = one_hot([0, 2])
    assert score("balanced-accuracy@1", predicted, [0, 1]).value == pytest.approx(0.5)
    assert score("macro-recall@1", predicted, [0, 1]).value == pytest.approx(1 / 3)
    assert score("macro-precision@1", predicted, [0, 1]).value == pytest.approx(1 / 3)


def test_one_class_only() -> None:
    predicted = one_hot([1, 1])
    assert score("macro-f1@1", predicted, [1, 1]).value == 1.0
    assert score("mcc@1", predicted, [1, 1]).value == 0.0
    assert score("balanced-accuracy@1", predicted, [1, 1]).value == 1.0


def test_detail_has_the_per_class_rows_and_the_matrix() -> None:
    detail = score("macro-f1@1", one_hot([0, 0]), [0, 1]).detail
    assert detail == {
        "per_class": [
            {"label": 0, "precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 1},
            {"label": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1},
        ],
        "confusion": [[1, 0, 0], [1, 0, 0], [0, 0, 0]],
    }


def test_detail_caps_at_200_classes_and_omits_a_large_matrix() -> None:
    labels = list(range(201))
    detail = score("macro-f1@1", np.eye(201), labels).detail
    assert detail is not None
    assert len(detail["per_class"]) == 200
    assert "confusion" not in detail
    assert "confusion" in (score("macro-f1@1", np.eye(50), list(range(50))).detail or {})
    assert "confusion" not in (score("macro-f1@1", np.eye(51), list(range(51))).detail or {})


def test_detail_over_the_bound_drops_the_matrix_first() -> None:
    detail = classification._class_detail(np.full((50, 50), 12345, dtype=np.int64))
    assert "confusion" not in detail
    assert len(detail["per_class"]) == 50
    assert len(json.dumps(detail)) <= 16_384


def test_detail_over_the_bound_then_drops_rows() -> None:
    labels = [c for c in range(200) for _ in range(3)]
    predicted = [(c + step) % 200 for c in range(200) for step in range(3)]
    detail = score("macro-f1@1", np.eye(200)[predicted], labels).detail
    assert detail is not None
    assert 0 < len(detail["per_class"]) < 200
    assert len(json.dumps(detail)) <= 16_384


def test_a_batch_with_another_class_count_raises() -> None:
    built = scorer("accuracy@1")
    built.update(np.eye(3), [0, 1, 2])
    with pytest.raises(ValueError, match="2 classes after batches of 3"):
        built.update(np.eye(2), [0, 1])


@pytest.mark.parametrize(
    ("scores", "labels", "message"),
    [
        ([[1.0], [1.0]], [0, 0], "at least 2 classes"),
        ([[0.1, 0.9]], [2], "outside the 2 classes"),
        ([[0.1, 0.9]], [-1], "outside the 2 classes"),
        ([[0.1, 0.9]], [0.5], "must be integers"),
        ([[0.1, 0.9]], [[0]], "1 dimension"),
        ([0.1, 0.9], [0, 1], "2 dimension"),
        ([[float("nan"), 0.9]], [0], "not finite"),
        ([[0.1, 0.9]], [0, 1], "1 predictions but 2 references"),
    ],
)
def test_a_malformed_batch_raises(scores: Any, labels: Any, message: str) -> None:
    for key in ("accuracy@1", "log-loss@1"):
        with pytest.raises(ValueError, match=message):
            score(key, scores, labels)
