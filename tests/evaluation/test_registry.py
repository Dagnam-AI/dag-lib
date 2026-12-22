"""The scorer table, its params, and the behaviour every scorer shares."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from dagnam.evaluation import _registry, keys, score, scorer

KEYS = [
    "accuracy@1",
    "balanced-accuracy@1",
    "ece@1",
    "log-loss@1",
    "macro-f1@1",
    "macro-precision@1",
    "macro-recall@1",
    "mae@1",
    "mape@1",
    "mcc@1",
    "micro-f1@1",
    "mse@1",
    "r2@1",
    "rmse@1",
    "roc-auc@1",
    "top-k-accuracy@1",
    "weighted-f1@1",
]

# One batch each scorer of an output can score: predictions, references.
SAMPLES: dict[str, tuple[Any, Any]] = {
    "class_scores": (
        np.array([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [2.0, 0.0, 1.0], [0.0, 1.0, 3.0]]),
        np.array([0, 1, 2, 2]),
    ),
    "number": (np.array([1.0, 2.0, 4.0, 3.0]), np.array([1.5, 2.0, 3.0, 5.0])),
}


def sample(key: str) -> tuple[Any, Any]:
    return SAMPLES[_registry.SCORERS[key].output]


def test_every_key_of_the_contract_group_is_registered() -> None:
    assert keys() == KEYS


@pytest.mark.parametrize("key", KEYS)
def test_two_updates_equal_one_update_of_the_concatenation(key: str) -> None:
    predictions, references = sample(key)
    split = scorer(key)
    split.update(predictions[:2], references[:2])
    split.update(predictions[2:], references[2:])
    assert split.result() == score(key, predictions, references)


@pytest.mark.parametrize("key", KEYS)
def test_empty_update_result_raises_no_samples(key: str) -> None:
    with pytest.raises(ValueError, match="no samples"):
        scorer(key).result()
    predictions, references = sample(key)
    built = scorer(key)
    built.update(predictions[:0], references[:0])
    with pytest.raises(ValueError, match="no samples"):
        built.result()


@pytest.mark.parametrize("key", KEYS)
def test_mismatched_lengths_raise(key: str) -> None:
    predictions, references = sample(key)
    with pytest.raises(ValueError, match="predictions but"):
        scorer(key).update(predictions, references[:-1])


def test_score_is_scorer_update_result() -> None:
    predictions, references = sample("accuracy@1")
    built = scorer("accuracy@1")
    built.update(predictions, references)
    assert score("accuracy@1", predictions, references) == built.result()


def test_each_call_returns_a_fresh_scorer() -> None:
    predictions, references = sample("mae@1")
    scorer("mae@1").update(predictions, references)
    with pytest.raises(ValueError, match="no samples"):
        scorer("mae@1").result()


def test_unknown_key_names_the_key() -> None:
    with pytest.raises(KeyError, match="nothing@1"):
        scorer("nothing@1")


@pytest.mark.parametrize(
    ("key", "params", "message"),
    [
        ("accuracy@1", {"k": 2}, "unknown param"),
        ("top-k-accuracy@1", {"bins": 2}, "unknown param.*bins"),
        ("top-k-accuracy@1", {"k": 2.0}, "'k' must be of type int"),
        ("top-k-accuracy@1", {"k": True}, "'k' must be of type int"),
        ("top-k-accuracy@1", {"k": "2"}, "'k' must be of type int"),
        ("top-k-accuracy@1", {"k": None}, "'k' must be of type int"),
        ("ece@1", {"bins": 1000}, "'bins' must be from 2 to 100"),
    ],
)
def test_unknown_param_wrong_type_and_out_of_bounds_each_raise(
    key: str, params: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        scorer(key, params)


def test_defaults_are_filled() -> None:
    assert _registry._resolve(_registry.SCORERS["top-k-accuracy@1"].params, None) == {"k": 5}
    assert _registry._resolve(_registry.SCORERS["ece@1"].params, {}) == {"bins": 15}
    assert _registry._resolve((), None) == {}


def test_a_none_default_may_stay_unset() -> None:
    param = _registry.Param("cut", "float", None, 0.0, 1.0)
    assert _registry._resolve((param,), {"cut": None}) == {"cut": None}
    assert _registry._resolve((param,), {"cut": 1}) == {"cut": 1}
    with pytest.raises(ValueError, match="must be from"):
        _registry._resolve((param,), {"cut": float("nan")})
