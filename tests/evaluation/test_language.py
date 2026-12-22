"""Token log probability metrics from their definitions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from dagnam_contracts.audit.scoring import wilson_interval
import numpy as np
import pytest

from dagnam.evaluation import language, score

DATA = json.loads((Path(__file__).parent / "vectors" / "language.json").read_text(encoding="utf-8"))
KEYS = sorted([*language.TOKEN_SCORERS, *language.PREFERENCE_SCORERS])


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: c["key"])
def test_perplexity_bits_and_token_accuracy(case: dict[str, Any]) -> None:
    inputs = DATA["inputs"][case["input"]]
    result = score(case["key"], inputs["predictions"], inputs["references"])
    assert result.value == pytest.approx(case["value"])
    assert result.sample_count == len(inputs["references"])


def test_the_two_accuracies_carry_a_wilson_interval() -> None:
    assert score("token-accuracy@1", [-1.0, -1.0], [True, False]).interval == wilson_interval(1, 2)
    assert score("preference-accuracy@1", [-1.0], [-2.0]).interval == wilson_interval(1, 1)
    assert score("perplexity@1", [-1.0], [1]).interval is None


def test_preference_ties_are_wrong() -> None:
    assert score("preference-accuracy@1", [-2.0, -1.0], [-2.0, -3.0]).value == 0.5


def test_a_certain_token_may_round_a_hair_above_zero() -> None:
    assert score("perplexity@1", [1e-7], [1]).value == pytest.approx(1.0)


@pytest.mark.parametrize("key", ["perplexity@1", "bits-per-byte@1"])
def test_perplexity_with_no_tokens_raises(key: str) -> None:
    with pytest.raises(ValueError, match="no samples"):
        score(key, [], [])


def test_bits_per_byte_with_no_bytes_raises() -> None:
    with pytest.raises(ValueError, match="at least one byte"):
        score("bits-per-byte@1", [-1.0], [0])


def test_an_overflowing_perplexity_is_refused() -> None:
    with pytest.raises(ValueError, match="not finite"):
        score("perplexity@1", [-1000.0], [1])


@pytest.mark.parametrize("key", KEYS)
def test_mismatched_lengths_raise(key: str) -> None:
    references = [True] if key == "token-accuracy@1" else [1]
    with pytest.raises(ValueError, match="2 predictions but 1 references"):
        score(key, [-1.0, -1.0], references)


@pytest.mark.parametrize(
    ("key", "predictions", "references", "message"),
    [
        ("perplexity@1", [0.5], [1], "cannot be above 0"),
        ("perplexity@1", [math.nan], [1], "not finite"),
        ("perplexity@1", [-1.0], [-1], "cannot be negative"),
        ("perplexity@1", [-1.0], [1.5], "byte counts must be integers"),
        ("token-accuracy@1", [-1.0], [1], "list of booleans"),
        ("token-accuracy@1", [-1.0], np.array([[True]]), "list of booleans"),
        ("preference-accuracy@1", [[-1.0]], [-1.0], "1 dimension"),
    ],
)
def test_a_malformed_batch_raises(
    key: str, predictions: Any, references: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        score(key, predictions, references)
