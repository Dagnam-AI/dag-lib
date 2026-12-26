"""Regression metrics against reference values, and where they are undefined."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dagnam.evaluation import score

DATA = json.loads(
    (Path(__file__).parent / "vectors" / "regression.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: c["key"])
def test_mae_mse_rmse_r2_mape_match(case: dict[str, Any]) -> None:
    inputs = DATA["inputs"][case["input"]]
    result = score(case["key"], inputs["predictions"], inputs["references"])
    assert result.value == pytest.approx(case["value"])
    assert result.sample_count == len(inputs["references"])
    assert result.interval is None
    assert result.detail is None


def test_r2_can_be_negative() -> None:
    # Squared residuals 4 + 4 over a spread of 0.25 + 0.25.
    assert score("r2@1", [3.0, 0.0], [1.0, 2.0]).value == pytest.approx(-15.0)


@pytest.mark.parametrize("target", [[0.1, 0.1, 0.1], [5.0]])
def test_r2_of_a_constant_target_raises(target: list[float]) -> None:
    with pytest.raises(ValueError, match="constant target"):
        score("r2@1", [1.0] * len(target), target)


def test_mape_with_a_zero_target_raises() -> None:
    with pytest.raises(ValueError, match="zero target"):
        score("mape@1", [1.0, 1.0], [2.0, 0.0])


def test_a_value_that_overflows_is_refused() -> None:
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="not finite"):
        score("mse@1", [1e200], [0.0])


@pytest.mark.parametrize(
    ("predictions", "references", "message"),
    [
        ([[1.0]], [1.0], "predictions must have 1 dimension"),
        ([1.0], [[1.0]], "references must have 1 dimension"),
        ([float("inf")], [1.0], "not finite"),
        ([1.0, 2.0], [1.0], "2 predictions but 1 references"),
    ],
)
def test_a_malformed_batch_raises(predictions: Any, references: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        score("mae@1", predictions, references)
