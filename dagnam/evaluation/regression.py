"""Regression metrics; ``predictions`` and ``references`` are number arrays ``[rows]``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dagnam.evaluation._base import Pooled, Scorer, numbers, same_length

Values = NDArray[np.float64]


def _batch(predictions: Any, references: Any) -> tuple[Values, Values]:
    predicted = numbers(predictions, "predictions", ndim=1)
    truth = numbers(references, "references", ndim=1)
    same_length(predicted, truth)
    return predicted, truth


def _mae(predicted: Values, truth: Values) -> float:
    return float(np.abs(predicted - truth).mean())


def _mse(predicted: Values, truth: Values) -> float:
    return float(np.square(predicted - truth).mean())


def _rmse(predicted: Values, truth: Values) -> float:
    return math.sqrt(_mse(predicted, truth))


def _r2(predicted: Values, truth: Values) -> float:
    # Checked on the values: a constant target's variance can round to a tiny non-zero.
    if not np.ptp(truth):
        raise ValueError("r2@1 is undefined for a constant target")
    spread = np.square(truth - truth.mean()).sum()
    return float(1 - np.square(predicted - truth).sum() / spread)


def _mape(predicted: Values, truth: Values) -> float:
    """A fraction (0.1 is 10%), as scikit-learn returns it."""
    if (truth == 0).any():
        raise ValueError("mape@1 is undefined for a zero target")
    return float(np.abs((predicted - truth) / truth).mean())


def _row(
    measure: Callable[[Values, Values], float],
) -> Callable[[str, Mapping[str, Any]], Scorer]:
    def make(key: str, params: Mapping[str, Any]) -> Scorer:
        return Pooled(key, _batch, lambda p, t: (measure(p, t), len(t), None, None))

    return make


SCORERS = {
    "mae@1": _row(_mae),
    "mse@1": _row(_mse),
    "rmse@1": _row(_rmse),
    "r2@1": _row(_r2),
    "mape@1": _row(_mape),
}
