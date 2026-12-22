"""The scorer table: what each key reads, what the data must offer, and its params."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
import math
from typing import Any, Literal

from dagnam.evaluation import classification, language, regression, text
from dagnam.evaluation._base import Score, Scorer


@dataclass(frozen=True)
class Param:
    """One typed scorer param with its inclusive bounds; a ``None`` default may stay unset."""

    name: str
    kind: Literal["int", "float"]
    default: float | None
    minimum: float
    maximum: float


@dataclass(frozen=True)
class Spec:
    """One row: ``factory`` takes the validated params and returns a fresh scorer."""

    factory: Callable[[Mapping[str, Any]], Scorer]
    output: str
    needs: tuple[str, ...]
    params: tuple[Param, ...] = ()


def _rows(
    output: str,
    needs: tuple[str, ...],
    makers: Mapping[str, Callable[[str, Mapping[str, Any]], Scorer]],
    *params: Param,
) -> dict[str, Spec]:
    return {key: Spec(partial(make, key), output, needs, params) for key, make in makers.items()}


_LABEL = ("class_scores", ("label",))

SCORERS: dict[str, Spec] = {
    **_rows(*_LABEL, classification.LABEL_SCORERS),
    **_rows(
        *_LABEL,
        {"top-k-accuracy@1": classification.top_k_accuracy},
        Param("k", "int", 5, 2, 100),
    ),
    **_rows(*_LABEL, {"log-loss@1": classification.log_loss, "roc-auc@1": classification.roc_auc}),
    **_rows(
        *_LABEL,
        {"ece@1": classification.expected_calibration_error},
        Param("bins", "int", 15, 2, 100),
    ),
    **_rows("number", ("target",), regression.SCORERS),
    **_rows("token_logprobs", ("text",), language.TOKEN_SCORERS),
    **_rows("token_logprobs", ("preference",), language.PREFERENCE_SCORERS),
    **_rows("text", ("reference",), text.SCORERS),
}


def _resolve(accepted: tuple[Param, ...], params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Every param of the row, defaults filled; ``ValueError`` names the one that is wrong."""
    given = dict(params or {})
    resolved: dict[str, Any] = {}
    for param in accepted:
        value = given.pop(param.name, param.default)
        if value is not None or param.default is not None:
            wanted = int if param.kind == "int" else (int, float)
            if isinstance(value, bool) or not isinstance(value, wanted):
                raise ValueError(f"param {param.name!r} must be of type {param.kind}")
            if not (param.minimum <= value <= param.maximum and math.isfinite(value)):
                raise ValueError(
                    f"param {param.name!r} must be from {param.minimum} to {param.maximum}"
                )
        resolved[param.name] = value
    if given:
        raise ValueError(f"unknown param(s): {', '.join(sorted(given))}")
    return resolved


def keys() -> list[str]:
    """Every scorer key, sorted."""
    return sorted(SCORERS)


def scorer(key: str, params: Mapping[str, Any] | None = None) -> Scorer:
    """A fresh scorer for ``key``.

    Raises:
        KeyError: ``key`` names no scorer.
        ValueError: a param is unknown, of the wrong type or out of bounds.
    """
    if key not in SCORERS:
        raise KeyError(f"unknown scorer {key!r}")
    spec = SCORERS[key]
    return spec.factory(_resolve(spec.params, params))


def score(
    key: str, predictions: Any, references: Any, params: Mapping[str, Any] | None = None
) -> Score:
    """Score one batch that holds everything."""
    built = scorer(key, params)
    built.update(predictions, references)
    return built.result()
