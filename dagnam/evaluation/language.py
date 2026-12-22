"""Metrics read from a model's token log probabilities (natural logarithm).

======================  ===============================  =======================================
scorer                  predictions                      references
======================  ===============================  =======================================
``perplexity@1``        log probability of each token    UTF-8 bytes of each token
``bits-per-byte@1``     log probability of each token    UTF-8 bytes of each token
``token-accuracy@1``    log probability of each token    bool: was the top token the right one
``preference-accuracy@1``  summed log probability of the chosen  summed log probability of the rejected
======================  ===============================  =======================================
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dagnam.evaluation._base import (
    Outcome,
    Pooled,
    Scorer,
    integers,
    numbers,
    proportion,
    same_length,
)

Values = NDArray[np.float64]
Counts = NDArray[np.int64]


def _logprobs(values: Any) -> Values:
    logprobs = numbers(values, "log probabilities", ndim=1)
    # A hair above 0 is the rounding of a certain token.
    if (logprobs > 1e-6).any():
        raise ValueError("a log probability cannot be above 0")
    return logprobs


def _tokens(predictions: Any, references: Any) -> tuple[Values, Counts]:
    logprobs = _logprobs(predictions)
    sizes = integers(references, "byte counts", ndim=1)
    same_length(logprobs, sizes)
    if (sizes < 0).any():
        raise ValueError("a byte count cannot be negative")
    return logprobs, sizes


def _top_hits(predictions: Any, references: Any) -> tuple[NDArray[np.bool_]]:
    logprobs = _logprobs(predictions)
    hits = np.asarray(references)
    # Strictly booleans: byte counts passed here by mistake must not score.
    if hits.size and (hits.ndim != 1 or hits.dtype != bool):
        raise ValueError("references of token-accuracy@1 must be a list of booleans")
    same_length(logprobs, hits)
    return (hits.astype(bool),)


def _preferences(predictions: Any, references: Any) -> tuple[NDArray[np.bool_]]:
    chosen = numbers(predictions, "chosen log probabilities", ndim=1)
    rejected = numbers(references, "rejected log probabilities", ndim=1)
    same_length(chosen, rejected)
    return (chosen > rejected,)


def _perplexity(logprobs: Values, sizes: Counts) -> Outcome:
    with np.errstate(over="ignore"):
        value = float(np.exp(-logprobs.mean()))
    return value, len(logprobs), None, None


def _bits_per_byte(logprobs: Values, sizes: Counts) -> Outcome:
    total = int(sizes.sum())
    if not total:
        raise ValueError("bits-per-byte@1 needs at least one byte")
    return float(-logprobs.sum()) / (math.log(2) * total), len(logprobs), None, None


def _row(
    prepare: Callable[[Any, Any], tuple[NDArray[Any], ...]], compute: Callable[..., Outcome]
) -> Callable[[str, Mapping[str, Any]], Scorer]:
    def make(key: str, params: Mapping[str, Any]) -> Scorer:
        return Pooled(key, prepare, compute)

    return make


TOKEN_SCORERS = {
    "perplexity@1": _row(_tokens, _perplexity),
    "bits-per-byte@1": _row(_tokens, _bits_per_byte),
    "token-accuracy@1": _row(_top_hits, proportion),
}
"""Need the tokens themselves."""

PREFERENCE_SCORERS = {"preference-accuracy@1": _row(_preferences, proportion)}
"""A tie counts as wrong."""
