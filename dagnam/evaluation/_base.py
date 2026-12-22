"""The scorer interface and the pieces the metric modules share."""

from __future__ import annotations

from collections.abc import Callable, Sized
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Protocol

from dagnam_contracts.audit.scoring import wilson_interval
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

DETAIL_MAX = 16_384
"""Most bytes a result's ``detail`` may take when dumped as JSON."""


@dataclass(frozen=True)
class Score:
    """One metric over everything a scorer was fed.

    Attributes:
        key: The scorer's ``name@version``.
        value: The metric, always finite.
        sample_count: The units the value was computed over (rows, tokens or pixels).
        interval: A 95% Wilson interval, for proportions of independent rows only.
        detail: JSON-safe extras, at most :data:`DETAIL_MAX` bytes when dumped.
    """

    key: str
    value: float
    sample_count: int
    interval: tuple[float, float] | None = None
    detail: dict[str, Any] | None = None


class Scorer(Protocol):
    """Fed batch by batch with ``update``; ``result`` scores all of them together."""

    def update(self, predictions: Any, references: Any) -> None:
        """Add one batch."""
        ...

    def result(self) -> Score:
        """The score; ``ValueError`` when the metric is undefined for what was fed."""
        ...


Outcome = tuple[float, int, tuple[float, float] | None, dict[str, Any] | None]
"""``(value, sample_count, interval, detail)``."""


def finite_score(key: str, outcome: Outcome) -> Score:
    """A :class:`Score`, refusing a value that is infinite or not a number."""
    value, sample_count, interval, detail = outcome
    if not math.isfinite(value):
        raise ValueError(f"{key}: the value is not finite")
    return Score(key, float(value), int(sample_count), interval, detail)


def no_samples(key: str) -> ValueError:
    """The refusal for a result asked of a scorer that saw no sample."""
    return ValueError(f"{key}: no samples")


def proportion(hits: NDArray[np.bool_]) -> Outcome:
    """The share of independent rows that hit, with its Wilson interval."""
    successes, total = int(hits.sum()), len(hits)
    return successes / total, total, wilson_interval(successes, total), None


def numbers(values: Any, name: str, ndim: int | None = None) -> NDArray[np.float64]:
    """``values`` as finite floats, with ``ndim`` dimensions when given."""
    array = np.asarray(values, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), not {array.ndim}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} hold a value that is not finite")
    return array


def integers(values: Any, name: str, ndim: int | None = None) -> NDArray[np.int64]:
    """``values`` as integers, with ``ndim`` dimensions when given; floats are refused."""
    array = np.asarray(values)
    # An empty list arrives as float64, and holds nothing to refuse.
    if array.size and array.dtype.kind not in "iub":
        raise ValueError(f"{name} must be integers")
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), not {array.ndim}")
    return array.astype(np.int64)


def same_length(predictions: Sized, references: Sized) -> None:
    """Refuse two batches that do not pair up row by row."""
    if len(predictions) != len(references):
        raise ValueError(f"{len(predictions)} predictions but {len(references)} references")


class Pooled:
    """A scorer that keeps columns and computes once, over all of them.

    ``prepare`` checks one batch and reduces it to the columns the metric needs;
    ``compute`` turns the concatenated columns into an :data:`Outcome`.
    """

    def __init__(
        self,
        key: str,
        prepare: Callable[[Any, Any], tuple[NDArray[Any], ...]],
        compute: Callable[..., Outcome],
    ) -> None:
        self._key = key
        self._prepare = prepare
        self._compute = compute
        self._batches: list[tuple[NDArray[Any], ...]] = []

    def update(self, predictions: Any, references: Any) -> None:
        """Add one batch."""
        self._batches.append(self._prepare(predictions, references))

    def result(self) -> Score:
        """The metric over every batch."""
        columns = [np.concatenate(column) for column in zip(*self._batches, strict=True)]
        if not columns or not len(columns[0]):
            raise no_samples(self._key)
        return finite_score(self._key, self._compute(*columns))
