"""Segmentation and image reconstruction metrics.

Masks are integer class maps ``[images, ...]`` of equal shape, one element per
pixel. A pixel whose reference is ``ignore_index`` is dropped, and that class is
left out of a class mean, as is a class found in neither side. ``sample_count``
is the number of images.

Reconstructions are arrays ``[images, ...]`` of equal shape; ``ssim@1`` needs
``[images, channels, height, width]``. ``data_range`` is the distance between the
darkest and brightest value a pixel can take (1.0 for images in ``[0, 1]``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from dagnam.evaluation._base import (
    Outcome,
    Pooled,
    Score,
    Scorer,
    finite_score,
    integers,
    no_samples,
    numbers,
)

MASK_CLASS_MAX = 65_535
WINDOW = 11
SIGMA = 1.5

Counts = NDArray[np.int64]
Values = NDArray[np.float64]
Factory = Callable[[str, Mapping[str, Any]], Scorer]
MaskMetric = Callable[[Counts, Counts, Counts, NDArray[np.bool_]], float]


class _Masks:
    """Accumulates, per class, the pixels hit, referenced and predicted, and the images."""

    def __init__(self, key: str, derive: MaskMetric, ignore_index: int | None) -> None:
        self._key = key
        self._derive = derive
        self._ignore = ignore_index
        self._counts: Counts = np.zeros((3, 0), dtype=np.int64)
        self._images = 0

    def update(self, predictions: Any, references: Any) -> None:
        """Add one batch."""
        predicted = integers(predictions, "predictions")
        truth = integers(references, "references")
        if predicted.shape != truth.shape:
            raise ValueError(
                f"predictions have shape {predicted.shape} but references {truth.shape}"
            )
        if not truth.ndim:
            raise ValueError("a batch of masks must be [images, ...]")
        images = len(truth)
        keep = np.ones(truth.shape, dtype=bool) if self._ignore is None else truth != self._ignore
        predicted, truth = predicted[keep], truth[keep]
        both = np.concatenate([predicted, truth])
        if both.size and not (both.min() >= 0 and both.max() <= MASK_CLASS_MAX):
            raise ValueError(f"mask classes must be from 0 to {MASK_CLASS_MAX}")
        seen = self._counts.shape[1]
        size = max(seen, int(both.max(initial=-1)) + 1)
        batch = np.stack(
            [
                np.bincount(classes, minlength=size)
                for classes in (truth[predicted == truth], truth, predicted)
            ]
        )
        batch[:, :seen] += self._counts
        self._counts = batch
        self._images += images

    def result(self) -> Score:
        """The metric over every batch."""
        hits, truth, predicted = self._counts
        if not truth.sum():
            raise no_samples(self._key)
        scored = (truth + predicted) > 0
        if self._ignore is not None and self._ignore < len(scored):
            scored[self._ignore] = False
        value = self._derive(hits, truth, predicted, scored)
        return finite_score(self._key, (value, self._images, None, None))


def _mean_iou(hits: Counts, truth: Counts, predicted: Counts, scored: NDArray[np.bool_]) -> float:
    return float((hits[scored] / (truth + predicted - hits)[scored]).mean())


def _dice(hits: Counts, truth: Counts, predicted: Counts, scored: NDArray[np.bool_]) -> float:
    return float((2 * hits[scored] / (truth + predicted)[scored]).mean())


def _pixel_accuracy(
    hits: Counts, truth: Counts, predicted: Counts, scored: NDArray[np.bool_]
) -> float:
    return int(hits.sum()) / int(truth.sum())


def _masks(derive: MaskMetric) -> Factory:
    def make(key: str, params: Mapping[str, Any]) -> Scorer:
        return _Masks(key, derive, params["ignore_index"])

    return make


MASK_SCORERS = {
    "mean-iou@1": _masks(_mean_iou),
    "dice@1": _masks(_dice),
    "pixel-accuracy@1": _masks(_pixel_accuracy),
}


def _images(predictions: Any, references: Any) -> tuple[Values, Values]:
    rebuilt = numbers(predictions, "predictions")
    original = numbers(references, "references")
    if rebuilt.shape != original.shape:
        raise ValueError(f"predictions have shape {rebuilt.shape} but references {original.shape}")
    if rebuilt.ndim < 2:
        raise ValueError("reconstructions must be [images, ...]")
    return rebuilt, original


def _squared_errors(predictions: Any, references: Any) -> tuple[Values, Counts]:
    """Each image's summed squared error and its number of values."""
    rebuilt, original = _images(predictions, references)
    size = math.prod(rebuilt.shape[1:])
    errors = np.square(rebuilt - original).reshape(len(rebuilt), size).sum(axis=1)
    return errors, np.full(len(rebuilt), size, dtype=np.int64)


def reconstruction_mse(key: str, params: Mapping[str, Any]) -> Scorer:
    """Mean squared error over every value of every image."""

    def compute(errors: Values, sizes: Counts) -> Outcome:
        return float(errors.sum() / sizes.sum()), len(errors), None, None

    return Pooled(key, _squared_errors, compute)


def psnr(key: str, params: Mapping[str, Any]) -> Scorer:
    """Peak signal-to-noise ratio in dB, from the mean squared error of the whole set."""
    data_range: float = params["data_range"]

    def compute(errors: Values, sizes: Counts) -> Outcome:
        mse = float(errors.sum() / sizes.sum())
        if not mse:
            raise ValueError("identical images")
        return 20 * math.log10(data_range) - 10 * math.log10(mse), len(errors), None, None

    return Pooled(key, _squared_errors, compute)


def _window() -> Values:
    offsets = np.arange(WINDOW) - WINDOW // 2
    weights = np.exp(-(offsets**2) / (2 * SIGMA**2))
    return weights / weights.sum()


def _blur(images: Values) -> Values:
    """Gaussian-weighted mean of every window that lies wholly inside the image."""
    window = _window()
    across = sliding_window_view(images, WINDOW, axis=-1) @ window
    return sliding_window_view(across, WINDOW, axis=-2) @ window


def ssim(key: str, params: Mapping[str, Any]) -> Scorer:
    """Structural similarity (Wang et al. 2004), averaged over windows, channels and images."""
    data_range: float = params["data_range"]
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def prepare(predictions: Any, references: Any) -> tuple[Values]:
        x, y = _images(predictions, references)
        if x.ndim != 4 or min(x.shape[2:]) < WINDOW:
            raise ValueError(
                f"{key} needs [images, channels, height, width] with sides of at least {WINDOW}"
            )
        mean_x, mean_y = _blur(x), _blur(y)
        variance_x = _blur(x * x) - mean_x**2
        variance_y = _blur(y * y) - mean_y**2
        covariance = _blur(x * y) - mean_x * mean_y
        similarity = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
            (mean_x**2 + mean_y**2 + c1) * (variance_x + variance_y + c2)
        )
        return (similarity.mean(axis=(1, 2, 3)),)

    def compute(values: Values) -> Outcome:
        return float(values.mean()), len(values), None, None

    return Pooled(key, prepare, compute)
