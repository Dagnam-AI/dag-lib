"""Held-out loss, and the distance between generated and real images.

``fid@1`` and ``kid@1`` take image features ``[images, width]`` (Inception's are
2048 wide): ``predictions`` from generated images, ``references`` from real ones.
The two sides may differ in count. ``sample_count`` is how many images the caller
is asked to generate; the scorer measures whatever it is given.

``held-out-loss@1`` takes each batch's mean loss as ``predictions`` and the number
of examples behind it as ``references``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dagnam.evaluation._base import (
    Outcome,
    Pooled,
    Scorer,
    integers,
    numbers,
    same_length,
)

KID_SUBSETS = 100
KID_SUBSET_SIZE = 1000

Values = NDArray[np.float64]
Counts = NDArray[np.int64]


def _losses(predictions: Any, references: Any) -> tuple[Values, Counts]:
    losses = numbers(predictions, "losses", ndim=1)
    counts = integers(references, "example counts", ndim=1)
    same_length(losses, counts)
    if (counts < 0).any():
        raise ValueError("an example count cannot be negative")
    return losses, counts


def held_out_loss(key: str, params: Mapping[str, Any]) -> Scorer:
    """The model's own loss on held-out data, weighted by each batch's examples."""

    def compute(losses: Values, counts: Counts) -> Outcome:
        total = int(counts.sum())
        if not total:
            raise ValueError(f"{key} needs at least one example")
        return float(losses @ counts) / total, total, None, None

    return Pooled(key, _losses, compute)


def _features(predictions: Any, references: Any) -> tuple[Values, Values]:
    generated = numbers(predictions, "generated features", ndim=2)
    real = numbers(references, "real features", ndim=2)
    if generated.shape[1] != real.shape[1]:
        raise ValueError(
            f"generated features are {generated.shape[1]} wide but real ones {real.shape[1]}"
        )
    return generated, real


def frechet_distance(key: str, params: Mapping[str, Any]) -> Scorer:
    """Frechet distance between Gaussians fitted to the two sets (Heusel et al. 2017)."""

    def compute(generated: Values, real: Values) -> Outcome:
        least = max(generated.shape[1], 2)
        if min(len(generated), len(real)) < least:
            raise ValueError(
                f"{key} needs at least {least} images on each side, "
                f"got {len(generated)} generated and {len(real)} real"
            )
        gap = generated.mean(axis=0) - real.mean(axis=0)
        first = np.atleast_2d(np.cov(generated, rowvar=False))
        second = np.atleast_2d(np.cov(real, rowvar=False))
        # The trace of the matrix square root is the sum of the roots of the eigenvalues,
        # which are real and not negative for two covariances, up to rounding.
        eigenvalues = np.linalg.eigvals(first @ second).real
        roots = np.sqrt(np.clip(eigenvalues, 0, None)).sum()
        value = float(gap @ gap + np.trace(first) + np.trace(second) - 2 * roots)
        return max(value, 0.0), len(generated), None, None

    return Pooled(key, _features, compute)


def _unbiased_mmd(x: Values, y: Values) -> float:
    """Squared MMD under the kernel ``(a.b / width + 1) ** 3``, between equal-sized sets."""
    size, width = x.shape
    within_x = (x @ x.T / width + 1) ** 3
    within_y = (y @ y.T / width + 1) ** 3
    within = within_x.sum() - np.trace(within_x) + within_y.sum() - np.trace(within_y)
    between = (x @ y.T / width + 1) ** 3
    return float(within / (size * (size - 1)) - 2 * between.mean())


def kernel_distance(key: str, params: Mapping[str, Any]) -> Scorer:
    """Kernel Inception distance (Binkowski et al. 2018): the mean over random subsets.

    A subset holds 1,000 images, or every image of the smaller side when that is
    fewer. The estimate is unbiased, so it can be slightly below 0.
    """
    seed: int = params["seed"]

    def compute(generated: Values, real: Values) -> Outcome:
        size = min(KID_SUBSET_SIZE, len(generated), len(real))
        if size < 2:
            raise ValueError(f"{key} needs at least 2 images on each side")
        # RandomState and this drawing order reproduce torch-fidelity for one seed.
        random = np.random.RandomState(seed)
        estimates = [
            _unbiased_mmd(
                generated[random.choice(len(generated), size, replace=False)],
                real[random.choice(len(real), size, replace=False)],
            )
            for _ in range(KID_SUBSETS)
        ]
        detail = {"std": float(np.std(estimates)), "subset_size": size, "subsets": KID_SUBSETS}
        return float(np.mean(estimates)), len(generated), None, detail

    return Pooled(key, _features, compute)
