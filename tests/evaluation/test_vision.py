"""Segmentation and reconstruction metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dagnam.evaluation import score, scorer

DATA = json.loads((Path(__file__).parent / "vectors" / "vision.json").read_text(encoding="utf-8"))
IDS = [f"{c['key']}-{c['input']}-{c['params']}" for c in DATA["cases"]]


@pytest.mark.parametrize("case", DATA["cases"], ids=IDS)
def test_vision_scorers_match_their_vectors(case: dict[str, Any]) -> None:
    inputs = DATA["inputs"][case["input"]]
    result = score(case["key"], inputs["predictions"], inputs["references"], case["params"])
    assert result.value == pytest.approx(case["value"])


def brute_ssim(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], data_range: float) -> float:
    """SSIM of one channel, window by window."""
    weights = np.array([math.exp(-((i - 5) ** 2) / 4.5) for i in range(11)])
    window = np.outer(weights, weights) / weights.sum() ** 2
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    values: list[float] = []
    for top in range(x.shape[0] - 10):
        for left in range(x.shape[1] - 10):
            a, b = x[top : top + 11, left : left + 11], y[top : top + 11, left : left + 11]
            mean_a, mean_b = float((window * a).sum()), float((window * b).sum())
            var_a = float((window * (a - mean_a) ** 2).sum())
            var_b = float((window * (b - mean_b) ** 2).sum())
            cov = float((window * (a - mean_a) * (b - mean_b)).sum())
            values.append(
                (2 * mean_a * mean_b + c1)
                * (2 * cov + c2)
                / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2))
            )
    return sum(values) / len(values)


@pytest.mark.parametrize("data_range", [1.0, 255.0])
def test_psnr_ssim_match_vector(data_range: float) -> None:
    random = np.random.default_rng(1)
    x = random.random((2, 3, 13, 12)) * data_range
    y = np.clip(x + random.normal(0, 0.1 * data_range, x.shape), 0, data_range)
    expected = [brute_ssim(x[n, c], y[n, c], data_range) for n in range(2) for c in range(3)]
    params = {"data_range": data_range}
    assert score("ssim@1", x, y, params).value == pytest.approx(sum(expected) / 6)
    mse = float(np.square(x - y).mean())
    assert score("psnr@1", x, y, params).value == pytest.approx(
        10 * math.log10(data_range**2 / mse)
    )


def test_identical_images_raise_for_psnr_and_give_one_for_ssim() -> None:
    images = np.random.default_rng(2).random((2, 1, 11, 11))
    with pytest.raises(ValueError, match="identical images"):
        score("psnr@1", images, images)
    assert score("ssim@1", images, images).value == pytest.approx(1.0)
    assert score("reconstruction-mse@1", images, images).value == 0.0


def test_reconstruction_counts_images() -> None:
    assert score("reconstruction-mse@1", np.zeros((3, 4)), np.ones((3, 4))).sample_count == 3


@pytest.mark.parametrize("data_range", [0, -1.0, float("inf"), float("nan")])
def test_data_range_must_be_above_zero(data_range: float) -> None:
    with pytest.raises(ValueError, match="'data_range' must be from"):
        scorer("psnr@1", {"data_range": data_range})


@pytest.mark.parametrize("shape", [(1, 11, 11), (1, 1, 10, 11), (1, 1, 11, 10)])
def test_ssim_needs_channels_first_images_as_large_as_its_window(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"\[images, channels, height, width\]"):
        score("ssim@1", np.zeros(shape), np.zeros(shape))


@pytest.mark.parametrize(
    ("predictions", "references", "message"),
    [
        (np.zeros((2, 3)), np.zeros((3, 2)), "have shape"),
        (np.zeros(3), np.zeros(3), r"\[images, ...\]"),
        (np.full((1, 2), np.nan), np.zeros((1, 2)), "not finite"),
    ],
)
def test_malformed_reconstructions_raise(predictions: Any, references: Any, message: str) -> None:
    for key in ("reconstruction-mse@1", "psnr@1", "ssim@1"):
        with pytest.raises(ValueError, match=message):
            score(key, predictions, references)


def test_ignore_index_is_dropped() -> None:
    result = score("pixel-accuracy@1", [[1, 0, 1]], [[1, 255, 0]], {"ignore_index": 255})
    assert result.value == 0.5
    assert result.sample_count == 1


def test_the_ignored_class_is_left_out_even_when_predicted() -> None:
    # Class 0 is ignored: predicting it is a miss for class 1, not a class of its own.
    params = {"ignore_index": 0}
    assert score("mean-iou@1", [0, 1], [1, 1], params).value == 0.5
    assert score("pixel-accuracy@1", [0, 1], [1, 1], params).value == 0.5


def test_a_class_absent_from_both_is_left_out() -> None:
    assert score("mean-iou@1", [0, 5], [0, 5]).value == 1.0


def test_batches_may_bring_new_classes_and_any_size() -> None:
    built = scorer("mean-iou@1")
    built.update([[0, 0]], [[0, 0]])
    built.update([3, 1, 1], [3, 1, 0])
    built.update([0], [0])
    # Class 0: 3 of 4; class 1: 1 of 2; class 3: 1 of 1.
    assert built.result().value == pytest.approx((3 / 4 + 1 / 2 + 1) / 3)


@pytest.mark.parametrize("key", ["mean-iou@1", "dice@1", "pixel-accuracy@1"])
def test_mask_scorers_count_images_not_pixels(key: str) -> None:
    built = scorer(key)
    built.update(np.zeros((2, 8, 8), int), np.zeros((2, 8, 8), int))
    built.update(np.zeros((3, 4, 4), int), np.zeros((3, 4, 4), int))
    assert built.result().sample_count == 5


def test_a_mask_batch_without_an_image_axis_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\[images, ...\]"):
        score("dice@1", 1, 1)


def test_every_pixel_ignored_is_no_sample() -> None:
    with pytest.raises(ValueError, match="no samples"):
        score("dice@1", [1], [2], {"ignore_index": 2})


@pytest.mark.parametrize("ignore_index", [-1, 65536])
def test_ignore_index_bounds(ignore_index: int) -> None:
    with pytest.raises(ValueError, match="'ignore_index' must be from 0 to 65535"):
        scorer("dice@1", {"ignore_index": ignore_index})


@pytest.mark.parametrize(
    ("predictions", "references", "message"),
    [
        ([[0, 1]], [0, 1], "have shape"),
        ([0.5], [0], "must be integers"),
        ([-1], [0], "from 0 to 65535"),
        ([0], [65536], "from 0 to 65535"),
    ],
)
def test_masks_of_different_shapes_raise(predictions: Any, references: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        score("mean-iou@1", predictions, references)
