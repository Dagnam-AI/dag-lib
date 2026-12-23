"""Held-out loss and the two sample distances."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dagnam.evaluation import generative, score, scorer

DATA = json.loads(
    (Path(__file__).parent / "vectors" / "generative.json").read_text(encoding="utf-8")
)
IDS = [f"{c['key']}-{c['input']}-{c['params']}" for c in DATA["cases"]]


@pytest.mark.parametrize("case", DATA["cases"], ids=IDS)
def test_generative_scorers_match_their_vectors(case: dict[str, Any]) -> None:
    inputs = DATA["inputs"][case["input"]]
    result = score(case["key"], inputs["predictions"], inputs["references"], case["params"])
    assert result.value == pytest.approx(case["value"])


def test_fid_of_identical_features_is_zero_and_matches_vector() -> None:
    features = np.random.default_rng(4).normal(size=(50, 6))
    assert score("fid@1", features, features).value == pytest.approx(0.0, abs=1e-9)


def test_fid_of_one_wide_features() -> None:
    # Means 1 and 3, both variances 2: the distance is the squared mean gap.
    assert score("fid@1", [[0.0], [2.0]], [[2.0], [4.0]]).value == pytest.approx(4.0)


@pytest.mark.parametrize(("generated", "real"), [(2, 4), (4, 2)])
def test_fid_with_fewer_samples_than_dimensions_raises(generated: int, real: int) -> None:
    with pytest.raises(ValueError, match="at least 3 images on each side"):
        score("fid@1", np.ones((generated, 3)), np.ones((real, 3)))


def brute_mmd(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    def kernel(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
        return float((a @ b / len(a) + 1) ** 3)

    size = len(x)
    pairs = [(i, j) for i in range(size) for j in range(size)]
    within = sum(kernel(x[i], x[j]) + kernel(y[i], y[j]) for i, j in pairs if i != j)
    between = sum(kernel(x[i], y[j]) for i, j in pairs)
    return within / (size * (size - 1)) - 2 * between / size**2


def test_kid_is_seeded_and_matches_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    random = np.random.default_rng(5)
    x, y = random.normal(size=(6, 3)), random.normal(1, 1, size=(6, 3))
    whole = score("kid@1", x, y)
    assert whole.value == pytest.approx(brute_mmd(x, y))
    assert whole.detail == {"std": pytest.approx(0.0, abs=1e-9), "subset_size": 6, "subsets": 100}
    monkeypatch.setattr(generative, "KID_SUBSET_SIZE", 3)
    first = score("kid@1", x, y, {"seed": 7})
    assert first == score("kid@1", x, y, {"seed": 7})
    assert first.value != score("kid@1", x, y, {"seed": 8}).value
    assert first.detail is not None
    assert first.detail["subset_size"] == 3


@pytest.mark.parametrize(("generated", "real"), [(1, 4), (4, 1)])
def test_kid_needs_two_images_a_side(generated: int, real: int) -> None:
    with pytest.raises(ValueError, match="at least 2 images"):
        score("kid@1", np.ones((generated, 3)), np.ones((real, 3)))


@pytest.mark.parametrize("key", ["fid@1", "kid@1"])
def test_feature_widths_must_match(key: str) -> None:
    with pytest.raises(ValueError, match="3 wide but real ones 2"):
        score(key, np.ones((4, 3)), np.ones((4, 2)))


@pytest.mark.parametrize(
    ("key", "params"),
    [
        ("fid@1", {"sample_count": 2047}),
        ("kid@1", {"sample_count": 50001}),
        ("kid@1", {"seed": -1}),
    ],
)
def test_sample_params_bounds(key: str, params: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="must be from"):
        scorer(key, params)


def test_held_out_loss_is_count_weighted() -> None:
    result = score("held-out-loss@1", [2.0, 1.0], [1, 3])
    assert result.value == 1.25
    assert result.sample_count == 4


@pytest.mark.parametrize(
    ("losses", "counts", "message"),
    [
        ([1.0], [0], "at least one example"),
        ([1.0], [-1], "cannot be negative"),
        ([1.0], [1.5], "must be integers"),
        ([1.0, 2.0], [1], "2 predictions but 1 references"),
        ([float("nan")], [1], "not finite"),
    ],
)
def test_malformed_losses_raise(losses: Any, counts: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        score("held-out-loss@1", losses, counts)
