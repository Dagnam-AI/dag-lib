"""Every framework reads an image folder alike: pixels from 0 to 1, at the height and width asked."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dagnam.data.dataset import DagnamDataset
from dagnam.data.loaders.image_folder import (
    create_flax_dataset,
    create_pytorch_loader,
    create_tensorflow_dataset,
)

#: One colour, and the values its three channels have on the scale of 0 to 1.
COLOUR = (255, 51, 0)
WANTED = [1.0, 0.2, 0.0]


#: A size that is not square, as ``(height, width)``.
WIDE = (2, 6)


def _pictures(root: Path, halves: bool) -> list[tuple[Path, int]]:
    """A PNG in each of two class folders under ``root``.

    It is 4 wide and 4 high in one colour; with ``halves`` it is 12 wide and 2 high, its top
    row white and its bottom row black, which shows which way up and which way round it is read.
    """
    image = pytest.importorskip("PIL.Image")
    picture = image.new("RGB", (12, 2) if halves else (4, 4), COLOUR)
    if halves:
        picture.paste((255, 255, 255), (0, 0, 12, 1))
        picture.paste((0, 0, 0), (0, 1, 12, 2))
    samples: list[tuple[Path, int]] = []
    for label, name in enumerate(("cat", "dog")):
        path = root / name / "0.png"
        path.parent.mkdir(parents=True)
        picture.save(path, "PNG")
        samples.append((path, label))
    return samples


def _dataset(
    tmp_path: Path, source: str, halves: bool = False
) -> tuple[DagnamDataset, list[tuple[Path, int]] | None]:
    """An image folder without splits, one with them, or the files a pool hands the loader."""
    root = tmp_path / "data"
    samples = _pictures(root / "train" if source == "split" else root, halves)
    dataset = DagnamDataset(
        {
            "id": "img1",
            "name": "img",
            "format": "image_folder",
            "dataset_type": "image",
            "num_samples": 2,
            "num_classes": 2,
        },
        root,
    )
    return dataset, samples if source == "pooled" else None


def _first_tensorflow_batch(
    tmp_path: Path,
    source: str,
    map_fn: Callable[..., object] | None = None,
    image_size: tuple[int, int] = (4, 4),
) -> Any:
    pytest.importorskip("tensorflow")
    dataset, samples = _dataset(tmp_path, source, halves=image_size == WIDE)
    batches: Any = create_tensorflow_dataset(
        dataset,
        split="train",
        batch_size=2,
        shuffle=False,
        val_ratio=0.0,
        test_ratio=0.0,
        image_size=image_size,
        map_fn=map_fn,
        samples=samples,
    )
    return next(iter(batches))[0].numpy()


SOURCES = ("unsplit", "split", "pooled")


def _first_pytorch_batch(tmp_path: Path, source: str, image_size: tuple[int, int] = (4, 4)) -> Any:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    dataset, samples = _dataset(tmp_path, source, halves=image_size == WIDE)
    loader: Any = create_pytorch_loader(
        dataset,
        split="train",
        batch_size=2,
        num_workers=0,
        shuffle=False,
        val_ratio=0.0,
        test_ratio=0.0,
        image_size=image_size,
        samples=samples,
    )
    return next(iter(loader))[0].numpy()


def _first_flax_batch(tmp_path: Path, source: str, image_size: tuple[int, int] = (4, 4)) -> Any:
    pytest.importorskip("jax")
    dataset, samples = _dataset(tmp_path, source, halves=image_size == WIDE)
    batches = create_flax_dataset(
        dataset,
        split="train",
        batch_size=2,
        shuffle=False,
        val_ratio=0.0,
        test_ratio=0.0,
        image_size=image_size,
        samples=samples,
    )
    return np.asarray(batches[0].features)


@pytest.mark.parametrize("source", SOURCES)
def test_tensorflow_pixels_are_from_0_to_1(tmp_path: Path, source: str) -> None:
    images = _first_tensorflow_batch(tmp_path, source)
    assert images.dtype == np.float32
    assert images.shape == (2, 4, 4, 3)
    np.testing.assert_allclose(images[:, 0, 0], [WANTED, WANTED], atol=1e-6)


@pytest.mark.parametrize("source", SOURCES)
def test_a_tensorflow_map_fn_is_given_pixels_from_0_to_1(tmp_path: Path, source: str) -> None:
    # Adding, not multiplying: a division after the map would give another number.
    images = _first_tensorflow_batch(tmp_path, source, lambda image, label: (image + 1.0, label))
    np.testing.assert_allclose(images[0, 0, 0], [value + 1.0 for value in WANTED], atol=1e-6)


@pytest.mark.parametrize("source", SOURCES)
def test_pytorch_pixels_are_from_0_to_1(tmp_path: Path, source: str) -> None:
    images = _first_pytorch_batch(tmp_path, source)
    assert images.dtype == np.float32
    np.testing.assert_allclose(images[0, :, 0, 0], WANTED, atol=1e-6)


@pytest.mark.parametrize("source", SOURCES)
def test_flax_pixels_are_from_0_to_1(tmp_path: Path, source: str) -> None:
    images = _first_flax_batch(tmp_path, source)
    assert images.dtype == np.float32
    np.testing.assert_allclose(images[0, 0, 0], WANTED, atol=1e-6)


# A size with the two swapped has another shape, and a turned picture has the same shape with
# white on one side instead of on top: each fails its own assertion.


@pytest.mark.parametrize("source", SOURCES)
def test_tensorflow_keeps_height_and_width(tmp_path: Path, source: str) -> None:
    images = _first_tensorflow_batch(tmp_path, source, image_size=WIDE)
    assert images.shape == (2, 2, 6, 3)
    np.testing.assert_allclose(images[0, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(images[0, 1], 0.0, atol=1e-6)


@pytest.mark.parametrize("source", SOURCES)
def test_pytorch_keeps_height_and_width(tmp_path: Path, source: str) -> None:
    images = _first_pytorch_batch(tmp_path, source, WIDE)
    assert images.shape == (2, 3, 2, 6)
    np.testing.assert_allclose(images[0, :, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(images[0, :, 1], 0.0, atol=1e-6)


@pytest.mark.parametrize("source", SOURCES)
def test_flax_keeps_height_and_width(tmp_path: Path, source: str) -> None:
    images = _first_flax_batch(tmp_path, source, WIDE)
    assert images.shape == (2, 2, 6, 3)
    np.testing.assert_allclose(images[0, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(images[0, 1], 0.0, atol=1e-6)
