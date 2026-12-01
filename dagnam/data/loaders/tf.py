"""TensorFlow loader — converts tabular data into tf.data.Dataset."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING, cast

from dagnam._types import TensorflowDataset, TensorflowModule
from dagnam.data.loaders.csv import Arrays, table_rows

if TYPE_CHECKING:
    from dagnam.data.dataset._typing import DatasetMixinBase


def create_tensorflow_dataset(
    dagnam_ds: DatasetMixinBase,
    split: str,
    batch_size: int,
    shuffle: bool,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    column_roles: dict[str, str] | None = None,
    binding: dict[str, object] | None = None,
    map_fn: Callable[..., object] | None = None,
    batch_map_fn: Callable[..., object] | None = None,
    arrays: Arrays | None = None,
) -> TensorflowDataset:
    """Create a tf.data.Dataset from a tabular dataset.

    Uses the same label detection, encoding, and splitting logic as the
    PyTorch loader. ``column_roles`` overrides automatic label detection.
    """
    tf_data = cast("TensorflowModule", import_module("tensorflow")).data
    features, labels, split_indices = table_rows(
        dagnam_ds, split, val_ratio, test_ratio, seed, column_roles, binding, arrays
    )

    split_features = features[split_indices]
    split_labels = labels[split_indices]

    ds = tf_data.Dataset.from_tensor_slices((split_features, split_labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=max(len(split_indices), 1), seed=seed)

    if map_fn is not None:
        ds = ds.map(map_fn)

    ds = ds.batch(batch_size)

    if batch_map_fn is not None:
        ds = ds.map(batch_map_fn)

    ds = ds.prefetch(tf_data.AUTOTUNE)

    return ds
