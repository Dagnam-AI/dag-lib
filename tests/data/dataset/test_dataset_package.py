"""The dataset package keeps the names it offers, whichever module defines them."""

from __future__ import annotations

import inspect

import dagnam.data.dataset as package
from dagnam.data.dataset import DagnamDataset

PACKAGE_NAMES = ["DagnamDataset", "annotations"]
CLASS_NAMES = [
    "detect_label_column",
    "encode_label_values",
    "find_data_file",
    "indices_for_split",
    "info",
    "iter_samples",
    "native_flax_dataset",
    "native_tensorflow_dataset",
    "native_test",
    "native_test_flax",
    "native_test_tf",
    "native_train",
    "native_train_flax",
    "native_train_tf",
    "raw_data",
    "split_indices",
    "to_arrays",
    "to_flax_dataset",
    "to_polars",
    "to_pytorch_loader",
    "to_tensorflow_dataset",
]


def test_public_names_are_unchanged() -> None:
    # Submodules appear on a package as they are imported, so they are not names it offers.
    offered = [
        name
        for name, value in vars(package).items()
        if not name.startswith("_") and not inspect.ismodule(value)
    ]
    assert sorted(offered) == PACKAGE_NAMES
    assert [name for name in dir(DagnamDataset) if not name.startswith("_")] == CLASS_NAMES
