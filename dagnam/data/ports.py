"""Several named inputs of one table row.

A plan with several inputs gives each its own field: one text column to tokenize,
or a list of number columns in order. Nothing is chosen here: a column the plan
does not list reaches no input, and a listed column that is missing or is not
numbers is refused, never skipped.

Only PyTorch reads them, as ``({name: tensor}, target)``; every other converter refuses.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from dagnam._core.exceptions import DataPlanError
from dagnam.data._polars_utils import materialize_feature_matrix, numeric_columns
from dagnam.data.loaders import csv as csv_loader
from dagnam.data.loaders.torch_utils import should_pin_memory
from dagnam.data.plan import PlanSource

if TYPE_CHECKING:
    import polars as pl
    from torch.utils.data import DataLoader, Dataset

#: The stored formats that are one table file.
TABLE_FORMATS = ("csv", "tsv", "json", "jsonl")
#: Per input name, one array with a row per table row.
Named = dict[str, npt.NDArray[np.generic]]


def require_table(source: PlanSource, stored: str, *, native: bool) -> None:
    """Refuse named inputs over anything but a table file.

    Raises:
        DataPlanError: the source has named inputs and is a built-in dataset or
            is not stored as a table.
    """
    if source.inputs and (native or stored.lower() not in TABLE_FORMATS):
        raise DataPlanError(
            f"Source {source.position}: several inputs load from a table only; "
            f"a {stored!r} dataset needs a newer dagnam."
        )


def input_arrays(source: PlanSource, df: pl.DataFrame) -> Named:
    """One array per named input of ``source``, in the plan's order.

    Raises:
        DataPlanError: a listed column is missing, or a number column is not numbers
            or has a missing or infinite value.
    """
    arrays: Named = {}
    for field in source.inputs:
        wanted = list(field.columns) if field.columns is not None else [cast("str", field.column)]
        if missing := [column for column in wanted if column not in df.columns]:
            raise DataPlanError(
                f"Source {source.position}: input {field.name!r} names column(s) {missing} "
                "that the table does not have."
            )
        if field.columns is None:
            arrays[field.name] = materialize_feature_matrix(
                df, wanted, {"input_column": field.column, "input_transform": field.transform}
            )
            continue
        kept = numeric_columns(df, wanted)
        if words := [column for column in wanted if column not in kept]:
            raise DataPlanError(
                f"Source {source.position}: input {field.name!r} takes numbers, "
                f"but column(s) {words} are not numbers."
            )
        array = np.asarray(df.select(wanted).to_numpy(), dtype=np.float32)
        # An empty cell comes out as NaN, which would turn the loss and the weights into NaN.
        usable = np.isfinite(array).all(axis=0).tolist()
        if gaps := [column for column, ok in zip(wanted, usable, strict=True) if not ok]:
            raise DataPlanError(
                f"Source {source.position}: input {field.name!r} has missing or infinite "
                f"values in column(s) {gaps}."
            )
        arrays[field.name] = array
    return arrays


class _PortsDataset:
    """Rows of several named inputs: ``({name: tensor}, target)`` per row."""

    def __init__(
        self, inputs: dict[str, csv_loader.TorchTensor], labels: csv_loader.TorchTensor
    ) -> None:
        self.inputs = inputs
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self, idx: int
    ) -> tuple[dict[str, csv_loader.TorchTensor], csv_loader.TorchTensor]:
        return {name: tensor[idx] for name, tensor in self.inputs.items()}, self.labels[idx]


def create_pytorch_loader(
    named: Named,
    labels: npt.NDArray[np.generic],
    split: str,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader[object]:
    """A DataLoader whose batches are ``({name: tensor}, target)``.

    PyTorch's own collation stacks each name. Whole numbers become ``long``
    (token ids), everything else ``float32``; the rest is the table loader's.
    """
    # Lazy: PyTorch is an optional dependency of the SDK.
    from torch.utils.data import DataLoader

    torch = cast("csv_loader.TorchModule", import_module("torch"))

    def tensor(array: npt.NDArray[np.generic]) -> csv_loader.TorchTensor:
        dtype = torch.float32 if np.issubdtype(array.dtype, np.floating) else torch.long
        return torch.tensor(array, dtype=dtype)

    inputs = {name: tensor(array) for name, array in named.items()}
    dataset = _PortsDataset(inputs, tensor(labels))
    return DataLoader(
        cast("Dataset[object]", dataset),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=should_pin_memory(),
        drop_last=(split == "train"),
    )
