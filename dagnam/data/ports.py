"""Several named inputs of one table row.

A plan with several inputs gives each its own field: one text column to tokenize,
one column of picture paths, one category column, or a list of number columns in
order. Nothing is chosen here: a column the plan does not list reaches no input,
and a listed column that is missing or is not numbers is refused, never skipped.
A category is numbered by the plan's own class list, and a value that is not in
that list is refused, never given a number.

Only PyTorch reads them, as ``({name: tensor}, target)``; every other converter refuses.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from dagnam._core.exceptions import DataPlanError
from dagnam.data._polars_utils import materialize_feature_matrix, numeric_columns
from dagnam.data.loaders import csv as csv_loader
from dagnam.data.loaders.system.decoders.base import DecodeError
from dagnam.data.loaders.system.decoders.table_media import picture_column
from dagnam.data.loaders.system.transform_executor import apply_transform
from dagnam.data.loaders.torch_utils import should_pin_memory
from dagnam.data.pictures import transform_picture
from dagnam.data.plan import PlanInput, PlanSource

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl
    from torch.utils.data import DataLoader, Dataset

#: The stored formats that are one table file.
TABLE_FORMATS = ("csv", "tsv", "json", "jsonl")
#: Per input name, one array with a row per table row.
Named = dict[str, npt.NDArray[np.generic]]
#: The transform kind of an input that is a picture per row.
PICTURES = "image_resize"
#: The transform kind of an input that is one category per row.
CATEGORIES = "class_index"


def picture_inputs(source: PlanSource) -> dict[str, dict[str, object]]:
    """The transform of every picture input of ``source``, by input name."""
    return {
        field.name: field.transform
        for field in source.inputs
        if field.transform.get("kind") == PICTURES
    }


def _picture_rows(
    source: PlanSource, field: PlanInput, cells: Sequence[object], root: Path | None
) -> npt.NDArray[np.generic]:
    """One reader per row of a picture input, as an array the pool can index and join.

    Every cell is checked here. A reader decodes its row's picture when it is called, and a
    picture that cannot be decoded names that row of the table and the column.
    """
    if root is None:
        raise DataPlanError(
            f"Source {source.position}: input {field.name!r} takes pictures, which need the table "
            "and its pictures in one ZIP."
        )
    try:
        column = picture_column(root, cells, column=cast("str", field.column))
    except DecodeError as exc:
        raise DataPlanError(f"Source {source.position}: {exc}") from exc
    # Objects, not text: a text array gives every row the width of the longest path.
    rows = np.empty(len(column), dtype=object)
    rows[:] = [partial(column.__getitem__, at) for at in range(len(column))]
    return rows


def _category_ids(
    source: PlanSource, field: PlanInput, cells: Sequence[object]
) -> npt.NDArray[np.generic]:
    """One whole number per row: the place of the row's value in the plan's class list.

    The list is the run's own, so a value has the same number wherever it is read. A value
    that is not in it, or an empty cell, is refused with its row.
    """
    params = cast("Mapping[str, object]", field.transform["params"])
    classes = cast("list[str]", params["classes"])
    place = {name: at for at, name in enumerate(classes)}
    ids = np.empty((len(cells), 1), dtype=np.int64)
    for row, cell in enumerate(cells, start=1):
        at = None if cell is None else place.get(str(cell))
        if at is None:
            found = "an empty cell" if cell is None else f"the value {str(cell)[:80]!r}"
            raise DataPlanError(
                f"Source {source.position}: input {field.name!r} has {found} in column "
                f"{field.column!r}, row {row}, which is not one of its {len(classes)} categories."
            )
        ids[row - 1, 0] = at
    return ids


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


def input_arrays(source: PlanSource, df: pl.DataFrame, root: Path | None = None) -> Named:
    """One array per named input of ``source``, in the plan's order.

    ``root`` is the folder picture paths start from; a picture input without one is refused.

    Raises:
        DataPlanError: a listed column is missing, a number column is not numbers or has a
            missing or infinite value, a picture cell does not name a picture under ``root``, or
            a category cell is empty or is not in the plan's class list.
    """
    arrays: Named = {}
    for field in source.inputs:
        wanted = list(field.columns) if field.columns is not None else [cast("str", field.column)]
        if missing := [column for column in wanted if column not in df.columns]:
            raise DataPlanError(
                f"Source {source.position}: input {field.name!r} names column(s) {missing} "
                "that the table does not have."
            )
        if field.transform.get("kind") == PICTURES:
            arrays[field.name] = _picture_rows(source, field, df[wanted[0]].to_list(), root)
            continue
        if field.transform.get("kind") == CATEGORIES:
            arrays[field.name] = _category_ids(source, field, df[wanted[0]].to_list())
            continue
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


class _Pictures:
    """One picture input: a checked reader per row now, pixels when a row is asked for.

    A row is ``[3, height, width]`` in 0..1: channels first, as PyTorch layers take them.
    With ``augment``, a row is what that gives for the resized picture.
    """

    def __init__(
        self,
        rows: npt.NDArray[np.generic],
        transform: dict[str, object],
        augment: Callable[[object], object] | None = None,
    ) -> None:
        self._rows = rows
        self._transform = transform
        self._augment = augment

    def __getitem__(self, idx: int) -> csv_loader.TorchTensor:
        torch = cast("csv_loader.TorchModule", import_module("torch"))
        read = cast("Callable[[], npt.NDArray[np.uint8]]", self._rows[idx])
        pixels = apply_transform(read(), self._transform)
        if self._augment is not None:
            return cast("csv_loader.TorchTensor", transform_picture(pixels, self._augment))
        return torch.tensor(
            np.ascontiguousarray(np.transpose(pixels, (2, 0, 1))), dtype=torch.float32
        )


class _PortsDataset:
    """Rows of several named inputs: ``({name: tensor}, target)`` per row."""

    def __init__(
        self,
        inputs: dict[str, csv_loader.TorchTensor | _Pictures],
        labels: csv_loader.TorchTensor,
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
    pictures: Mapping[str, dict[str, object]] | None = None,
    transform: Callable[[object], object] | None = None,
) -> DataLoader[object]:
    """A DataLoader whose batches are ``({name: tensor}, target)``.

    PyTorch's own collation stacks each name. Whole numbers become ``long``
    (token ids), everything else ``float32``; the rest is the table loader's.
    ``pictures`` gives, per picture input, the transform its rows are decoded with.
    ``transform`` then runs over every picture input, each on its own draw, as
    :func:`~dagnam.data.pictures.transform_picture` does; no other input sees it.
    """
    # Lazy: PyTorch is an optional dependency of the SDK.
    from torch.utils.data import DataLoader

    torch = cast("csv_loader.TorchModule", import_module("torch"))

    def tensor(array: npt.NDArray[np.generic]) -> csv_loader.TorchTensor:
        dtype = torch.float32 if np.issubdtype(array.dtype, np.floating) else torch.long
        return torch.tensor(array, dtype=dtype)

    decoded = pictures or {}
    inputs: dict[str, csv_loader.TorchTensor | _Pictures] = {
        name: _Pictures(array, decoded[name], transform) if name in decoded else tensor(array)
        for name, array in named.items()
    }
    dataset = _PortsDataset(inputs, tensor(labels))
    return DataLoader(
        cast("Dataset[object]", dataset),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=should_pin_memory(),
        drop_last=(split == "train"),
    )
