"""A table whose input is a picture per row, stored beside the table in one ZIP.

The platform types such a column ``image`` in the dataset's schema. Its rows are
served as the built-in datasets are: each picture is checked when the source is
loaded, then decoded and resized when a batch asks for it, never all at once.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from dagnam._core.exceptions import DataPlanError
from dagnam.data.dataset import DagnamDataset
from dagnam.data.loaders.archive import root_table
from dagnam.data.loaders.system.bound_dataset import BoundNativeDataset
from dagnam.data.loaders.system.column_store import Column, ColumnStore
from dagnam.data.loaders.system.decoders.base import DecodeError
from dagnam.data.loaders.system.decoders.table_media import picture_column
from dagnam.data.plan import PlanSource, picture_size

if TYPE_CHECKING:
    import numpy.typing as npt
    import polars as pl

    from dagnam._types import NativeSplit


def transform_picture(
    pixels: npt.NDArray[np.generic], transform: Callable[[object], object]
) -> object:
    """``transform`` over one table picture, as it runs over an image folder's.

    ``pixels`` is the resized picture, ``[H, W, 3]`` in 0..1. The transform gets it as a PIL
    image and its result is taken as it is. Steps that open with ``ToPILImage``, which refuses
    a PIL image, get the array it takes.
    """
    array = np.rint(np.asarray(pixels, dtype=np.float32) * 255).astype(np.uint8)
    steps = cast("list[object]", getattr(transform, "transforms", [transform]))
    if [type(step).__name__ for step in steps[:1]] == ["ToPILImage"]:
        return transform(array)
    return transform(import_module("PIL.Image").fromarray(array))


def _picture_columns(dataset: DagnamDataset) -> list[object]:
    """The names the dataset's schema types as pictures."""
    listed = (dataset.feature_schema or {}).get("columns")
    return [
        column.get("name")
        for column in (listed if isinstance(listed, list) else [])
        if isinstance(column, dict) and column.get("type") == "image"
    ]


def bound_column(source: PlanSource, dataset: DagnamDataset) -> str | None:
    """The source's bound input column, when the dataset's schema types it as a picture."""
    name = source.binding.get("input_column")
    return name if isinstance(name, str) and name in _picture_columns(dataset) else None


def require_no_picture_target(source: PlanSource, dataset: DagnamDataset) -> None:
    """Refuse a picture column as the target of a source that takes pictures.

    Raises:
        DataPlanError: its paths would be numbered as if each were a class.
    """
    target = cast("str", source.binding.get("target_column"))
    if target in _picture_columns(dataset):
        raise DataPlanError(
            f"Source {source.position}: the picture column {target!r} cannot be the target."
        )


def pictures_root(dataset: DagnamDataset) -> Path | None:
    """The folder of the table file in the dataset's extracted ZIP, where picture paths start.

    ``None`` when the dataset is not one ZIP with its table.
    """
    try:
        table = root_table(dataset.data_dir)
    except FileNotFoundError:
        # A ZIP beside a plain table, with no table of its own: not a table with its pictures.
        return None
    return None if table is None else table.parent


def bound_pictures(
    source: PlanSource,
    dataset: DagnamDataset,
    df: pl.DataFrame,
    column: str,
    labels: npt.NDArray[np.generic],
) -> tuple[DagnamDataset, BoundNativeDataset]:
    """The rows of a picture column as ``(picture, label)``, and the dataset that carries their kind.

    Raises:
        DataPlanError: the binding gives no usable size to resize to, the table lacks the
            column, the dataset is not one ZIP of a table and its pictures, or a
            cell does not name a picture inside it.
    """
    transform = cast("dict[str, object]", source.binding.get("input_transform") or {})
    params = transform.get("params")
    size = cast("dict[str, object]", params).get("size") if isinstance(params, dict) else None
    if transform.get("kind") != "image_resize" or not size:
        # Pictures of different sizes cannot share a batch.
        raise DataPlanError(
            f"Source {source.position}: the picture column {column!r} needs an image_resize "
            "transform with a size."
        )
    picture_size(size, "input")
    if column not in df.columns:
        raise DataPlanError(f"Source {source.position}: the table has no column {column!r}.")
    root = pictures_root(dataset)
    if root is None:
        raise DataPlanError(
            f"Source {source.position}: a picture column needs the table and its pictures in one ZIP."
        )
    try:
        pictures = picture_column(root, df[column].to_list(), column=column)
    except DecodeError as exc:
        raise DataPlanError(f"Source {source.position}: {exc}") from exc
    target = cast("str", source.binding["target_column"])
    store = ColumnStore({column: pictures, target: Column.eager(labels)})
    rows = BoundNativeDataset(store, source.binding, [])
    # The pool reads the input kind from this dataset, so PyTorch gets channels first.
    split = cast("NativeSplit", rows)
    shown = DagnamDataset(
        dataset.raw_meta,
        dataset.data_dir,
        _native_train=split,
        _native_test=split,
        _native_val=split,
    )
    return shown, rows
