"""Several named inputs of one table row.

A plan with several inputs gives each its own field: one text column to tokenize,
or a list of number columns in order. Nothing is chosen here: a column the plan
does not list reaches no input, and a listed column that is missing or is not
numbers is refused, never skipped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from dagnam._core.exceptions import DataPlanError
from dagnam.data._polars_utils import materialize_feature_matrix, numeric_columns
from dagnam.data.plan import PlanSource

if TYPE_CHECKING:
    import polars as pl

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
        DataPlanError: a listed column is missing, or a number column is not numbers.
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
        arrays[field.name] = np.asarray(df.select(wanted).to_numpy(), dtype=np.float32)
    return arrays
