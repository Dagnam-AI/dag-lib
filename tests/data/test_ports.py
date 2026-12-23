"""Several named inputs of one table row: one array per input, refusals for everything else."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from tests.data._plan_helpers import (
    NUMBERS,
    TEXT,
    A,
    B,
    plan,
    port_source,
    source,
    write_products,
)

from dagnam import DataPlanError, load_sources
from dagnam.data._polars_utils import tokenize_text
from dagnam.data.plan import PlanSource, parse_plan
from dagnam.data.ports import input_arrays, require_table

FRAME = pl.DataFrame(
    {
        "price": [1.0, 2.0, 3.0],
        "weight": [10, 20, 30],
        "caption": ["red box", "blue ball", "red ball"],
        "label": ["cat", "dog", "cat"],
    }
)


def _ports(inputs: Mapping[str, Mapping[str, object]] | None = None) -> PlanSource:
    return parse_plan(plan(port_source(0, A, inputs=inputs)))[0]


def test_each_input_gets_its_own_array_from_its_own_columns() -> None:
    arrays = input_arrays(_ports(), FRAME)
    assert list(arrays) == ["numbers", "text"]
    assert arrays["numbers"].dtype == np.float32
    assert arrays["numbers"].tolist() == [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    assert arrays["text"].shape == (3, 4)
    assert np.issubdtype(arrays["text"].dtype, np.integer)
    expected = tokenize_text(FRAME["caption"].to_list(), maxlen=4, num_words=50)
    assert arrays["text"].tolist() == expected.tolist()


def test_number_columns_keep_the_plans_order_not_the_tables() -> None:
    swapped = {"numbers": {**NUMBERS, "columns": ["weight", "price"]}, "text": TEXT}
    arrays = input_arrays(_ports(swapped), FRAME)
    assert arrays["numbers"].tolist() == [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]]


def test_a_column_the_plan_does_not_list_reaches_no_input() -> None:
    wider = FRAME.with_columns(pl.Series("height", [7.0, 8.0, 9.0]))
    assert input_arrays(_ports(), wider)["numbers"].shape == (3, 2)


@pytest.mark.parametrize("gone", ["weight", "caption"])
def test_a_listed_column_the_table_lacks_is_refused(gone: str) -> None:
    with pytest.raises(DataPlanError, match="does not have"):
        input_arrays(_ports(), FRAME.drop(gone))


def test_a_number_column_that_is_not_numbers_is_refused_not_dropped() -> None:
    words = {"numbers": {**NUMBERS, "columns": ["price", "colour"]}, "text": TEXT}
    frame = FRAME.with_columns(pl.Series("colour", ["r", "g", "b"]))
    with pytest.raises(DataPlanError, match="not numbers"):
        input_arrays(_ports(words), frame)


def test_named_inputs_load_from_a_table_file_only() -> None:
    require_table(_ports(), "CSV", native=False)
    for stored, native in [("image_folder", False), ("audio_folder", False), ("csv", True)]:
        with pytest.raises(DataPlanError, match="newer dagnam"):
            require_table(_ports(), stored, native=native)
    # A one-input source is not this function's business.
    require_table(parse_plan(plan(source(0, A)))[0], "image_folder", native=False)


def test_a_table_without_a_listed_column_is_refused_at_load(server_mode: Path) -> None:
    write_products(server_mode, A, 40, header=("price", "mass", "caption", "label"))
    with pytest.raises(DataPlanError, match="does not have"):
        load_sources(plan(port_source(0, A)))


def test_each_source_loads_its_inputs_by_name_beside_its_labels(server_mode: Path) -> None:
    write_products(server_mode, A, 40)
    write_products(server_mode, B, 10, start=1000)
    first, second = load_sources(plan(port_source(0, A), port_source(1, B)))._sources
    assert (first.kind, second.kind) == ("ports", "ports")
    assert first.arrays is None
    assert first.named is not None
    inputs, labels = first.named
    assert inputs["numbers"].shape == (40, 2)
    assert inputs["text"].shape == (40, 4)
    assert labels[:2].tolist() == [0, 1]
    assert sum(len(rows) for rows in first.parts.values()) == 40


def test_sources_whose_targets_differ_in_shape_are_refused(server_mode: Path) -> None:
    write_products(server_mode, A, 40)
    write_products(server_mode, B, 40, start=1000)
    weight_only = {"numbers": {**NUMBERS, "columns": ["weight"]}, "text": TEXT}
    classes = port_source(0, A, inputs=weight_only)
    numbers = port_source(1, B, inputs=weight_only, target_column="price", label_map={})
    binding: Any = numbers["binding"]
    binding["fields"]["target"]["transform"] = {"kind": "numeric", "params": {}}
    with pytest.raises(DataPlanError, match="same shape"):
        load_sources(plan(classes, numbers))
