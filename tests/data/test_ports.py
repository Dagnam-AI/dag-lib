"""Several named inputs of one table row: one array per input, refusals for everything else."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from tests.data._plan_helpers import (
    CATEGORY,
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
from dagnam.data.sources import DataPool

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


#: Leaves the price column free to be the target.
WEIGHT_ONLY = {"numbers": {**NUMBERS, "columns": ["weight"]}, "text": TEXT}


def _numeric_target(position: int, dataset_id: str) -> dict[str, object]:
    """A source whose target is the number in the price column."""
    entry = port_source(
        position, dataset_id, inputs=WEIGHT_ONLY, target_column="price", label_map={}
    )
    binding: Any = entry["binding"]
    binding["fields"]["target"]["transform"] = {"kind": "numeric", "params": {}}
    return entry


def test_each_input_gets_its_own_array_from_its_own_columns() -> None:
    arrays = input_arrays(_ports(), FRAME)
    assert list(arrays) == ["numbers", "text"]
    assert arrays["numbers"].dtype == np.float32
    assert arrays["numbers"].tolist() == [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    assert arrays["text"].shape == (3, 4)
    assert np.issubdtype(arrays["text"].dtype, np.integer)
    expected = tokenize_text(FRAME["caption"].to_list(), maxlen=4, num_words=50)
    assert arrays["text"].tolist() == expected.tolist()


def test_an_empty_text_cell_of_a_named_input_has_no_tokens() -> None:
    frame = FRAME.with_columns(pl.Series("caption", ["red", None, "None"]))
    empty, word = input_arrays(_ports(), frame)["text"].tolist()[1:]
    assert empty == [0, 0, 0, 0]
    assert word[0] != 0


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


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("price", [1.0, None, 3.0]),
        ("weight", [10, None, 30]),
        ("price", [1.0, float("inf"), 3.0]),
        ("price", [1.0, float("nan"), 3.0]),
    ],
)
def test_a_missing_or_infinite_number_is_refused_and_names_its_column(
    column: str, values: list[float | None]
) -> None:
    frame = FRAME.with_columns(pl.Series(column, values))
    expected = rf"Source 0: input 'numbers' has missing or infinite .* \['{column}'\]"
    with pytest.raises(DataPlanError, match=expected):
        input_arrays(_ports(), frame)


COUNTRIES = FRAME.with_columns(pl.Series("country", ["FR", "DE", "FR"]))
MIXED: Mapping[str, Mapping[str, object]] = {"numbers": NUMBERS, "country": CATEGORY}


def test_a_category_input_is_the_place_of_each_value_in_the_plans_list() -> None:
    arrays = input_arrays(_ports(MIXED), COUNTRIES)
    assert list(arrays) == ["numbers", "country"]
    assert arrays["country"].dtype == np.int64
    # The list is DE, FR, US: one number a row, in a column of its own.
    assert arrays["country"].tolist() == [[1], [0], [1]]


@pytest.mark.parametrize(
    ("cell", "said"),
    [
        ("Mars", "the value 'Mars'"),
        ("fr", "the value 'fr'"),
        (" FR", "the value ' FR'"),
        ("", "the value ''"),
        ("x" * 200, f"the value '{'x' * 80}'"),
        (None, "an empty cell"),
    ],
    ids=["unknown", "other case", "space", "empty text", "long", "empty"],
)
def test_a_value_outside_the_list_is_refused_with_its_row(cell: str | None, said: str) -> None:
    frame = COUNTRIES.with_columns(pl.Series("country", ["FR", cell, "DE"], dtype=pl.String))
    wanted = (
        f"Source 0: input 'country' has {said} in column 'country', row 2, "
        "which is not one of its 3 categories"
    )
    with pytest.raises(DataPlanError, match=wanted):
        input_arrays(_ports(MIXED), frame)


def _country(*classes: str) -> PlanSource:
    """A source whose country column is a category with these classes."""
    transform = {"kind": "class_index", "params": {"classes": list(classes)}}
    return _ports({"numbers": NUMBERS, "country": {"column": "country", "transform": transform}})


def test_an_empty_cell_is_not_the_class_named_none() -> None:
    frame = COUNTRIES.with_columns(pl.Series("country", ["None", "DE", "None"]))
    assert input_arrays(_country("DE", "None"), frame)["country"].tolist() == [[1], [0], [1]]
    frame = COUNTRIES.with_columns(pl.Series("country", ["None", None, "DE"]))
    with pytest.raises(DataPlanError, match="has an empty cell in column 'country', row 2"):
        input_arrays(_country("DE", "None"), frame)


def test_a_whole_number_is_the_class_written_like_it() -> None:
    frame = COUNTRIES.with_columns(pl.Series("country", [7, 10, 7]))
    assert input_arrays(_country("10", "7"), frame)["country"].tolist() == [[1], [0], [1]]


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
    classes = port_source(0, A, inputs=WEIGHT_ONLY)
    with pytest.raises(DataPlanError, match="same shape"):
        load_sources(plan(classes, _numeric_target(1, B)))


@pytest.mark.parametrize("cell", ["", "inf"])
def test_a_missing_or_infinite_numeric_target_is_refused_at_load(
    server_mode: Path, cell: str
) -> None:
    write_products(server_mode, A, 40)
    path = server_mode / A / "data.csv"
    path.write_text(
        path.read_text(encoding="utf-8").replace("\n3.0,", f"\n{cell},"), encoding="utf-8"
    )
    with pytest.raises(DataPlanError, match="target column 'price' has missing or infinite"):
        load_sources(plan(_numeric_target(0, A)))


def test_a_numeric_target_is_batched_as_a_column_of_floats(server_mode: Path) -> None:
    write_products(server_mode, A, 40)
    loader: Any = load_sources(plan(_numeric_target(0, A))).to_pytorch_loader(
        split="train", batch_size=4, num_workers=0, shuffle=False
    )
    inputs, target = next(iter(loader))
    assert tuple(target.shape) == (4, 1)
    assert str(target.dtype) == "torch.float32"
    # Each row's weight is twice its price, so the target stayed on its row.
    assert inputs["numbers"].tolist() == (2 * target).tolist()


def test_named_batches_come_through_a_worker_process(server_mode: Path) -> None:
    write_products(server_mode, A, 40)
    loader: Any = load_sources(plan(port_source(0, A))).to_pytorch_loader(
        split="train", batch_size=4, num_workers=1, shuffle=False
    )
    inputs, target = next(iter(loader))
    assert list(inputs) == ["numbers", "text"]
    assert tuple(inputs["numbers"].shape) == (4, 2)
    assert tuple(inputs["text"].shape) == (4, 4)
    assert tuple(target.shape) == (4,)


SPLITS = ("train", "val", "test")
EVEN = tokenize_text(["red box"], maxlen=4, num_words=50)[0].tolist()
ODD = tokenize_text(["blue ball"], maxlen=4, num_words=50)[0].tolist()


def _rows(pool: DataPool, split: str) -> tuple[dict[str, list[Any]], list[int]]:
    """Every row of a split, the last partial batch included (the train loader drops it)."""
    loader: Any = pool.to_pytorch_loader(split=split, batch_size=64, num_workers=0, shuffle=False)
    items = [loader.dataset[i] for i in range(len(loader.dataset))]
    names = list(items[0][0]) if items else []
    inputs = {name: [x[name].tolist() for x, _ in items] for name in names}
    return inputs, [int(y) for _, y in items]


def test_a_two_input_table_gives_dictionary_batches(server_mode: Path) -> None:
    write_products(server_mode, A, 400)
    pool = load_sources(plan(port_source(0, A)))
    loader: Any = pool.to_pytorch_loader(split="train", batch_size=4, num_workers=0, shuffle=False)
    inputs, target = next(iter(loader))
    assert list(inputs) == ["numbers", "text"]
    assert tuple(inputs["numbers"].shape) == (4, 2)
    assert tuple(inputs["text"].shape) == (4, 4)
    assert str(inputs["numbers"].dtype) == "torch.float32"
    assert str(inputs["text"].dtype) == "torch.int64"
    assert tuple(target.shape) == (4,)
    assert str(target.dtype) == "torch.int64"


def test_every_input_of_a_row_stays_on_that_row(server_mode: Path) -> None:
    write_products(server_mode, A, 400)
    pool = load_sources(plan(port_source(0, A)))
    seen: list[int] = []
    for split in SPLITS:
        inputs, targets = _rows(pool, split)
        for (price, weight), tokens, target in zip(
            inputs["numbers"], inputs["text"], targets, strict=True
        ):
            row = int(price)
            even = row % 2 == 0
            assert weight == 2.0 * row
            assert tokens == (EVEN if even else ODD)
            assert target == (0 if even else 1)
            seen.append(row)
    assert sorted(seen) == list(range(400))


def test_two_tables_pool_with_differently_named_text_columns(server_mode: Path) -> None:
    write_products(server_mode, A, 200)
    write_products(server_mode, B, 100, start=1000, header=("price", "weight", "review", "label"))
    renamed = {"numbers": NUMBERS, "text": {**TEXT, "column": "review"}}
    pool = load_sources(plan(port_source(0, A), port_source(1, B, inputs=renamed)))
    prices: list[float] = []
    for split in SPLITS:
        inputs, targets = _rows(pool, split)
        for (price, _), tokens, target in zip(
            inputs["numbers"], inputs["text"], targets, strict=True
        ):
            # Both tables start on an even number, so a row's parity names its caption and class.
            even = int(price) % 2 == 0
            assert (tokens, target) == ((EVEN, 0) if even else (ODD, 1))
            prices.append(price)
    assert sorted(prices) == [float(i) for i in [*range(200), *range(1000, 1100)]]


def test_the_batch_hook_sees_the_dictionary(server_mode: Path) -> None:
    write_products(server_mode, A, 400)
    seen: list[list[str]] = []

    def look(batch: Any) -> Any:
        seen.append(list(batch[0]))
        return batch

    loader: Any = load_sources(plan(port_source(0, A))).to_pytorch_loader(
        split="train", batch_size=8, num_workers=0, batch_transform=look
    )
    next(iter(loader))
    assert seen == [["numbers", "text"]]


def _colours(*classes: str) -> dict[str, Mapping[str, object]]:
    """The caption column of ``write_products`` read as a category with these classes."""
    transform = {"kind": "class_index", "params": {"classes": list(classes)}}
    return {"numbers": NUMBERS, "kind": {"column": "caption", "transform": transform}}


def test_a_mixed_table_gives_one_whole_number_a_row_for_its_category(server_mode: Path) -> None:
    write_products(server_mode, A, 400)
    pool = load_sources(plan(port_source(0, A, inputs=_colours("blue ball", "red box"))))
    loader: Any = pool.to_pytorch_loader(split="train", batch_size=4, num_workers=0, shuffle=False)
    inputs, _ = next(iter(loader))
    assert list(inputs) == ["numbers", "kind"]
    assert tuple(inputs["kind"].shape) == (4, 1)
    assert str(inputs["kind"].dtype) == "torch.int64"
    seen = 0
    for split in SPLITS:
        rows, _ = _rows(pool, split)
        for (price, _), (place,) in zip(rows["numbers"], rows["kind"], strict=True):
            # Even rows say "red box", the second name of the list.
            assert place == (1 if int(price) % 2 == 0 else 0)
            seen += 1
    assert seen == 400


def test_two_tables_pool_with_differently_named_category_columns(server_mode: Path) -> None:
    write_products(server_mode, A, 200)
    write_products(server_mode, B, 100, start=1000, header=("price", "weight", "colour", "label"))
    mine = _colours("blue ball", "red box")
    theirs = {**mine, "kind": {**mine["kind"], "column": "colour"}}
    pool = load_sources(plan(port_source(0, A, inputs=mine), port_source(1, B, inputs=theirs)))
    seen = 0
    for split in SPLITS:
        rows, _ = _rows(pool, split)
        for (price, _), (place,) in zip(rows["numbers"], rows["kind"], strict=True):
            assert place == (1 if int(price) % 2 == 0 else 0)
            seen += 1
    assert seen == 300


def test_a_table_with_a_value_outside_the_list_is_refused_at_load(server_mode: Path) -> None:
    write_products(server_mode, A, 40)
    with pytest.raises(DataPlanError, match="row 2, which is not one of its 1 categories"):
        load_sources(plan(port_source(0, A, inputs=_colours("red box"))))


def test_tensorflow_and_flax_refuse_several_inputs_before_anything_is_recorded(
    server_mode: Path,
) -> None:
    write_products(server_mode, A, 400)
    pool = load_sources(plan(port_source(0, A)))
    with pytest.raises(DataPlanError, match="PyTorch only"):
        pool.to_tensorflow_dataset(split="train")
    with pytest.raises(DataPlanError, match="PyTorch only"):
        pool.to_flax_dataset(split="train")
    assert not (server_mode.parent / "metrics.jsonl").exists()


def test_a_class_folder_with_named_inputs_is_refused_at_load(server_mode: Path) -> None:
    write_products(server_mode, A, 4, format="image_folder", dataset_type="image")
    with pytest.raises(DataPlanError, match="from a table only"):
        load_sources(plan(port_source(0, A)))
