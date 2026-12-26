"""No row may serve two parts, sources pool only when they line up, and no gap is trained on."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.data._plan_helpers import (
    DECLARED,
    A,
    B,
    numbered,
    plan,
    source,
    write_csv,
    write_sidecar,
)

from dagnam import DataPlanError, load_sources

ALL_TRAIN = {"method": "random", "shares": {"train": 1}}


def _members(**splits: list[int]) -> list[dict[str, object]]:
    return [{"split_name": name, "member_row_indices": rows} for name, rows in splits.items()]


def _table(meta_dir: Path, dataset_id: str, text: str) -> None:
    root = meta_dir / dataset_id
    root.mkdir(exist_ok=True)
    (root / "data.csv").write_text(text, encoding="utf-8")
    write_sidecar(meta_dir, dataset_id, root, ["data.csv"])


def _pooled(*columns: str | None) -> dict[str, object]:
    ids = (A, B)
    return plan(
        *(
            source(i, ids[i], split=ALL_TRAIN, input_column=column)
            for i, column in enumerate(columns)
        )
    )


@pytest.mark.parametrize("name", ["eval_holdout", "eval"])
def test_an_evaluation_split_is_validation_and_never_also_test(
    server_mode: Path, name: str
) -> None:
    write_csv(server_mode, A, numbered(6), splits=_members(train=[0, 1, 2, 3], **{name: [4, 5]}))
    with pytest.raises(DataPlanError, match="no test split"):
        load_sources(plan(source(0, A, split=DECLARED)))
    pool = load_sources(plan(source(0, A, split=DECLARED, roles=["training", "validation"])))
    loader: Any = pool.to_pytorch_loader(split="val", num_workers=0, shuffle=False)
    assert [float(loader.dataset[i][0][0]) for i in range(len(loader.dataset))] == [4.0, 5.0]


def test_declared_splits_that_share_a_row_are_refused(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(6), splits=_members(train=[0, 1, 2], test=[2, 3]))
    with pytest.raises(DataPlanError, match="share rows"):
        load_sources(plan(source(0, A, split=DECLARED, roles=["training", "testing"])))


def test_no_validation_share_is_cut_from_a_datasets_own_rule(server_mode: Path) -> None:
    # Training is the rule range [0.2, 1) of the same seed, so a cut below 0.1 would be empty.
    splits = [
        {"split_name": name, "rule": {"method": "random", "seed": 42, "from": low, "to": high}}
        for name, low, high in (("train", 0.2, 1.0), ("test", 0.0, 0.2))
    ]
    write_csv(server_mode, A, numbered(50), splits=splits)
    carve = {"method": "declared", "shares": {"train": 0.9, "val": 0.1}}
    with pytest.raises(DataPlanError, match="its own splits"):
        load_sources(plan(source(0, A, split=carve, roles=["training", "validation"])))


@pytest.mark.parametrize("split", ["val", "test"])
def test_an_asked_part_that_comes_out_empty_is_refused(server_mode: Path, split: str) -> None:
    write_csv(server_mode, A, numbered(4))
    pool = load_sources(plan(source(0, A, split=ALL_TRAIN)))
    with pytest.raises(DataPlanError, match=f"no rows for the '{split}' split"):
        pool.to_pytorch_loader(split=split)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        # Each source drops its own non-numeric column, which would put x and y in one place.
        ("x,y,label\n1,a,cat\n", "x,y,label\nb,2,dog\n"),
        ("a,b,label\n1,2,cat\n", "b,a,label\n20,10,dog\n"),
        ("a,b,label\n1,2,cat\n", "c,d,label\n3,4,dog\n"),
    ],
    ids=["a column dropped in one", "another order", "other names"],
)
def test_unbound_sources_with_different_feature_columns_are_refused(
    server_mode: Path, first: str, second: str
) -> None:
    _table(server_mode, A, first)
    _table(server_mode, B, second)
    with pytest.raises(DataPlanError, match="feature columns"):
        load_sources(_pooled(None, None))


def test_a_bound_and_an_unbound_source_must_use_the_same_column(server_mode: Path) -> None:
    _table(server_mode, A, "x,label\n1,cat\n")
    _table(server_mode, B, "height,label\n2,dog\n")
    with pytest.raises(DataPlanError, match="feature columns"):
        load_sources(_pooled("x", None))


def test_unbound_sources_with_the_same_feature_columns_pool(server_mode: Path) -> None:
    _table(server_mode, A, "a,note,b,label\n1,n,2,cat\n")
    _table(server_mode, B, "a,b,label\n3,4,dog\n")
    loader: Any = load_sources(_pooled(None, None)).to_pytorch_loader(num_workers=0, shuffle=False)
    assert [loader.dataset[i][0].tolist() for i in range(2)] == [[1.0, 2.0], [3.0, 4.0]]


def test_a_text_source_and_a_number_source_do_not_pool(server_mode: Path) -> None:
    _table(server_mode, A, "x,label\n1,cat\n")
    _table(server_mode, B, "x,label\nhello,dog\n")
    tokens = {"kind": "tokenize", "params": {"sequence_length": 1}}
    with pytest.raises(DataPlanError, match="same shape"):
        load_sources(
            plan(
                source(0, A, split=ALL_TRAIN),
                source(1, B, split=ALL_TRAIN, input_transform=tokens),
            )
        )


def _all_train(*transforms: dict[str, object]) -> dict[str, object]:
    ids = (A, B)
    return plan(
        *(
            source(i, ids[i], split=ALL_TRAIN, input_transform=transform)
            for i, transform in enumerate(transforms)
        )
    )


def _inputs(plan_of: dict[str, object]) -> list[list[float]]:
    loader: Any = load_sources(plan_of).to_pytorch_loader(num_workers=0, shuffle=False)
    return [loader.dataset[i][0].tolist() for i in range(len(loader.dataset))]


def test_a_clean_number_table_loads(server_mode: Path) -> None:
    _table(server_mode, A, "a,b,label\n1,2,cat\n3,4,dog\n")
    assert _inputs(_pooled(None)) == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize("cell", ["", "inf"])
@pytest.mark.parametrize("bound", ["b", None])
def test_a_missing_or_infinite_number_input_names_its_column_and_first_row(
    server_mode: Path, bound: str | None, cell: str
) -> None:
    # Row 3 has a gap in the first column too: the row that comes first is the one named.
    _table(server_mode, A, f"a,b,label\n1,2.5,cat\n3,{cell},dog\n,6.5,cat\n")
    with pytest.raises(
        DataPlanError, match="input column 'b' has missing or infinite values, first at row 2"
    ):
        load_sources(_pooled(bound))


@pytest.mark.parametrize("cell", ["", "inf"])
def test_a_missing_or_infinite_number_target_is_refused_with_one_input(
    server_mode: Path, cell: str
) -> None:
    _table(server_mode, A, f"x,label\n1,2.5\n2,{cell}\n")
    entry = source(0, A, split=ALL_TRAIN, target_kind="numeric", label_map={})
    with pytest.raises(
        DataPlanError, match="target column 'label' has missing or infinite values, first at row 2"
    ):
        load_sources(plan(entry))


def test_an_empty_class_label_is_refused_without_a_label_map_or_class_list(
    server_mode: Path,
) -> None:
    _table(server_mode, A, "x,label\n1,cat\n2,\n")
    entry = source(0, A, split=ALL_TRAIN, label_map={})
    with pytest.raises(
        DataPlanError, match="target column 'label' has an empty class label, first at row 2"
    ):
        load_sources(plan(entry))


@pytest.mark.parametrize("cell", ["", '""'])
def test_an_empty_class_label_is_not_the_class_named_none(server_mode: Path, cell: str) -> None:
    _table(server_mode, A, f"x,label\n1,Mild\n2,{cell}\n")
    entry = source(0, A, split=ALL_TRAIN, label_map={"None": 0, "Mild": 1})
    with pytest.raises(
        DataPlanError, match="target column 'label' has an empty class label, first at row 2"
    ):
        load_sources(plan(entry))


@pytest.mark.parametrize("cell", ["NA", "-nan", "Infinity"])
def test_an_unbound_column_of_gapped_numbers_is_refused_not_dropped(
    server_mode: Path, cell: str
) -> None:
    _table(server_mode, A, f"a,b,label\n1,{cell},cat\n3,7,dog\n")
    with pytest.raises(
        DataPlanError, match="input column 'b' has missing or infinite values, first at row 1"
    ):
        load_sources(_pooled(None))


def test_an_empty_bound_input_column_is_a_data_plan_error(server_mode: Path) -> None:
    _table(server_mode, A, "x,label\n,cat\n,dog\n")
    with pytest.raises(
        DataPlanError, match=r"Source 0: No numeric feature columns were selected from \['x'\]"
    ):
        load_sources(_pooled("x"))


def test_unbound_columns_with_no_number_are_left_out_of_the_pool(server_mode: Path) -> None:
    # An empty column, one of ``NA`` only, a NaN one and a header's trailing comma.
    _table(server_mode, A, "a,b,c,d,label,\n1,,NA,NaN,cat,\n2,,NA,NaN,dog,\n")
    _table(server_mode, B, "a,label\n3,cat\n4,dog\n")
    assert _inputs(_pooled(None, None)) == [[1.0], [2.0], [3.0], [4.0]]


def test_a_json_column_of_digit_text_with_a_gap_is_left_out(server_mode: Path) -> None:
    root = server_mode / A
    root.mkdir()
    rows = '{"a": 1, "zip": "94110", "label": "cat"}\n{"a": 2, "zip": null, "label": "dog"}\n'
    (root / "data.jsonl").write_text(rows, encoding="utf-8")
    write_sidecar(server_mode, A, root, ["data.jsonl"], format="jsonl")
    assert _inputs(_pooled(None)) == [[1.0], [2.0]]


TOKENS: dict[str, object] = {
    "kind": "tokenize",
    "params": {"vocab_size": 50, "sequence_length": 2},
}


def test_an_empty_text_cell_is_padding_and_not_the_word_none(server_mode: Path) -> None:
    _table(server_mode, A, "x,label\n,cat\nNone,dog\n")
    empty, word = _inputs(_all_train(TOKENS))
    assert empty == [0, 0]
    assert word != [0, 0]


@pytest.mark.parametrize("member", ["vocab_size", "sequence_length"])
def test_sources_that_tokenize_differently_are_refused(server_mode: Path, member: str) -> None:
    _table(server_mode, A, "x,label\nred,cat\n")
    _table(server_mode, B, "x,label\nred,dog\n")
    other: dict[str, object] = {
        "kind": "tokenize",
        "params": {"vocab_size": 50, "sequence_length": 2, member: 9},
    }
    with pytest.raises(DataPlanError, match="same vocab_size and sequence_length"):
        load_sources(_all_train(TOKENS, other))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (TOKENS, TOKENS),
        ({"kind": "tokenize"}, {"kind": "tokenize", "params": {}}),
        (
            {"kind": "tokenize"},
            {"kind": "tokenize", "params": {"vocab_size": 20000, "sequence_length": 200}},
        ),
    ],
    ids=["the same sizes", "none written", "the defaults written out"],
)
def test_sources_that_tokenize_alike_pool(
    server_mode: Path, first: dict[str, object], second: dict[str, object]
) -> None:
    _table(server_mode, A, "x,label\nred,cat\n")
    _table(server_mode, B, "x,label\nred,dog\n")
    one, two = _inputs(_all_train(first, second))
    assert one == two
