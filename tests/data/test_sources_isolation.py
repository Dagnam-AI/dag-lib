"""No row may serve two parts, and sources pool only when their columns line up."""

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
