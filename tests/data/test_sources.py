"""``dagnam.load_sources``: which rows each source gives each part, and what is recorded."""

from __future__ import annotations

import hashlib
import json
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

import dagnam
from dagnam import DataPlanError, load_sources
from dagnam.data.assign import in_range, part, unit
from dagnam.data.sources import DataPool

SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}


def _records(meta_dir: Path) -> list[dict[str, Any]]:
    log = meta_dir.parent / "metrics.jsonl"
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _features(pool: DataPool, split: str) -> list[float]:
    batches: Any = pool.to_pytorch_loader(
        split=split, batch_size=1000, num_workers=0, shuffle=False
    )
    return [float(row[0]) for x, _ in _all_rows(batches) for row in x]


def _all_rows(loader: Any) -> list[tuple[Any, Any]]:
    """Every batch, the last partial one included (the train loader drops it)."""
    items = [loader.dataset[i] for i in range(len(loader.dataset))]
    return [([x for x, _ in items], [y for _, y in items])] if items else []


def _expected(dataset_id: str, count: int, wanted: str) -> list[int]:
    return [i for i in range(count) if part(unit(42, dataset_id, str(i)), SHARES) == wanted]


def _digest(rows: list[int]) -> str:
    return hashlib.sha256("\n".join(sorted(str(i) for i in rows)).encode()).hexdigest()


def test_two_sources_pool_to_the_sum_of_their_parts(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(100))
    write_csv(server_mode, B, numbered(60, start=1000), columns=("height", "species"))
    pool = load_sources(
        plan(source(0, A), source(1, B, input_column="height", target_column="species"))
    )
    for split in ("train", "val", "test"):
        expected = [float(i) for i in _expected(A, 100, split)]
        expected += [float(1000 + i) for i in _expected(B, 60, split)]
        assert _features(pool, split) == expected, split


def test_one_record_per_source_written_once_when_the_first_loader_is_built(
    server_mode: Path,
) -> None:
    write_csv(server_mode, A, numbered(100))
    write_csv(server_mode, B, numbered(60))
    pool = load_sources(plan(source(0, A), source(1, B, roles=["training"])))
    assert not (server_mode.parent / "metrics.jsonl").exists()
    _features(pool, "train")
    _features(pool, "val")
    first, second = _records(server_mode)
    assert first["type"] == "data"
    assert first["position"] == 0
    assert first["timestamp"].endswith("+00:00")
    assert first["rows"] == {p: len(_expected(A, 100, p)) for p in ("train", "val", "test")}
    assert first["fingerprint"] == {p: _digest(_expected(A, 100, p)) for p in first["rows"]}
    assert second["position"] == 1
    assert second["rows"] == {"train": len(_expected(B, 60, "train"))}


def test_the_same_plan_twice_gives_identical_fingerprints(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(40))
    for _ in range(2):
        _features(load_sources(plan(source(0, A))), "train")
    first, second = _records(server_mode)
    assert first["fingerprint"] == second["fingerprint"]
    assert first["rows"] == second["rows"]


def test_a_class_order_that_differs_between_sources_is_remapped(server_mode: Path) -> None:
    write_csv(server_mode, A, [(0.0, "cat"), (1.0, "dog")], class_names=["cat", "dog"])
    write_csv(server_mode, B, [(2.0, "dog"), (3.0, "cat")], class_names=["dog", "cat"])
    training_only = {"method": "random", "shares": {"train": 1.0}}
    pool = load_sources(
        plan(
            source(0, A, split=training_only, roles=["training"]),
            source(1, B, split=training_only, roles=["training"]),
        )
    )
    loader: Any = pool.to_pytorch_loader(split="train", num_workers=0)
    targets = {float(x[0]): int(y) for x, y in (loader.dataset[i] for i in range(4))}
    assert targets == {0.0: 0, 1.0: 1, 2.0: 1, 3.0: 0}


def test_declared_membership_comes_first_and_aliases_apply(server_mode: Path) -> None:
    splits = [
        {"split_name": "train", "member_row_indices": [0, 1, 2, 3, 99]},
        {"split_name": "eval_holdout", "member_row_indices": [4, 5]},
        {"split_name": "train", "rule": {"method": "random", "seed": 1, "from": 0, "to": 1}},
    ]
    write_csv(server_mode, A, numbered(6), splits=splits)
    pool = load_sources(plan(source(0, A, split=DECLARED)))
    assert _features(pool, "train") == [0.0, 1.0, 2.0, 3.0]
    assert _features(pool, "val") == [4.0, 5.0]
    assert _features(pool, "test") == [4.0, 5.0]


def test_a_rule_row_selects_its_range(server_mode: Path) -> None:
    ranges = {"test": (0.0, 0.2), "validation": (0.2, 0.4), "train": (0.4, 1.0)}
    splits = [
        {
            "split_name": name,
            "member_row_indices": None,
            "rule": {"method": "random", "seed": 9, "from": low, "to": high},
        }
        for name, (low, high) in ranges.items()
    ]
    write_csv(server_mode, A, numbered(50), splits=splits)
    pool = load_sources(plan(source(0, A, split=DECLARED)))
    for split, name in (("train", "train"), ("val", "validation"), ("test", "test")):
        low, high = ranges[name]
        expected = [float(i) for i in range(50) if in_range(unit(9, A, str(i)), low, high)]
        assert _features(pool, split) == expected, split


def test_the_validation_share_of_a_train_and_test_pair(server_mode: Path) -> None:
    splits = [
        {"split_name": "train", "member_row_indices": list(range(40))},
        {"split_name": "test", "member_row_indices": list(range(40, 50))},
    ]
    write_csv(server_mode, A, numbered(50), splits=splits)
    carve = {"method": "declared", "shares": {"val": 0.25}}
    pool = load_sources(plan(source(0, A, split=carve)))
    cut = [i for i in range(40) if unit(42, A, str(i)) < 0.25]
    assert _features(pool, "val") == [float(i) for i in cut]
    assert _features(pool, "train") == [float(i) for i in range(40) if i not in cut]
    assert _features(pool, "test") == [float(i) for i in range(40, 50)]


TRAIN_TEST = [
    {"split_name": "train", "member_row_indices": [0, 1, 2]},
    {"split_name": "test", "member_row_indices": [3]},
]
TRAIN_ONLY = TRAIN_TEST[:1]
TRAIN_VAL = [TRAIN_TEST[0], {"split_name": "val", "member_row_indices": [3]}]


@pytest.mark.parametrize(
    ("splits", "split", "roles", "message"),
    [
        (TRAIN_TEST, {"method": "random", "shares": SHARES}, ["training"], "its own splits"),
        (TRAIN_TEST, {"method": "declared", "shares": {"train": 1}}, ["training"], "own splits"),
        (TRAIN_VAL, {"method": "declared", "shares": {"val": 0.1}}, ["training"], "own splits"),
        (TRAIN_ONLY, DECLARED, ["testing"], "no test split"),
        (TRAIN_VAL, DECLARED, ["testing"], "no test split"),
        (TRAIN_TEST, DECLARED, ["validation"], "no val split"),
        (None, DECLARED, ["training"], "no splits of its own"),
    ],
)
def test_split_refusals(
    server_mode: Path,
    splits: list[dict[str, object]] | None,
    split: dict[str, object],
    roles: list[str],
    message: str,
) -> None:
    write_csv(server_mode, A, numbered(4), splits=splits or [])
    with pytest.raises(DataPlanError, match=message):
        load_sources(plan(source(0, A, split=split, roles=roles)))


@pytest.mark.parametrize(
    "rule",
    [
        {"method": "stratified", "seed": 1, "from": 0, "to": 1},
        {"method": "random", "seed": 1, "from": 0},
        {"method": "random", "seed": "1", "from": 0, "to": 1},
    ],
)
def test_a_rule_row_this_release_cannot_read_is_refused(
    server_mode: Path, rule: dict[str, object]
) -> None:
    write_csv(server_mode, A, numbered(4), splits=[{"split_name": "train", "rule": rule}])
    with pytest.raises(DataPlanError, match="newer dagnam"):
        load_sources(plan(source(0, A, split=DECLARED, roles=["training"])))


@pytest.mark.parametrize("label_map", [{"cat": 0}, {"fish": 0}])
def test_a_class_name_missing_from_the_label_map(
    server_mode: Path, label_map: dict[str, int]
) -> None:
    write_csv(server_mode, A, numbered(4))
    with pytest.raises(DataPlanError, match="dog"):
        load_sources(plan(source(0, A, label_map=label_map)))


def test_pooled_classes_need_a_label_map(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(4))
    write_csv(server_mode, B, numbered(4))
    with pytest.raises(DataPlanError, match="label_map"):
        load_sources(plan(source(0, A, label_map={}), source(1, B, label_map={})))


def test_one_source_without_a_label_map_keeps_the_dataset_encoding(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(4), class_names=["dog", "cat"])
    pool = load_sources(
        plan(source(0, A, label_map={}, split={"method": "random", "shares": {"train": 1}}))
    )
    loader: Any = pool.to_pytorch_loader(split="train", num_workers=0, shuffle=False)
    assert [int(loader.dataset[i][1]) for i in range(4)] == [1, 0, 1, 0]


def test_numeric_targets_pool_without_a_label_map(server_mode: Path) -> None:
    write_csv(server_mode, A, [(1.0, "2.5")])
    write_csv(server_mode, B, [(3.0, "4.5")])
    all_train = {"method": "random", "shares": {"train": 1}}
    pool = load_sources(
        plan(
            source(0, A, split=all_train, target_kind="numeric", label_map={}),
            source(1, B, split=all_train, target_kind="numeric", label_map={}),
        )
    )
    loader: Any = pool.to_pytorch_loader(split="train", num_workers=0, shuffle=False)
    assert [float(loader.dataset[i][1][0]) for i in range(2)] == [2.5, 4.5]


@pytest.mark.parametrize(
    ("input_column", "target_column", "message"),
    [("missing", "label", "missing"), ("x", None, "target column"), ("x", "nope", "target column")],
)
def test_a_binding_the_table_cannot_satisfy(
    server_mode: Path, input_column: str, target_column: str | None, message: str
) -> None:
    write_csv(server_mode, A, numbered(4))
    with pytest.raises(DataPlanError, match=message):
        load_sources(plan(source(0, A, input_column=input_column, target_column=target_column)))


def test_without_an_input_column_the_features_are_every_column_but_the_target(
    server_mode: Path,
) -> None:
    root = server_mode / A
    root.mkdir()
    (root / "data.csv").write_text("a,id,b,label\n1,7,2,cat\n", encoding="utf-8")
    write_sidecar(server_mode, A, root, ["data.csv"])
    other = server_mode / B
    other.mkdir()
    (other / "data.csv").write_text("b,a,label\n20,10,dog\n", encoding="utf-8")
    write_sidecar(
        server_mode, B, other, ["data.csv"], column_roles={"a": "feature", "b": "feature"}
    )
    all_train = {"method": "random", "shares": {"train": 1}}
    with pytest.raises(DataPlanError, match="same shape"):
        load_sources(
            plan(
                source(0, A, split=all_train, input_column=None),
                source(1, B, split=all_train, input_column=None),
            )
        )
    write_sidecar(server_mode, A, root, ["data.csv"], column_roles={"a": "feature", "b": "feature"})
    pool = load_sources(
        plan(
            source(0, A, split=all_train, input_column=None),
            source(1, B, split=all_train, input_column=None),
        )
    )
    loader: Any = pool.to_pytorch_loader(split="train", num_workers=0, shuffle=False)
    # The same names in another order are matched by name, not by position.
    assert [loader.dataset[i][0].tolist() for i in range(2)] == [[1.0, 2.0], [10.0, 20.0]]


def test_a_part_no_source_covers_and_an_unknown_part(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(4))
    pool = load_sources(plan(source(0, A, roles=["training"])))
    for split in ("val", "eval_holdout"):
        with pytest.raises(DataPlanError, match=split):
            pool.to_pytorch_loader(split=split)


def test_an_empty_training_pool_is_refused(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(4))
    pool = load_sources(plan(source(0, A, split={"method": "random", "shares": {"test": 1}})))
    with pytest.raises(DataPlanError, match="no rows"):
        pool.to_pytorch_loader(split="train")


def test_a_format_that_cannot_be_pooled(server_mode: Path) -> None:
    write_sidecar(server_mode, A, server_mode, [f"{A}.meta.json"], format="parquet")
    with pytest.raises(DataPlanError, match="parquet"):
        load_sources(plan(source(0, A)))


def test_load_sources_is_public() -> None:
    assert dagnam.load_sources is load_sources
    assert issubclass(DataPlanError, dagnam.DagnamError)


def test_a_second_source_with_other_column_names_keeps_its_own_order(server_mode: Path) -> None:
    for dataset_id, header, row in ((A, "a,b,label", "1,2,cat"), (B, "c,d,label", "3,4,dog")):
        root = server_mode / dataset_id
        root.mkdir()
        (root / "data.csv").write_text(f"{header}\n{row}\n", encoding="utf-8")
        write_sidecar(server_mode, dataset_id, root, ["data.csv"])
    all_train = {"method": "random", "shares": {"train": 1}}
    pool = load_sources(
        plan(
            source(0, A, split=all_train, input_column=None),
            source(1, B, split=all_train, input_column=None),
        )
    )
    loader: Any = pool.to_pytorch_loader(split="train", num_workers=0, shuffle=False)
    assert [loader.dataset[i][0].tolist() for i in range(2)] == [[1.0, 2.0], [3.0, 4.0]]


def test_an_alias_is_used_when_the_plain_name_is_absent(server_mode: Path) -> None:
    splits = [
        {"split_name": "Training", "member_row_indices": [1]},
        {"split_name": "ignored", "rule": "not a rule"},
        "not an entry",
    ]
    write_csv(server_mode, A, numbered(3), splits=splits)
    pool = load_sources(plan(source(0, A, split=DECLARED, roles=["training"])))
    assert _features(pool, "train") == [1.0]


@pytest.mark.parametrize("kind", ["identity", "tokenize"])
def test_any_target_encoded_per_source_needs_a_label_map(server_mode: Path, kind: str) -> None:
    write_csv(server_mode, A, numbered(4))
    write_csv(server_mode, B, numbered(4))
    with pytest.raises(DataPlanError, match="label_map"):
        load_sources(
            plan(
                source(0, A, target_kind=kind, label_map={}),
                source(1, B, target_kind=kind, label_map={}),
            )
        )


def test_the_pool_shuffles_with_the_plan_seed_not_a_source_seed(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(4))
    split = {"method": "random", "shares": {"train": 1}, "seed": 3}
    assert load_sources(plan(source(0, A, split=split), seed=7))._seed == 7
