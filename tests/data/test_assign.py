"""The stable row assignment: a row's split depends on the row, not on its position."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from dagnam.data.assign import in_range, part, unit

VECTORS = cast(
    "list[dict[str, str | int]]",
    json.loads((Path(__file__).parent / "assign_vectors.json").read_text(encoding="utf-8")),
)
SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}
DATASET = "11111111-1111-4111-8111-111111111111"


def _parts(rows: int, shares: dict[str, float], dataset_id: str = DATASET) -> dict[str, str]:
    return {str(i): part(unit(42, dataset_id, str(i)), shares) for i in range(rows)}


def test_the_committed_vectors() -> None:
    assert len(VECTORS) == 20
    for vector in VECTORS:
        u = unit(cast("int", vector["seed"]), str(vector["dataset_id"]), str(vector["row"]))
        assert f"{u:.12f}" == vector["u"], vector


@pytest.mark.parametrize(
    ("u", "expected"),
    [
        (0.0, "test"),
        (0.0999, "test"),
        (0.1, "val"),
        (0.1999, "val"),
        (0.2, "train"),
        (0.999, "train"),
    ],
)
def test_test_takes_the_lowest_numbers_then_validation(u: float, expected: str) -> None:
    assert part(u, SHARES) == expected


def test_a_missing_share_is_zero() -> None:
    assert part(0.0, {"train": 1.0}) == "train"
    assert part(0.999, {"test": 1.0}) == "test"
    assert part(0.999, {"val": 1.0}) == "val"


def test_in_range_includes_the_low_end_only() -> None:
    assert in_range(0.1, 0.1, 0.2)
    assert not in_range(0.2, 0.1, 0.2)
    assert not in_range(0.0999, 0.1, 0.2)


def test_the_shares_are_approximately_honoured() -> None:
    parts = list(_parts(10_000, SHARES).values())
    assert 900 < parts.count("test") < 1100
    assert 900 < parts.count("val") < 1100


def test_adding_rows_moves_no_existing_row() -> None:
    before = _parts(500, SHARES)
    after = _parts(5000, SHARES)
    assert {row: after[row] for row in before} == before


def test_raising_the_train_share_moves_rows_out_of_validation_only() -> None:
    before = _parts(2000, SHARES)
    after = _parts(2000, {"train": 0.85, "val": 0.05, "test": 0.1})
    moved = {row for row in before if before[row] != after[row]}
    assert moved
    assert all(before[row] == "val" and after[row] == "train" for row in moved)


def test_another_dataset_changes_nothing_and_has_its_own_numbers() -> None:
    alone = _parts(200, SHARES)
    other = _parts(200, SHARES, dataset_id="9f0c2b6e-3d57-4a1a-8f2e-6b1d4c7a9e05")
    assert _parts(200, SHARES) == alone
    assert other != alone
