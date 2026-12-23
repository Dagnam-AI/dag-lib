"""This repo's copy of the shared ``text-hash`` and ``class-list`` vectors.

``vectors/text_hash_1.json`` and ``vectors/class_list.json`` are copies of the files the platform
and its serving code are held to; a change there is a new versioned file.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import polars as pl
import pytest

from dagnam import encode_text
from dagnam.data import sources
from dagnam.data._polars_utils import encode_target_series

if TYPE_CHECKING:
    from dagnam.data.dataset import DagnamDataset
    from dagnam.data.plan import PlanSource


def _cases(name: str) -> list[dict[str, Any]]:
    path = Path(__file__).parent / "vectors" / name
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


_TEXT = _cases("text_hash_1.json")
_CLASSES = _cases("class_list.json")
# The platform takes these from ``feature_schema`` and sends the list with the run
# (``target_transform.params.classes``); the library does not read ``feature_schema`` for it.
_FROM_THE_RUN = {
    "analysed values of the target column, before folders and declared values",
    "class folders, before declared values",
    "class folders need no target",
}
_OWN_RULE = [case for case in _CLASSES if case["name"] not in _FROM_THE_RUN]


@pytest.mark.parametrize("case", _TEXT, ids=[case["name"] for case in _TEXT])
def test_text_is_encoded_to_the_shared_ids(case: dict[str, Any]) -> None:
    assert encode_text(case["texts"], case["vocab"], case["length"]).tolist() == case["ids"]


@pytest.mark.parametrize("case", _CLASSES, ids=[case["name"] for case in _CLASSES])
def test_the_runs_class_list_numbers_each_class_by_its_position(case: dict[str, Any]) -> None:
    classes = case["classes"]
    binding: dict[str, object] = {
        "target_transform": {"kind": "class_index", "params": {"classes": classes}}
    }
    series = pl.Series(classes[::-1], dtype=pl.String)

    assert encode_target_series(series, None, binding).tolist() == list(range(len(classes)))[::-1]


@pytest.mark.parametrize("case", _OWN_RULE, ids=[case["name"] for case in _OWN_RULE])
def test_a_built_in_datasets_own_class_list_is_the_shared_one(case: dict[str, Any]) -> None:
    source = SimpleNamespace(binding={"target_column": case["target"]})
    dataset = SimpleNamespace(
        class_names=case["metadata"].get("class_names"), raw_meta=case["metadata"]
    )

    found = sources._class_names(cast("PlanSource", source), cast("DagnamDataset", dataset))

    assert found == case["classes"]


def test_the_cases_left_to_the_run_exist() -> None:
    assert {case["name"] for case in _CLASSES} >= _FROM_THE_RUN
