"""Reading typed fields out of a dataset's ``/meta`` payload."""

from __future__ import annotations

import pytest

from dagnam._types import JsonObject, JsonValue
from dagnam.data.dataset.metadata import (
    optional_json_object,
    optional_str_list,
    parse_split_membership,
    required_int,
    required_str,
)


def test_required_fields_are_returned_as_their_type() -> None:
    meta: JsonObject = {"name": "toy", "num_samples": 3}
    assert required_str(meta, "name") == "toy"
    assert required_int(meta, "num_samples") == 3


def test_required_str_rejects_another_type() -> None:
    with pytest.raises(TypeError, match="'name' must be a string"):
        required_str({"name": 1}, "name")


@pytest.mark.parametrize("value", ["3", True, 3.0, None])
def test_required_int_rejects_another_type(value: JsonValue) -> None:
    with pytest.raises(TypeError, match="'n' must be an integer"):
        required_int({"n": value}, "n")


def test_a_missing_required_field_is_a_key_error() -> None:
    with pytest.raises(KeyError):
        required_str({}, "id")


def test_optional_values() -> None:
    assert optional_json_object(None) is None
    assert optional_json_object({"a": 1}) == {"a": 1}
    assert optional_str_list(None) is None
    assert optional_str_list(["a", "b"]) == ["a", "b"]


@pytest.mark.parametrize("value", ["a", [1]])
def test_optional_str_list_rejects_another_shape(value: JsonValue) -> None:
    with pytest.raises(TypeError, match="class_names"):
        optional_str_list(value)


def test_only_splits_that_carry_membership_are_kept() -> None:
    meta: JsonObject = {
        "splits": [
            "junk",
            {"split_name": "train", "member_row_indices": [2, 0, True, "1"]},
            {"split_name": "val", "member_row_indices": None},
            {"split_name": 7, "member_row_indices": [1]},
        ]
    }
    assert parse_split_membership(meta) == {"train": [2, 0]}
    assert parse_split_membership({}) == {}
