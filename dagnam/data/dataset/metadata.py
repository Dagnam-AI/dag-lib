"""Typed reads of a dataset's ``/meta`` payload."""

from __future__ import annotations

from dagnam._types import JsonObject, JsonValue, ensure_json_object


def parse_split_membership(meta: JsonObject) -> dict[str, list[int]]:
    """Extract ``{split_name: [row indices]}`` from the ``/meta`` payload.

    Only splits that actually carry membership are included; a split
    serving ``member_row_indices: null`` (a legacy row written before
    versioning) is deliberately absent, which is what makes the loaders
    fall back to the ratio partition for it.

    Tolerant of a server that has not been upgraded yet, or of a
    malformed entry: anything unrecognized is skipped rather than raising,
    because a metadata surprise must not make a dataset unloadable.
    """
    raw_splits = meta.get("splits")
    if not isinstance(raw_splits, list):
        return {}

    membership: dict[str, list[int]] = {}
    for entry in raw_splits:
        if not isinstance(entry, dict):
            continue
        name = entry.get("split_name")
        indices = entry.get("member_row_indices")
        if not isinstance(name, str) or not isinstance(indices, list):
            continue
        membership[name] = [
            index for index in indices if isinstance(index, int) and not isinstance(index, bool)
        ]
    return membership


def required_str(meta: JsonObject, key: str) -> str:
    value = meta[key]
    if isinstance(value, str):
        return value
    raise TypeError(f"Dataset metadata field {key!r} must be a string")


def required_int(meta: JsonObject, key: str) -> int:
    value = meta[key]
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(f"Dataset metadata field {key!r} must be an integer")


def optional_json_object(value: JsonValue) -> JsonObject | None:
    if value is None:
        return None
    return ensure_json_object(value)


def optional_str_list(value: JsonValue) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return [str(item) for item in value]
    raise TypeError("Dataset metadata field 'class_names' must be a list of strings")
