"""Parse a data plan, refusing anything this release would otherwise ignore.

A plan is ``{"plan": 1, "seed", "sources": [{"position", "stream", "dataset_id",
"version", "roles", "split", "binding": {"fields": {"input", "target"},
"label_map"}}]}``. A member, stream, field or split method this release does not
know is refused: obeying only part of a plan would train on the wrong rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import cast
import uuid

from dagnam._core.exceptions import DataPlanError

#: A source's roles, and the part each one fills. This order is the order of ``parts``.
ROLE_PARTS = {"training": "train", "validation": "val", "testing": "test"}
PARTS = tuple(ROLE_PARTS.values())
_METHODS = ("random", "declared")
_SOURCE_KEYS = ("position", "stream", "dataset_id", "version", "roles", "split", "binding")


@dataclass(frozen=True)
class SplitRule:
    """How one source's rows are divided."""

    method: str
    shares: dict[str, float] | None
    seed: int


@dataclass(frozen=True)
class PlanSource:
    """One source of a plan, with its binding in the shape the loaders take."""

    position: int
    dataset_id: str
    version: str | None
    parts: tuple[str, ...]
    split: SplitRule
    binding: dict[str, object]
    label_map: dict[str, int] | None


def _newer(what: str) -> DataPlanError:
    return DataPlanError(f"This data plan has {what}, which needs a newer dagnam.")


def _object(value: object, what: str, known: Sequence[str]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise DataPlanError(f"Data plan: {what} must be an object.")
    members = dict(cast("Mapping[str, object]", value))
    if unknown := sorted(set(members) - set(known)):
        raise _newer(f"{what} member(s) {unknown}")
    return members


def _integer(value: object, what: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise DataPlanError(f"Data plan: {what} must be an integer.")


def parse_plan(plan: object) -> list[PlanSource]:
    """Return the plan's sources in ``position`` order.

    Raises:
        DataPlanError: the plan is malformed, or asks for something this release
            does not know.
    """
    if isinstance(plan, Mapping):
        version = cast("Mapping[str, object]", plan).get("plan")
        if type(version) is not int or version != 1:
            raise _newer(f"version {version!r}")
    members = _object(plan, "the plan", ("plan", "seed", "sources"))
    seed = _integer(members.get("seed", 42), "seed")
    raw = members.get("sources")
    if not isinstance(raw, list) or not raw:
        raise DataPlanError("Data plan: sources must be a non-empty list.")
    sources = [_source(item, seed) for item in cast("list[object]", raw)]
    if len({source.position for source in sources}) != len(sources):
        raise DataPlanError("Data plan: two sources have the same position.")
    if len({source.dataset_id for source in sources}) != len(sources):
        # Each would split the same rows with its own seed: trained on in one, tested in another.
        raise DataPlanError("Data plan: a dataset appears in two sources.")
    return sorted(sources, key=lambda source: source.position)


def _source(value: object, seed: int) -> PlanSource:
    members = _object(value, "a source", _SOURCE_KEYS)
    position = _integer(members.get("position"), "position")
    if (stream := members.get("stream", "main")) != "main":
        raise _newer(f"stream {stream!r}")
    dataset_id = members.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise DataPlanError(f"Data plan: source {position} names no dataset.")
    if "\x1f" in dataset_id:  # ``assign.unit`` separates the fields it hashes with it
        raise DataPlanError(f"Data plan: source {position} has a dataset id with a control byte.")
    version = members.get("version")
    if version is not None and not isinstance(version, str):
        raise DataPlanError(f"Data plan: source {position} has a version that is not text.")
    binding, label_map = _binding(members.get("binding"))
    return PlanSource(
        position=position,
        dataset_id=_canonical(dataset_id),
        version=version,
        parts=_parts(members.get("roles")),
        split=_split(members.get("split"), seed),
        binding=binding,
        label_map=label_map,
    )


def _canonical(dataset_id: str) -> str:
    """A UUID in the one form the server writes; any other id as it was given."""
    try:
        return str(uuid.UUID(dataset_id))
    except ValueError:
        return dataset_id


def _parts(roles: object) -> tuple[str, ...]:
    if roles is None or roles == []:
        return PARTS
    if not isinstance(roles, list) or any(role not in list(ROLE_PARTS) for role in roles):
        raise DataPlanError(f"Data plan: roles must be a list of {list(ROLE_PARTS)}.")
    return tuple(part for role, part in ROLE_PARTS.items() if role in roles)


def _split(value: object, seed: int) -> SplitRule:
    members = _object(value, "split", ("method", "shares", "seed"))
    method = members.get("method")
    if not isinstance(method, str) or method not in _METHODS:
        raise _newer(f"split method {method!r}")
    shares = _shares(members.get("shares"))
    if method == "random" and shares is None:
        raise DataPlanError("Data plan: a random split needs shares.")
    return SplitRule(method, shares, _integer(members.get("seed", seed), "split seed"))


def _shares(value: object) -> dict[str, float] | None:
    if value is None:
        return None
    shares: dict[str, float] = {}
    for part, share in _object(value, "shares", PARTS).items():
        if isinstance(share, bool) or not isinstance(share, int | float) or not 0 < share <= 1:
            raise DataPlanError(f"Data plan: the {part} share must be a number above 0, at most 1.")
        shares[part] = float(share)
    if abs(math.fsum(shares.values()) - 1) > 1e-6:
        raise DataPlanError("Data plan: shares must add up to 1.")
    return shares


def _binding(value: object) -> tuple[dict[str, object], dict[str, int] | None]:
    members = _object(value, "binding", ("fields", "label_map", "self_supervised"))
    fields = members.get("fields")
    if not isinstance(fields, Mapping) or set(cast("Mapping[str, object]", fields)) != {
        "input",
        "target",
    }:
        raise _newer("a field set other than input and target")
    binding: dict[str, object] = {}
    for name in ("input", "target"):
        field = _object(
            cast("Mapping[str, object]", fields)[name], f"{name} field", ("column", "transform")
        )
        column = field.get("column")
        if column is not None and not isinstance(column, str):
            raise DataPlanError(f"Data plan: the {name} column must be text.")
        binding[f"{name}_column"] = column
        if (transform := field.get("transform")) is not None:
            if not isinstance(transform, Mapping):
                raise DataPlanError(f"Data plan: the {name} transform must be an object.")
            binding[f"{name}_transform"] = dict(cast("Mapping[str, object]", transform))
    if (self_supervised := members.get("self_supervised")) is not None:
        binding["self_supervised"] = self_supervised
    return binding, _label_map(members.get("label_map"))


def _label_map(value: object) -> dict[str, int] | None:
    if value is None or value == {}:
        return None
    if isinstance(value, Mapping):
        entries = cast("Mapping[object, object]", value)
        if all(
            isinstance(name, str) and type(code) is int and code >= 0
            for name, code in entries.items()
        ):
            return dict(cast("Mapping[str, int]", entries))
    raise DataPlanError("Data plan: label_map must map class names to class numbers.")
