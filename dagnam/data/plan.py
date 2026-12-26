"""Parse a data plan, refusing anything this release would otherwise ignore.

A plan is ``{"plan": 1, "seed", "sources": [{"position", "stream", "dataset_id",
"version", "roles", "split", "binding": {"fields", "label_map"}}]}``. The fields
are ``{"input", "target"}``, or two to eight named inputs and ``"target"``. A
member, stream, field or split method this release does not know is refused:
obeying only part of a plan would train on the wrong rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
import math
import re
from typing import cast
import uuid

from dagnam._core.exceptions import DataPlanError

#: A source's roles, and the part each one fills. This order is the order of ``parts``.
ROLE_PARTS = {"training": "train", "validation": "val", "testing": "test"}
PARTS = tuple(ROLE_PARTS.values())
_METHODS = ("random", "declared")
_SOURCE_KEYS = ("position", "stream", "dataset_id", "version", "roles", "split", "binding")
#: The most named inputs one design has.
MAX_INPUTS = 8
_INPUT_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
#: What an input of a table can be in this release (text to tokenize, number columns as they are,
#: a column of picture paths, or a category column): per kind, the whole-number settings it needs
#: and the least each may be.
_INPUT_PARAMS: dict[str, dict[str, int]] = {
    "tokenize": {"vocab_size": 2, "sequence_length": 1},
    "identity": {},
    "image_resize": {},
    "class_index": {},
}
_ONE_INPUT = "a field set other than input and target"


@dataclass(frozen=True)
class PlanInput:
    """One named input of a source.

    One column to tokenize, one column of picture paths, one category column, or number
    columns in order.
    """

    name: str
    column: str | None
    columns: tuple[str, ...] | None
    transform: dict[str, object]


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
    #: The named inputs, in the plan's order; empty for a source with one input.
    inputs: tuple[PlanInput, ...] = ()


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


def picture_size(value: object, name: str) -> None:
    """Refuse a picture size that is not ``[height, width]``, each a whole number of at least 1."""
    sides = cast("list[object]", value) if isinstance(value, list) else []
    if len(sides) != 2 or min(_integer(side, f"{name} size") for side in sides) < 1:
        raise DataPlanError(f"Data plan: {name} size must be [height, width], each at least 1.")


def _class_list(value: object, name: str) -> None:
    """Refuse a class list that is not different names: a value's number is its place in it."""
    names = cast("list[object]", value) if isinstance(value, list) else []
    if (
        not names
        or not all(isinstance(item, str) for item in names)
        or len(set(names)) != len(names)
    ):
        raise DataPlanError(f"Data plan: {name} classes must be a list of different names.")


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
    _require_same_inputs(sources)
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
    binding, inputs, label_map = _binding(members.get("binding"))
    return PlanSource(
        position=position,
        dataset_id=_canonical(dataset_id),
        version=version,
        parts=_parts(members.get("roles")),
        split=_split(members.get("split"), seed),
        binding=binding,
        label_map=label_map,
        inputs=inputs,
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


def _field(binding: dict[str, object], name: str, value: object) -> None:
    field = _object(value, f"{name} field", ("column", "transform"))
    column = field.get("column")
    if column is not None and not isinstance(column, str):
        raise DataPlanError(f"Data plan: the {name} column must be text.")
    binding[f"{name}_column"] = column
    if (transform := field.get("transform")) is not None:
        if not isinstance(transform, Mapping):
            raise DataPlanError(f"Data plan: the {name} transform must be an object.")
        binding[f"{name}_transform"] = dict(cast("Mapping[str, object]", transform))


def _binding(
    value: object,
) -> tuple[dict[str, object], tuple[PlanInput, ...], dict[str, int] | None]:
    members = _object(value, "binding", ("fields", "label_map", "self_supervised"))
    raw = members.get("fields")
    if not isinstance(raw, Mapping):
        raise _newer(_ONE_INPUT)
    fields = cast("Mapping[str, object]", raw)
    binding: dict[str, object] = {}
    inputs: tuple[PlanInput, ...] = ()
    if set(fields) == {"input", "target"}:
        for name in ("input", "target"):
            _field(binding, name, fields[name])
        if (self_supervised := members.get("self_supervised")) is not None:
            binding["self_supervised"] = self_supervised
    else:
        inputs = _inputs(members, fields)
        _field(binding, "target", fields["target"])
        _require_own_columns(inputs, binding.get("target_column"))
    return binding, inputs, _label_map(members.get("label_map"))


def _inputs(members: Mapping[str, object], fields: Mapping[str, object]) -> tuple[PlanInput, ...]:
    """The named inputs of a binding with several, in the plan's order."""
    names = [name for name in fields if name != "target"]
    if "target" not in fields or "input" in names or len(names) < 2:
        raise _newer(_ONE_INPUT)
    if len(names) > MAX_INPUTS or not all(_INPUT_NAME.fullmatch(name) for name in names):
        raise _newer(f"{len(names)} inputs, or an input name this release does not read")
    if members.get("self_supervised") is not None:
        raise _newer("a self-supervised target with several inputs")
    return tuple(_input(name, fields[name]) for name in names)


def _input(name: str, value: object) -> PlanInput:
    field = _object(value, f"{name} field", ("column", "columns", "transform"))
    transform = _object(field.get("transform"), f"{name} transform", ("kind", "params"))
    kind = transform.get("kind")
    if not isinstance(kind, str):
        raise DataPlanError(f"Data plan: the {name} transform must name its kind.")
    if kind not in _INPUT_PARAMS:
        raise _newer(f"the transform {kind!r} for input {name}")
    # The loader would put its own default in place of a bad setting, so refuse it here.
    least = _INPUT_PARAMS[kind]
    pictures = kind == "image_resize"
    categories = kind == "class_index"
    known = ("size",) if pictures else ("classes",) if categories else tuple(least)
    params = _object(transform.get("params", {}), f"{name} params", known)
    for member, low in least.items():
        if _integer(params.get(member), f"{name} {member}") < low:
            raise DataPlanError(f"Data plan: {name} {member} must be at least {low}.")
    if pictures:
        picture_size(params.get("size"), name)
    if categories:
        _class_list(params.get("classes"), name)
    column, columns = field.get("column"), field.get("columns")
    one_column = kind == "tokenize" or pictures or categories
    if one_column and isinstance(column, str) and columns is None:
        return PlanInput(name, column, None, transform)
    if (
        kind == "identity"
        and column is None
        and isinstance(columns, list)
        and columns
        and all(isinstance(item, str) for item in cast("list[object]", columns))
    ):
        return PlanInput(name, None, tuple(cast("list[str]", columns)), transform)
    holds = (
        "one column (a category)"
        if categories
        else "one column (text to tokenize, or pictures), or list its number columns"
    )
    raise DataPlanError(f"Data plan: the {name} field must name {holds}.")


def _require_own_columns(inputs: Sequence[PlanInput], target: object) -> None:
    """Refuse a column that would reach two fields: the model must not be fed its own answer."""
    if not isinstance(target, str):
        raise DataPlanError("Data plan: the target column must be text.")
    used = [target]
    for field in inputs:
        used.extend(field.columns if field.columns is not None else [cast("str", field.column)])
    if len(set(used)) != len(used):
        raise DataPlanError("Data plan: a column feeds two fields.")


def _require_same_inputs(sources: Sequence[PlanSource]) -> None:
    """Refuse pooled sources whose inputs would meet in the wrong place or be read differently."""
    # A transform written without ``params`` says the same as one with none in it.
    first, *rest = (
        [(f.name, f.columns, {"params": {}, **f.transform}) for f in source.inputs]
        for source in sources
    )
    for other in rest:
        for ours, theirs in zip_longest(first, other):
            if ours != theirs:
                name = cast("tuple[str, ...]", ours or theirs)[0]
                raise DataPlanError(
                    "Data plan: every source must give the same inputs, with the same transforms "
                    f"and the same number columns in the same order; input {name!r} differs."
                )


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
