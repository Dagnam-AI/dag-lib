"""A data plan is refused, never partly obeyed, when this release cannot honour it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from typing import Any

import pytest
from tests.data._plan_helpers import CATEGORY, NUMBERS, TEXT, A, B, plan, port_source, source

from dagnam import DataPlanError
from dagnam.data.plan import MAX_INPUTS, parse_plan

Mutation = Callable[[dict[str, Any]], object]


def _first(p: dict[str, Any]) -> dict[str, Any]:
    return p["sources"][0]


def test_a_plan_parses_into_the_shapes_the_loaders_take() -> None:
    parsed = parse_plan(plan(source(0, A), seed=7))
    assert len(parsed) == 1
    only = parsed[0]
    assert (only.position, only.dataset_id, only.version) == (0, A, None)
    assert only.parts == ("train", "val", "test")
    assert (only.split.method, only.split.seed) == ("random", 7)
    assert only.binding["input_column"] == "x"
    assert only.binding["target_column"] == "label"
    assert only.binding["target_transform"] == {"kind": "class_index", "params": {}}
    assert only.label_map == {"cat": 0, "dog": 1}


def test_defaults_sources_ordered_by_position_and_a_split_seed_wins() -> None:
    second = source(1, B, roles=[], split={"method": "random", "shares": {"train": 1}, "seed": 3})
    first = source(0, A, split={"method": "declared"}, label_map={})
    first["binding"] = {"fields": {"input": {}, "target": {"column": None}}}
    del first["stream"], first["version"], first["roles"]
    parsed = parse_plan({"plan": 1, "sources": [second, first]})
    assert [s.position for s in parsed] == [0, 1]
    assert parsed[0].parts == parsed[1].parts == ("train", "val", "test")
    assert parsed[0].split.seed == 42
    assert parsed[0].split.shares is None
    assert parsed[1].split.seed == 3
    assert parsed[0].binding == {"input_column": None, "target_column": None}
    assert parsed[0].label_map is None


def test_self_supervised_travels_with_the_binding() -> None:
    entry = source(0, A)
    binding: Any = entry["binding"]
    binding["self_supervised"] = {"kind": "next_token", "where": "loader"}
    assert parse_plan(plan(entry))[0].binding["self_supervised"] == {
        "kind": "next_token",
        "where": "loader",
    }


NEWER: list[tuple[str, Mutation]] = [
    ("plan 2", lambda p: p.update(plan=2)),
    ("plan true", lambda p: p.update(plan=True)),
    ("unknown plan member", lambda p: p.update(mix={})),
    ("another stream", lambda p: _first(p).update(stream="aux")),
    ("unknown source member", lambda p: _first(p).update(weight=2)),
    ("unknown method", lambda p: _first(p).update(split={"method": "stratified"})),
    ("unknown split member", lambda p: _first(p)["split"].update(by="label")),
    ("a third field", lambda p: _first(p)["binding"]["fields"].update(mask={})),
    ("a missing field", lambda p: _first(p)["binding"]["fields"].pop("input")),
    ("unknown binding member", lambda p: _first(p)["binding"].update(filter={})),
    ("unknown field member", lambda p: _first(p)["binding"]["fields"]["input"].update(window=1)),
]


@pytest.mark.parametrize(("name", "mutate"), NEWER, ids=[name for name, _ in NEWER])
def test_what_this_release_does_not_know_needs_a_newer_dagnam(name: str, mutate: Mutation) -> None:
    broken: dict[str, Any] = copy.deepcopy(plan(source(0, A)))
    mutate(broken)
    with pytest.raises(DataPlanError, match="newer dagnam"):
        parse_plan(broken)


MALFORMED: list[tuple[str, Mutation]] = [
    ("no sources", lambda p: p.update(sources=[])),
    ("sources not a list", lambda p: p.update(sources={})),
    ("seed not an integer", lambda p: p.update(seed="42")),
    ("source not an object", lambda p: p.update(sources=[1])),
    ("position missing", lambda p: _first(p).pop("position")),
    ("position twice", lambda p: p["sources"].append(dict(_first(p)))),
    ("no dataset", lambda p: _first(p).update(dataset_id="")),
    # The row hash joins its fields with this character: two (id, row) pairs would hash alike.
    ("separator in the dataset id", lambda p: _first(p).update(dataset_id="a\x1fb")),
    ("version not text", lambda p: _first(p).update(version=3)),
    ("roles not a list", lambda p: _first(p).update(roles="training")),
    ("unknown role", lambda p: _first(p).update(roles=["train"])),
    ("no split", lambda p: _first(p).pop("split")),
    ("random without shares", lambda p: _first(p)["split"].pop("shares")),
    ("share of an unknown part", lambda p: _first(p)["split"].update(shares={"dev": 0.1})),
    (
        "share of zero",
        lambda p: _first(p)["split"].update(shares={"train": 0.9, "val": 0.1, "test": 0}),
    ),
    ("share above one", lambda p: _first(p)["split"].update(shares={"test": 1.5})),
    ("share not a number", lambda p: _first(p)["split"].update(shares={"test": "0.1"})),
    ("shares over one", lambda p: _first(p)["split"].update(shares={"train": 0.9, "test": 0.2})),
    ("shares under one", lambda p: _first(p)["split"].update(shares={"train": 0.5, "test": 0.1})),
    ("only one share", lambda p: _first(p)["split"].update(shares={"val": 0.1})),
    ("no shares at all", lambda p: _first(p)["split"].update(shares={})),
    ("a dataset twice", lambda p: p["sources"].append({**_first(p), "position": 1})),
    ("no binding", lambda p: _first(p).pop("binding")),
    ("column not text", lambda p: _first(p)["binding"]["fields"]["input"].update(column=1)),
    (
        "transform not an object",
        lambda p: _first(p)["binding"]["fields"]["input"].update(transform=1),
    ),
    ("label map not numbers", lambda p: _first(p)["binding"].update(label_map={"cat": "0"})),
    ("label map a list", lambda p: _first(p)["binding"].update(label_map=[1])),
    ("negative class", lambda p: _first(p)["binding"].update(label_map={"cat": -1})),
]


@pytest.mark.parametrize(("name", "mutate"), MALFORMED, ids=[name for name, _ in MALFORMED])
def test_a_malformed_plan_is_refused(name: str, mutate: Mutation) -> None:
    broken: dict[str, Any] = copy.deepcopy(plan(source(0, A)))
    mutate(broken)
    with pytest.raises(DataPlanError):
        parse_plan(broken)


def test_shares_that_add_to_one_within_rounding_are_accepted() -> None:
    split = {"method": "random", "shares": {"train": 0.7, "val": 0.2, "test": 0.1000001}}
    assert parse_plan(plan(source(0, A, split=split)))[0].split.shares == split["shares"]


def test_a_transform_may_be_left_out() -> None:
    entry = source(0, A)
    binding: Any = entry["binding"]
    del binding["fields"]["input"]["transform"]
    parsed = parse_plan(plan(entry))[0]
    assert "input_transform" not in parsed.binding
    assert "target_transform" in parsed.binding


def test_a_plan_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(DataPlanError, match="must be an object"):
        parse_plan([])


@pytest.mark.parametrize("written", [B, B.upper(), B.replace("-", ""), f"{{{B}}}"])
def test_a_uuid_is_read_in_the_one_form_the_server_writes(written: str) -> None:
    # The row hash takes this string, so the lowercase form must stay exactly as it was.
    assert parse_plan(plan(source(0, written)))[0].dataset_id == B


def test_one_dataset_written_in_two_cases_is_still_one_dataset() -> None:
    with pytest.raises(DataPlanError, match="two sources"):
        parse_plan(plan(source(0, B), source(1, B.upper())))


def test_an_id_that_is_not_a_uuid_is_left_as_written() -> None:
    assert parse_plan(plan(source(0, "My-Digits")))[0].dataset_id == "My-Digits"


def _fields(p: dict[str, Any]) -> dict[str, Any]:
    return _first(p)["binding"]["fields"]


def _params(p: dict[str, Any]) -> dict[str, Any]:
    return _fields(p)["text"]["transform"]["params"]


def test_named_inputs_parse_in_the_plans_order() -> None:
    only = parse_plan(plan(port_source(0, A)))[0]
    assert [field.name for field in only.inputs] == ["numbers", "text"]
    numbers, text = only.inputs
    assert (numbers.column, numbers.columns) == (None, ("price", "weight"))
    assert numbers.transform == {"kind": "identity", "params": {}}
    assert (text.column, text.columns) == ("caption", None)
    assert text.transform == {
        "kind": "tokenize",
        "params": {"vocab_size": 50, "sequence_length": 4},
    }
    assert only.binding == {
        "target_column": "label",
        "target_transform": {"kind": "class_index", "params": {}},
    }
    assert only.label_map == {"cat": 0, "dog": 1}


def test_a_plan_with_one_input_has_no_named_inputs() -> None:
    only = parse_plan(plan(source(0, A)))[0]
    assert only.inputs == ()
    assert only.binding["input_column"] == "x"


def test_eight_inputs_are_the_most() -> None:
    eight = {f"text_{i}": {**TEXT, "column": f"caption_{i}"} for i in range(8)}
    assert len(parse_plan(plan(port_source(0, A, inputs=eight)))[0].inputs) == 8


PORTS_NEWER: list[tuple[str, Mutation]] = [
    ("fields not an object", lambda p: _first(p)["binding"].update(fields=[])),
    ("one named input", lambda p: _fields(p).pop("text")),
    (
        "nine inputs",
        lambda p: _fields(p).update(
            {f"extra_{i}": {**TEXT, "column": f"caption_{i}"} for i in range(7)}
        ),
    ),
    ("a name with a capital", lambda p: _fields(p).update(Text=_fields(p).pop("text"))),
    (
        "a name that starts with a digit",
        lambda p: _fields(p).update({"2nd": _fields(p).pop("text")}),
    ),
    ("a name with a space", lambda p: _fields(p).update({"my text": _fields(p).pop("text")})),
    ("a name that is not ASCII", lambda p: _fields(p).update({"t\u00e9": _fields(p).pop("text")})),
    ("a name of 33 letters", lambda p: _fields(p).update({"a" * 33: _fields(p).pop("text")})),
    ("the old input beside a named one", lambda p: _fields(p).update(input=_fields(p).pop("text"))),
    ("no target", lambda p: _fields(p).pop("target")),
    (
        "a transform this release does not know",
        lambda p: _fields(p)["text"].update(transform={"kind": "one_hot", "params": {}}),
    ),
    ("an unknown input member", lambda p: _fields(p)["text"].update(window=1)),
    (
        "an unknown transform member",
        lambda p: _fields(p)["text"]["transform"].update(lowercase=True),
    ),
    (
        "an unknown tokenize setting",
        lambda p: _fields(p)["text"]["transform"]["params"].update(stride=1),
    ),
    (
        "a setting on number columns",
        lambda p: _fields(p)["numbers"]["transform"]["params"].update(scale=1),
    ),
    (
        "a self-supervised target",
        lambda p: _first(p)["binding"].update(
            self_supervised={"kind": "next_token", "where": "loader"}
        ),
    ),
]


@pytest.mark.parametrize(("name", "mutate"), PORTS_NEWER, ids=[name for name, _ in PORTS_NEWER])
def test_named_inputs_this_release_cannot_read_need_a_newer_dagnam(
    name: str, mutate: Mutation
) -> None:
    broken: dict[str, Any] = copy.deepcopy(plan(port_source(0, A)))
    mutate(broken)
    with pytest.raises(DataPlanError, match="newer dagnam"):
        parse_plan(broken)


PORTS_MALFORMED: list[tuple[str, Mutation]] = [
    ("both column and columns", lambda p: _fields(p)["text"].update(columns=["caption"])),
    ("a list to tokenize", lambda p: _fields(p)["text"].update(column=None, columns=["caption"])),
    ("one column as numbers", lambda p: _fields(p)["numbers"].update(columns=None, column="price")),
    ("no columns", lambda p: _fields(p)["numbers"].update(columns=[])),
    ("a column that is not text", lambda p: _fields(p)["numbers"].update(columns=["price", 3])),
    (
        "a column twice in one input",
        lambda p: _fields(p)["numbers"].update(columns=["price", "price"]),
    ),
    (
        "a column in two inputs",
        lambda p: _fields(p)["numbers"].update(columns=["price", "caption"]),
    ),
    (
        "the target as an input column",
        lambda p: _fields(p)["numbers"].update(columns=["price", "label"]),
    ),
    ("a target with no column", lambda p: _fields(p)["target"].update(column=None)),
    ("no transform", lambda p: _fields(p)["text"].pop("transform")),
    ("a transform that is not an object", lambda p: _fields(p)["text"].update(transform=1)),
    ("no kind", lambda p: _fields(p)["text"]["transform"].pop("kind")),
    ("a kind that is a list", lambda p: _fields(p)["text"]["transform"].update(kind=["tokenize"])),
    ("no params to tokenize with", lambda p: _fields(p)["text"]["transform"].pop("params")),
    ("params a list", lambda p: _fields(p)["text"]["transform"].update(params=[])),
    ("vocab_size true", lambda p: _params(p).update(vocab_size=True)),
    ("vocab_size as text", lambda p: _params(p).update(vocab_size="50")),
    ("vocab_size null", lambda p: _params(p).update(vocab_size=None)),
    ("vocab_size of one", lambda p: _params(p).update(vocab_size=1)),
    ("sequence_length of zero", lambda p: _params(p).update(sequence_length=0)),
    ("sequence_length below zero", lambda p: _params(p).update(sequence_length=-4)),
]


@pytest.mark.parametrize(
    ("name", "mutate"), PORTS_MALFORMED, ids=[name for name, _ in PORTS_MALFORMED]
)
def test_malformed_named_inputs_are_refused(name: str, mutate: Mutation) -> None:
    broken: dict[str, Any] = copy.deepcopy(plan(port_source(0, A)))
    mutate(broken)
    with pytest.raises(DataPlanError, match="Data plan"):
        parse_plan(broken)


def test_pooled_sources_give_the_same_inputs_and_number_columns() -> None:
    swapped = {"numbers": {**NUMBERS, "columns": ["weight", "price"]}, "text": TEXT}
    with pytest.raises(DataPlanError, match="same inputs"):
        parse_plan(plan(port_source(0, A), port_source(1, B, inputs=swapped)))
    with pytest.raises(DataPlanError, match="same inputs"):
        parse_plan(plan(port_source(0, A), source(1, B)))
    otherwise_named = {"figures": NUMBERS, "text": TEXT}
    with pytest.raises(DataPlanError, match="same inputs"):
        parse_plan(plan(port_source(0, A), port_source(1, B, inputs=otherwise_named)))
    reordered = {"text": TEXT, "numbers": NUMBERS}
    with pytest.raises(DataPlanError, match="same inputs"):
        parse_plan(plan(port_source(0, A), port_source(1, B, inputs=reordered)))
    # A text input may be named differently in each source: the plan says which column it is.
    renamed = {"numbers": NUMBERS, "text": {**TEXT, "column": "review"}}
    assert len(parse_plan(plan(port_source(0, A), port_source(1, B, inputs=renamed)))) == 2


@pytest.mark.parametrize("param", ["vocab_size", "sequence_length"])
def test_pooled_sources_give_the_same_transform_for_each_input(param: str) -> None:
    other: dict[str, Any] = copy.deepcopy(dict(TEXT))
    other["transform"]["params"][param] += 1
    second = port_source(1, B, inputs={"numbers": NUMBERS, "text": other})
    with pytest.raises(DataPlanError, match="same inputs"):
        parse_plan(plan(port_source(0, A), second))


def test_a_transform_without_params_is_the_one_with_none_in_it() -> None:
    bare = {"numbers": {**NUMBERS, "transform": {"kind": "identity"}}, "text": TEXT}
    parsed = parse_plan(plan(port_source(0, A), port_source(1, B, inputs=bare)))
    # Each source keeps its transform as it was written.
    assert parsed[1].inputs[0].transform == {"kind": "identity"}


def test_a_name_of_32_letters_and_the_least_text_settings_are_accepted() -> None:
    least: dict[str, Any] = copy.deepcopy(dict(TEXT))
    least["transform"]["params"] = {"vocab_size": 2, "sequence_length": 1}
    inputs = {"numbers": NUMBERS, "a" * 32: least}
    assert parse_plan(plan(port_source(0, A, inputs=inputs)))[0].inputs[1].name == "a" * 32


def test_too_many_inputs_are_counted_in_the_message() -> None:
    nine = {f"text_{i}": {**TEXT, "column": f"caption_{i}"} for i in range(9)}
    with pytest.raises(DataPlanError, match="9 inputs"):
        parse_plan(plan(port_source(0, A, inputs=nine)))


PHOTO: dict[str, Any] = {
    "column": "image",
    "transform": {"kind": "image_resize", "params": {"size": [8, 6]}},
}


def test_a_picture_input_names_one_column_and_a_size() -> None:
    parsed = parse_plan(plan(port_source(0, A, inputs={"photo": PHOTO, "numbers": NUMBERS})))
    first = parsed[0].inputs[0]
    assert (first.name, first.column, first.columns) == ("photo", "image", None)
    assert first.transform == PHOTO["transform"]


@pytest.mark.parametrize(
    "change",
    [
        {"column": None, "columns": ["image"]},
        {"transform": {"kind": "image_resize", "params": {}}},
        {"transform": {"kind": "image_resize"}},
        {"transform": {"kind": "image_resize", "params": {"size": 8}}},
        {"transform": {"kind": "image_resize", "params": {"size": [8]}}},
        {"transform": {"kind": "image_resize", "params": {"size": [8, 8, 3]}}},
        {"transform": {"kind": "image_resize", "params": {"size": [8, 0]}}},
        {"transform": {"kind": "image_resize", "params": {"size": [8, 6.5]}}},
        {"transform": {"kind": "image_resize", "params": {"size": [True, 8]}}},
    ],
)
def test_a_malformed_picture_input_is_refused(change: dict[str, Any]) -> None:
    photo = {**copy.deepcopy(PHOTO), **change}
    with pytest.raises(DataPlanError, match="Data plan"):
        parse_plan(plan(port_source(0, A, inputs={"photo": photo, "numbers": NUMBERS})))


def test_a_picture_setting_this_release_does_not_know_needs_a_newer_dagnam() -> None:
    photo = copy.deepcopy(PHOTO)
    photo["transform"]["params"]["crop"] = "center"
    with pytest.raises(DataPlanError, match="newer dagnam"):
        parse_plan(plan(port_source(0, A, inputs={"photo": photo, "numbers": NUMBERS})))


@pytest.mark.parametrize(
    ("other", "named"),
    [
        (
            {
                "photo": {
                    **PHOTO,
                    "transform": {"kind": "image_resize", "params": {"size": [9, 6]}},
                },
                "numbers": NUMBERS,
            },
            "photo",
        ),
        ({"photo": PHOTO, "numbers": NUMBERS, "text": TEXT}, "text"),
    ],
)
def test_sources_whose_inputs_differ_are_refused_by_the_input_name(
    other: dict[str, Any], named: str
) -> None:
    mine = port_source(0, A, inputs={"photo": PHOTO, "numbers": NUMBERS})
    theirs = port_source(1, B, inputs=other)
    with pytest.raises(DataPlanError, match=f"input '{named}' differs"):
        parse_plan(plan(mine, theirs))


MIXED: Mapping[str, Mapping[str, object]] = {"numbers": NUMBERS, "country": CATEGORY}


def _category(**params: object) -> dict[str, Any]:
    """The category field with these params in place of its own."""
    field: dict[str, Any] = copy.deepcopy(dict(CATEGORY))
    field["transform"]["params"] = params
    return field


def test_a_category_input_names_one_column_and_carries_its_class_list() -> None:
    field = parse_plan(plan(port_source(0, A, inputs=MIXED)))[0].inputs[1]
    assert (field.name, field.column, field.columns) == ("country", "country", None)
    assert field.transform == CATEGORY["transform"]


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"classes": []},
        {"classes": "DE"},
        {"classes": {"DE": 0}},
        {"classes": ["DE", "DE"]},
        {"classes": ["DE", 1]},
        {"classes": ["DE", ["FR"]]},
    ],
    ids=["none", "empty", "text", "map", "repeated", "number", "nested"],
)
def test_a_category_input_needs_a_list_of_different_names(params: dict[str, object]) -> None:
    inputs = {"numbers": NUMBERS, "country": _category(**params)}
    with pytest.raises(DataPlanError, match="country classes must be a list of different names"):
        parse_plan(plan(port_source(0, A, inputs=inputs)))


def test_a_category_input_takes_one_column_and_no_setting_this_release_does_not_know() -> None:
    listed = {"columns": ["country"], "transform": CATEGORY["transform"]}
    with pytest.raises(DataPlanError, match=r"must name one column \(a category\)\.$"):
        parse_plan(plan(port_source(0, A, inputs={"numbers": NUMBERS, "country": listed})))
    words = {"columns": ["caption"], "transform": TEXT["transform"]}
    with pytest.raises(
        DataPlanError, match=r"\(text to tokenize, or pictures\), or list its number"
    ):
        parse_plan(plan(port_source(0, A, inputs={"numbers": NUMBERS, "text": words})))
    extra = _category(classes=["DE"], other=True)
    with pytest.raises(DataPlanError, match="newer dagnam"):
        parse_plan(plan(port_source(0, A, inputs={"numbers": NUMBERS, "country": extra})))


def test_pooled_sources_give_a_category_input_the_same_class_list() -> None:
    shorter = {"numbers": NUMBERS, "country": _category(classes=["DE", "FR"])}
    with pytest.raises(DataPlanError, match="input 'country' differs"):
        parse_plan(plan(port_source(0, A, inputs=MIXED), port_source(1, B, inputs=shorter)))
    # The same list, read from a column with another name in the second table.
    renamed = {"numbers": NUMBERS, "country": {**CATEGORY, "column": "land"}}
    pooled = plan(port_source(0, A, inputs=MIXED), port_source(1, B, inputs=renamed))
    assert len(parse_plan(pooled)) == 2


def test_generated_code_tells_this_release_by_the_name_max_inputs() -> None:
    """Generated training code imports ``MAX_INPUTS`` to check that named inputs are read.

    Renaming or moving it makes that code refuse this release.
    """
    assert MAX_INPUTS == 8
