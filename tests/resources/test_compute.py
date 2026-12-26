"""Choice and pricing use only catalogue values."""

import ast
from pathlib import Path

import pytest

from dagnam._core.exceptions_platform import ComputeNotSelectableError
from dagnam._types import JsonObject
from dagnam.resources.compute import format_option, pick


def test_options_select_default_and_explicit() -> None:
    row: JsonObject = {
        "class": "demo",
        "gpu_count": 3,
        "selectable": True,
        "credits_per_hour": 19,
        "credits_min": 2,
        "credits_max": 7,
    }
    options: JsonObject = {"default": {"class": "demo", "gpu_count": 3}, "options": [row]}
    for gpu in (None, "demo", "demo:3"):
        assert pick(options, gpu) is row
    assert "19" in format_option(row)
    for gpu in ("demo:1", "demo:x", "unknown"):
        with pytest.raises(ValueError):
            pick(options, gpu)


def test_a_class_that_does_not_fit_raises_with_the_suggestion() -> None:
    row: JsonObject = {
        "class": "demo",
        "gpu_count": 1,
        "selectable": False,
        "reason": "small",
        "suggestion": {"class": "other"},
    }
    assert "small" in format_option(row)
    with pytest.raises(ComputeNotSelectableError) as caught:
        pick({"options": [row]}, "demo")
    assert caught.value.suggestion == row["suggestion"]
    with pytest.raises(ComputeNotSelectableError):
        pick({"nothing_fits": "too big"}, None)


def test_a_row_without_a_suggestion_prints_only_its_reason() -> None:
    row: JsonObject = {"class": "demo", "gpu_count": 1, "selectable": False, "reason": "in use"}
    for suggestion in ({}, {"suggestion": None}):
        assert format_option({**row, **suggestion}) == "demo:1 unavailable: in use"


@pytest.mark.parametrize(
    ("options", "message", "code", "reason_code"),
    [
        ({"nothing_fits": "too big"}, "too big", "no_gpu_tier_fits", None),
        (
            {"nothing_fits": None, "options": [{}, {"reason": "in use", "reason_code": "gpu_cap"}]},
            "in use",
            "compute_not_selectable",
            "gpu_cap",
        ),
        ({"options": [{"reason": "in use"}]}, "in use", "compute_not_selectable", None),
        ({"options": []}, "No GPU is offered by default", "no_gpu_tier_fits", None),
    ],
)
def test_no_default_says_why_and_never_none(
    options: JsonObject, message: str, code: str, reason_code: str | None
) -> None:
    with pytest.raises(ComputeNotSelectableError) as caught:
        pick(options, None)
    assert message in caught.value.message
    assert (caught.value.code, caught.value.reason_code) == (code, reason_code)


def test_no_gpu_class_or_count_is_hard_coded() -> None:
    for path in Path("dagnam").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value.upper() not in {
                    "A100",
                    "H100",
                    "L40S",
                    "B200",
                    "A10G",
                    "H200",
                    "T4",
                    "L4",
                }, path


SHARED_ROW: JsonObject = {
    "class": "demo",
    "gpu_count": 1,
    "selectable": True,
    "credits_per_hour": 100,
    "shared": {
        "offer": "demo-pool",
        "tokens_in": 11,
        "tokens_out": 22,
        "wake_fee_credits_max": 3,
        "idle_window_seconds": 300,
        "sentence_version": "shared-isolation-1",
    },
}


def test_a_shared_row_prints_the_price_the_isolation_sentence_and_the_flags() -> None:
    first, rest = format_option(SHARED_ROW).split("\n", 1)
    assert first == "demo:1 100 credits/hour"
    assert "11 credits per million input tokens and 22 credits per million output" in rest
    assert "at most 3 credits" in rest
    assert "300 seconds" in rest
    assert "Other customers' fine-tunes run in the same process." in rest
    assert (
        "--accept shared-isolation-1 --offer demo-pool --tokens-in 11 --tokens-out 22 --wake-fee-max 3"
        in rest
    )


def test_an_isolation_sentence_this_release_does_not_know_is_not_made_up() -> None:
    shared = SHARED_ROW["shared"]
    assert isinstance(shared, dict)
    said = format_option({**SHARED_ROW, "shared": {**shared, "sentence_version": "v9"}})
    assert "Other customers'" not in said
    assert "--accept" not in said  # no ready line for a statement that was not shown
    assert "pip install --upgrade dagnam" in said


def test_a_row_that_cannot_be_chosen_still_prints_the_shared_terms() -> None:
    """A workspace at its GPU cap has no free GPU, and can still switch to shared serving."""
    row: JsonObject = {**SHARED_ROW, "selectable": False, "reason": "No GPU is free."}
    first, rest = format_option(row).split("\n", 1)
    assert first == "demo:1 unavailable: No GPU is free."
    assert "--offer demo-pool" in rest
    assert "Other customers' fine-tunes" in rest


def test_the_shared_terms_say_what_is_charged_beyond_the_tokens() -> None:
    said = format_option(SHARED_ROW)
    assert "even if that first call has to be sent again" in said
    assert "charged in whole credits" in said
