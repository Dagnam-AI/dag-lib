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
