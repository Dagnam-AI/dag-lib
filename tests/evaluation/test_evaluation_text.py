"""Text scorers against hand-computed and reference values."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from dagnam_contracts.audit.scoring import wilson_interval
import pytest

from dagnam.evaluation import score, scorer, text as module

DATA = json.loads((Path(__file__).parent / "vectors" / "text.json").read_text(encoding="utf-8"))
KEYS = sorted(module.SCORERS)
CALL = '{"name": "add", "arguments": {"x": 1}}'

pytestmark = pytest.mark.usefixtures("sacrebleu")


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: c["key"])
def test_text_scorers_match_their_vectors(case: dict[str, Any]) -> None:
    inputs = DATA["inputs"][case["input"]]
    result = score(case["key"], inputs["predictions"], inputs["references"])
    assert result.value == pytest.approx(case["value"])
    assert result.sample_count == len(inputs["references"])


def test_bleu_and_chrf_carry_the_signature_and_no_interval() -> None:
    for key in ("bleu@1", "chrf@1"):
        result = score(key, ["a"], ["a"])
        assert result.detail == {"signature": "fake|nrefs:1"}
        assert result.interval is None


@pytest.mark.parametrize("key", ["bleu@1", "chrf@1"])
def test_a_missing_sacrebleu_is_named(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sacrebleu.metrics", None)
    with pytest.raises(RuntimeError, match=f"{key} needs the sacrebleu package"):
        scorer(key)


def test_exact_match_ignores_case_and_surrounding_punctuation() -> None:
    result = score("exact-match@1", ['  "Returns." '], ["returns"])
    assert result.value == 1.0
    assert result.interval == wilson_interval(1, 1)


@pytest.mark.parametrize(
    ("prediction", "reference", "token_f1", "rouge"),
    [
        ("a b c", "a c d", 2 / 3, 2 / 3),
        ("a b", "c d", 0.0, 0.0),
        ("a a a", "a", 0.5, 0.5),
        ("", "", 1.0, 0.0),
        ("...", "a", 0.0, 0.0),
        ("a", "", 0.0, 0.0),
        # One common subsequence of length 3 ("b c d") out of 4 and 5 words.
        ("a b c d", "b c d a e", 8 / 9, 2 / 3),
    ],
)
def test_token_f1_and_rouge_l_of_one_row(
    prediction: str, reference: str, token_f1: float, rouge: float
) -> None:
    assert score("token-f1@1", [prediction], [reference]).value == pytest.approx(token_f1)
    assert score("rouge-l@1", [prediction], [reference]).value == pytest.approx(rouge)


@pytest.mark.parametrize(
    ("prediction", "reference", "wer", "cer"),
    [
        ("a b c", "a b c", 0.0, 0.0),
        ("", "ab cd", 1.0, 1.0),
        # One substituted word; kitten to sitting is 3 character edits.
        ("kitten", "sitting", 1.0, 3 / 7),
        ("x a b", "a b", 0.5, 2 / 3),
    ],
)
def test_wer_and_cer_of_one_row(prediction: str, reference: str, wer: float, cer: float) -> None:
    assert score("wer@1", [prediction], [reference]).value == pytest.approx(wer)
    assert score("cer@1", [prediction], [reference]).value == pytest.approx(cer)


def test_an_error_rate_can_pass_one() -> None:
    assert score("wer@1", ["a b c"], ["d"]).value == 3.0


def test_an_empty_reference_row_adds_its_insertions() -> None:
    assert score("wer@1", ["x", "a b"], ["", "a b"]).value == pytest.approx(0.5)


@pytest.mark.parametrize("key", ["wer@1", "cer@1"])
def test_wer_with_an_empty_reference_raises(key: str) -> None:
    with pytest.raises(ValueError, match="empty references"):
        score(key, ["a"], [""])


def test_tool_call_and_json_scorers_delegate_and_map() -> None:
    calls = DATA["inputs"]["calls"]
    matched = score("tool-call-match@1", calls["predictions"], calls["references"])
    assert matched.interval is not None
    assert matched.detail is None
    objects = DATA["inputs"]["objects"]
    fields = score("json-field-f1@1", objects["predictions"], objects["references"])
    assert fields.detail == {"field_precision": 0.5, "field_recall": 0.25}
    assert fields.interval is not None


@pytest.mark.parametrize("reference", ["plain words", '{"a": 1}'])
def test_tool_call_match_refuses_references_without_a_tool_call(reference: str) -> None:
    with pytest.raises(ValueError, match="needs references that are tool calls"):
        score("tool-call-match@1", ["x"], [reference])


@pytest.mark.parametrize("reference", ["plain words", "{}", CALL])
def test_json_field_f1_refuses_references_that_are_not_objects(reference: str) -> None:
    with pytest.raises(ValueError, match="needs references that are JSON objects"):
        score("json-field-f1@1", ["x"], [reference])


@pytest.mark.parametrize("key", KEYS)
def test_mismatched_lengths_raise(key: str) -> None:
    with pytest.raises(ValueError, match="2 predictions but 1 references"):
        score(key, ["a", "b"], ["a"])


@pytest.mark.parametrize("bad", ["a string", [1], [None]])
def test_anything_but_a_list_of_strings_raises(bad: Any) -> None:
    with pytest.raises(ValueError, match="predictions must be a list of strings"):
        score("exact-match@1", bad, ["a"])
    with pytest.raises(ValueError, match="references must be a list of strings"):
        score("exact-match@1", ["a"], bad)
