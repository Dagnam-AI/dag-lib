"""Which rows are over the student's token budget, decided without estimating every one."""

from __future__ import annotations

import unicodedata
from unittest.mock import patch

from hypothesis import given, settings, strategies as st
import pytest

from dagnam.audit.derive import _byte_bound, _over_budget, _row_tokens
from dagnam.audit.structure import student_tokens

# Text NFC makes longer in bytes: a musical symbol (threefold), a Greek mark and a Hebrew ligature.
_GROWS = ("\U0001d160", "\u0344", "\ufb2c")
_TEXT = st.one_of(
    st.text(alphabet=st.characters(min_codepoint=0, max_codepoint=127), max_size=120),
    st.text(max_size=60),
    st.lists(st.sampled_from([*_GROWS, "e\u0301", "\u4e00", " ", "a", "\ud800"]), max_size=40).map(
        "".join
    ),
)


def _row(system: str | None, *contents: str) -> dict[str, object]:
    messages = [] if system is None else [{"role": "system", "content": system}]
    roles = ("user", "assistant")
    messages += [{"role": roles[i % 2], "content": text} for i, text in enumerate(contents)]
    return {"messages": messages}


@settings(max_examples=300, deadline=None)
@given(
    system=st.one_of(st.none(), _TEXT),
    contents=st.lists(_TEXT, min_size=1, max_size=4),
    offset=st.integers(-60, 400),
)
def test_over_budget_is_the_whole_estimate_over_the_budget(
    system: str | None, contents: list[str], offset: int
) -> None:
    row = _row(system, *contents)
    budget = _row_tokens(row) + offset
    assert _over_budget(row, budget) == (_row_tokens(row) > budget)


@pytest.mark.parametrize("system", [None, "Be brief.", "S\u00e9 bref. " * 30])
@pytest.mark.parametrize("text", ["", "hello there " * 20, "\U0001d160" * 40, "\u4e00" * 200])
def test_over_budget_agrees_at_every_budget_around_the_estimate_and_the_bound(
    system: str | None, text: str
) -> None:
    row = _row(system, text, "ok")
    most = sum(_byte_bound(text) for text in (text, "ok", system or "")) + 40
    for budget in range(-1, most + 2):
        assert _over_budget(row, budget) == (_row_tokens(row) > budget), budget


@pytest.mark.parametrize("system", [None, "Classify the ticket."])
def test_a_row_whose_bytes_fit_estimates_no_other_message(system: str | None) -> None:
    row = _row(system, "my card was charged twice", "billing")
    with patch("dagnam.audit.derive.student_tokens", wraps=student_tokens) as spy:
        assert not _over_budget(row, 2048)
    assert [call.args for call in spy.call_args_list] == ([] if system is None else [(system,)])


def test_a_row_whose_bytes_do_not_fit_is_estimated_whole() -> None:
    long = "the quick brown fox jumps over the lazy dog " * 100
    row = _row("Summarise.", long, "a fox")
    with patch("dagnam.audit.derive.student_tokens", wraps=student_tokens) as spy:
        assert not _over_budget(row, 2048)
        assert _over_budget(row, 100)
    assert (long,) in [call.args for call in spy.call_args_list]


def test_no_character_decomposes_to_more_than_three_times_its_bytes() -> None:
    # What the byte bound rests on: NFD is at most three times the bytes, and NFC is never longer
    # than NFD, because no two characters compose into one with more bytes than the pair.
    for code in range(0x110000):
        char = chr(code)
        own = len(char.encode("utf-8", "surrogatepass"))
        nfd = unicodedata.normalize("NFD", char)
        assert len(nfd.encode("utf-8", "surrogatepass")) <= 3 * own, hex(code)
        parts = unicodedata.decomposition(char).split()
        if len(parts) == 2 and not parts[0].startswith("<"):  # a pair NFC may compose
            pair = "".join(chr(int(part, 16)) for part in parts)
            assert own <= len(pair.encode("utf-8")), hex(code)


@settings(max_examples=300, deadline=None)
@given(text=_TEXT)
def test_the_byte_bound_covers_the_nfc_bytes_and_the_estimate(text: str) -> None:
    nfc = unicodedata.normalize("NFC", text).encode("utf-8", "surrogatepass")
    assert student_tokens(text) <= len(nfc) <= _byte_bound(text)
