"""Redaction: every contract PII class, counts per class, the pass list."""

from __future__ import annotations

import copy
from datetime import UTC, datetime
import json
from typing import Any

from dagnam_contracts.hygiene import PII_CODES
from hypothesis import given, settings, strategies as st
import pytest

from dagnam.audit import Message, TraceRecord, redact as redact_module
from dagnam.audit.redact import (
    PII_POLICY,
    RedactStats,
    _system,
    redact_built_row,
    redact_records,
    redact_rows,
)


def test_policy_redacts_every_class_the_contract_knows() -> None:
    assert dict.fromkeys(PII_CODES, "redact") == PII_POLICY


def test_redaction_counts_and_pass_list_are_reported() -> None:
    rows, stats = redact_rows([{"input": "mail me at a@b.co", "label": "x"}])

    assert rows[0] == {"input": "mail me at [REDACTED:PII_EMAIL]", "label": "x"}
    assert stats.counts["PII_EMAIL"] == 1
    assert "PII_PHONE" in stats.pass_list
    assert stats.pass_list == PII_CODES
    assert stats.rows_changed == 1


def test_nested_chat_messages_are_redacted_and_rows_never_dropped() -> None:
    rows = [
        {"messages": [{"role": "user", "content": "call +1 415-555-0123 or a@b.co"}]},
        {"messages": [{"role": "user", "content": "nothing here"}]},
    ]
    redacted, stats = redact_rows(rows)

    assert len(redacted) == 2
    assert redacted[0]["messages"][0]["content"] == (
        "call [REDACTED:PII_PHONE] or [REDACTED:PII_EMAIL]"
    )
    assert redacted[1] == rows[1]
    assert stats == RedactStats(
        counts={**dict.fromkeys(PII_CODES, 0), "PII_EMAIL": 1, "PII_PHONE": 1},
        pass_list=PII_CODES,
        rows_changed=1,
    )


def test_input_rows_are_not_mutated() -> None:
    rows = [{"input": "a@b.co", "label": "x"}]
    redact_rows(rows)
    assert rows == [{"input": "a@b.co", "label": "x"}]


def test_secrets_are_always_redacted() -> None:
    # A key in a system prompt reached every uploaded row's system turn.
    rows, stats = redact_rows(
        [
            {
                "messages": [
                    {"role": "system", "content": "Auth: Bearer sk-live-AbCdEfGhIjKlMnOpQrStUvWx"}
                ]
            }
        ]
    )
    assert rows[0]["messages"][0]["content"] == "Auth: Bearer <SECRET>"
    assert stats.counts["PII_SECRET"] == 1
    assert "PII_SECRET" in PII_POLICY


def test_a_json_target_stays_json_when_a_number_in_it_is_redacted() -> None:
    # A Luhn-valid card as an unquoted JSON number became
    # ``"card": [REDACTED:PII_PAYMENT_CARD]`` -- no longer JSON, so unscoreable.
    records = [
        TraceRecord(
            trace_id="t",
            ts=datetime(2026, 8, 1, tzinfo=UTC),
            model="m",
            system="Extract the contact as JSON.",
            messages=(Message("user", "hi"),),
            response=json.dumps({"card": 4111111111111111, "email": "a@b.co", "n": 7}),
            response_tool_calls=(),
            prompt_tokens=1,
            completion_tokens=1,
            latency_ms=1.0,
            cost_usd=None,
            session_id=None,
            outcome=None,
            workload_hint=None,
        )
    ]

    (redacted,), stats = redact_records(records)

    assert json.loads(redacted.response) == {
        "card": "[REDACTED:PII_PAYMENT_CARD]",
        "email": "[REDACTED:PII_EMAIL]",
        "n": 7,
    }
    assert stats.rows_changed == 1


_EMAIL = "a@b.co"
_PHONE = "+1 415-555-0123"
_CARD = "4111111111111111"
_ID = "-".join(["123", "45", "6789"])
_ALL_THREE = f"Write to {_EMAIL}, call {_PHONE}, charge {_CARD}."


def _chat(system: object, user: str = "hi") -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": "ok"},
        ]
    }


def _as_whole_row(row: dict[str, Any]) -> tuple[dict[str, Any], RedactStats]:
    """``redact_built_row(row)``, held to ``redact_rows([row])`` byte for byte."""
    before = copy.deepcopy(row)
    new, stats = redact_built_row(row)
    (old,), expected = redact_rows([row])

    assert (
        json.dumps(new, ensure_ascii=False).encode() == json.dumps(old, ensure_ascii=False).encode()
    )
    assert stats == expected  # counts, pass_list and rows_changed
    assert set(stats.counts) == set(PII_CODES)
    assert row == before
    return new, stats


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_chat(_ALL_THREE), id="identifiers-in-the-prompt"),
        pytest.param(
            _chat(json.dumps({"password": "hunter2", "note": "be brief"})), id="json-prompt"
        ),
        pytest.param(_chat("Be brief.", _ALL_THREE), id="identifiers-in-the-user-turn"),
        pytest.param(_chat(_ALL_THREE, _ALL_THREE), id="identifiers-in-both"),
        pytest.param({"messages": [{"role": "user", "content": _ALL_THREE}]}, id="no-system"),
        pytest.param({"messages": [{"role": "system", "content": _EMAIL}]}, id="system-only"),
        pytest.param({"messages": []}, id="no-messages"),
        pytest.param({"input": _ALL_THREE, "label": _EMAIL}, id="labeled-example"),
        pytest.param(_chat(None, _EMAIL), id="null-prompt"),
        pytest.param(_chat(int(_CARD), _EMAIL), id="number-prompt"),
        pytest.param(_chat([{"type": "text", "text": _EMAIL}]), id="prompt-in-parts"),
        pytest.param(
            {"messages": [{"role": "system", "content": "x", "password": "hunter2"}]},
            id="system-message-with-another-member",
        ),
        pytest.param(
            {
                "id": _EMAIL,
                "messages": [
                    {"content": _ALL_THREE, "role": "system"},
                    {"role": "system", "content": _PHONE},
                ],
                "password": "hunter2",
            },
            id="other-columns-and-a-second-system-message",
        ),
        pytest.param({"messages": [_EMAIL, _PHONE]}, id="plain-string-messages"),
    ],
)
def test_one_built_row_is_redacted_as_the_whole_row_pass_redacts_it(row: dict[str, Any]) -> None:
    _as_whole_row(row)


def test_a_prompt_the_last_pass_still_changes_counts_its_row_as_changed() -> None:
    _, stats = _as_whole_row(_chat(f"[REDACTED:PII_EMAIL] {_ID}"))

    assert stats.rows_changed == 1
    assert stats.counts["PII_NATIONAL_ID"] == 1


_WORDS = [_EMAIL, _PHONE, _CARD, _ID, "1", "password", "plain", "words", "{", "}", '"']
_TEXT = st.builds(
    lambda glue, words: glue.join(words),
    st.sampled_from([" ", "", "\n"]),
    st.lists(st.sampled_from(_WORDS), max_size=6),
)


@settings(deadline=None)
@given(system=st.none() | _TEXT, turns=st.lists(_TEXT, max_size=3))
def test_any_built_chat_row_is_redacted_as_the_whole_row_pass_redacts_it(
    system: str | None, turns: list[str]
) -> None:
    head = [] if system is None else [{"role": "system", "content": system}]
    _as_whole_row({"messages": [*head, *({"role": "user", "content": t} for t in turns)]})


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_chat("Be brief."), id="with-a-prompt"),
        pytest.param({"messages": [{"role": "user", "content": "hi"}]}, id="without"),
    ],
)
def test_a_built_row_that_needs_no_change_comes_back_as_the_same_object(
    row: dict[str, Any],
) -> None:
    new, stats = redact_built_row(row)

    assert new is row
    assert stats.rows_changed == 0


def test_the_cache_of_system_prompts_is_bounded() -> None:
    _system.cache_clear()
    for number in range(2_000):
        redact_built_row(_chat(f"prompt {number}"))

    info = _system.cache_info()
    assert info.maxsize == 1_024
    assert info.currsize == 1_024


def test_a_repeated_system_prompt_is_read_by_the_contract_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = f"Answer as {_EMAIL} would."
    sent: list[str] = []
    real = redact_module.contract_redact_rows

    def spy(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        sent.append(json.dumps(rows))
        return real(rows)

    _system.cache_clear()
    monkeypatch.setattr(redact_module, "contract_redact_rows", spy)

    redact_built_row(_chat(prompt, "first"))
    assert any(prompt in text for text in sent)
    sent.clear()
    redact_built_row(_chat(prompt, "second"))

    assert sent  # the rest of the row still goes to the contract
    assert not any(prompt in text for text in sent)
