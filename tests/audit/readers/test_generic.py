"""Generic JSONL/CSV exports read through a ``{target: source}`` column map."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path

import pytest

from dagnam.audit import MalformedExportError, Message, UnsupportedExportError, read_traces
from dagnam.audit.readers import generic

# Row counts of ``fixtures/generic_sample.{jsonl,csv}`` (see fixtures/README.md).
LINES = 12
RECORDS = 12
PER_SESSION = 4
SESSIONS = 3

REPLAYED_INPUT = [
    {"role": "user", "content": "ticket 1"},
    {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAA-opaque"},
    {"type": "web_search_call", "id": "ws_1", "status": "completed"},
    {"type": "mcp_call", "id": "mcp_1", "name": "kb", "arguments": "{}", "output": "tool-says"},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a1"}]},
    {"role": "user", "content": "ticket 2"},
]
"""A Responses ``input`` that replays an earlier turn which ran hosted tools."""

COLUMN_MAP = {
    "trace_id": "call_id",
    "ts": "at",
    "system": "sys",
    "messages": "prompt",
    "response": "out",
    "prompt_tokens": "in_tok",
    "completion_tokens": "out_tok",
    "latency_ms": "ms",
    "cost_usd": "usd",
    "session_id": "ticket",
    "outcome": "score",
    "workload_hint": "kind",
}


@pytest.mark.parametrize("name", ["generic_sample.jsonl", "generic_sample.csv"])
def test_reader_maps_columns(fixtures_dir: Path, name: str) -> None:
    source = "csv" if name.endswith(".csv") else "jsonl"
    records, stats = read_traces(fixtures_dir / name, source=source, column_map=COLUMN_MAP)
    rows = list(records)

    assert len(rows) == RECORDS
    assert (stats.rows_seen, stats.rows_kept, stats.rows_malformed) == (LINES, RECORDS, 0)
    for row in rows:
        assert row.system
        assert [m.role for m in row.messages] == ["user"]
        assert row.response
        assert row.latency_ms > 0
        assert row.prompt_tokens > 0
        assert row.cost_usd is not None
        assert row.outcome in {1.0, 0.8}
        assert row.model == "gpt-4o-mini"  # identity mapping: unmapped targets read their own name
        assert row.ts.tzinfo is UTC
        assert row.response_tool_calls == ()
    by_session = Counter(r.session_id for r in rows)
    assert len(by_session) == SESSIONS
    assert set(by_session.values()) == {PER_SESSION}


def test_unknown_target_raises_before_any_row_is_read(tmp_path: Path) -> None:
    missing_file = tmp_path / "never-created.jsonl"
    with pytest.raises(ValueError, match="unknown column_map target 'responses'"):
        read_traces(missing_file, source="jsonl", column_map={"responses": "out"})


def test_missing_required_source_column_raises_unsupported_export(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"call_id": "1", "at": "2026-08-01T00:00:00Z", "out": "x"}) + "\n")

    records, stats = read_traces(
        path, source="jsonl", column_map={"trace_id": "call_id", "ts": "at"}
    )
    with pytest.raises(UnsupportedExportError) as info:
        next(records)

    assert info.value.source == "jsonl"
    assert info.value.missing == ("messages", "response")
    assert "--map" in str(info.value)
    assert stats.rows_kept == 0


def test_optional_targets_default_and_json_strings_are_decoded() -> None:
    to_record = generic.bind(None).to_record
    row = {
        "trace_id": "1",
        "ts": "2026-08-01T00:00:00+02:00",
        "messages": json.dumps(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        ),
        "response": "r",
        "response_tool_calls": json.dumps([{"id": "c"}]),
    }

    record = to_record(row)

    assert record is not None
    assert record.ts == datetime(2026, 7, 31, 22, tzinfo=UTC)
    assert record.system == "s"
    assert record.messages == (Message("user", "u"),)
    assert record.response_tool_calls == ({"id": "c"},)
    assert (record.model, record.prompt_tokens, record.completion_tokens) == ("unknown", 0, 0)
    assert record.latency_ms == 0.0
    assert (record.cost_usd, record.session_id, record.outcome, record.workload_hint) == (None,) * 4


def test_explicit_system_column_wins_over_system_turn() -> None:
    to_record = generic.bind({"system": "sys"}).to_record
    row = {
        "trace_id": "1",
        "ts": "2026-08-01T00:00:00Z",
        "sys": "explicit",
        "messages": [
            {"role": "system", "content": "in-messages"},
            {"role": "user", "content": "u"},
        ],
        "response": "r",
    }
    record = to_record(row)
    assert record is not None
    assert record.system == "explicit"


def test_unparseable_tool_calls_are_malformed() -> None:
    to_record = generic.bind(None).to_record
    row = {"trace_id": "1", "ts": "2026-08-01T00:00:00Z", "messages": "hi", "response": "r"}
    with pytest.raises(generic.MalformedRowError):
        to_record({**row, "response_tool_calls": "not json"})
    with pytest.raises(generic.MalformedRowError):
        to_record({**row, "response_tool_calls": '"a string"'})
    with pytest.raises(generic.MalformedRowError, match="not JSON"):
        to_record({**row, "response_tool_calls": "[not json"})


def test_a_message_object_mapped_as_the_response_is_read_as_a_message() -> None:
    # It was the answer as JSON text, so a message's thinking blocks were the
    # training target; an answer that is itself a JSON object still is its text.
    to_record = generic.bind(None).to_record
    row = {"trace_id": "1", "ts": "2026-08-01T00:00:00Z", "messages": "hi"}
    call = {"type": "tool_use", "id": "t1", "name": "route", "input": {"team": "a"}}
    message = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "the customer sounds angry"},
            {"type": "text", "text": "billing"},
            call,
        ],
    }
    record = to_record({**row, "response": message})
    assert record is not None
    assert (record.response, record.response_tool_calls) == ("billing", (call,))
    # The explicit column comes first, and a call both carry is one call.
    explicit = [{"id": "t1", "name": "route", "args": {"team": "a"}}, {"id": "t0", "name": "log"}]
    both = to_record({**row, "response": message, "response_tool_calls": explicit})
    assert both is not None
    assert both.response_tool_calls == tuple(explicit)
    answer = {"label": "billing", "role": "admin"}
    as_json = to_record({**row, "response": answer})
    assert as_json is not None
    assert as_json.response == json.dumps(answer)


def test_a_replayed_hosted_tool_item_and_a_custom_tool_call_are_read() -> None:
    custom = {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "x"}
    row = {
        "trace_id": "1",
        "ts": "2026-08-01T00:00:00Z",
        "messages": json.dumps(REPLAYED_INPUT),
        "response": [{"type": "reasoning", "summary": []}, custom],
    }
    record = generic.bind(None).to_record(row)
    assert record is not None
    assert [(m.role, m.content) for m in record.messages] == [
        ("user", "ticket 1"),
        ("assistant", "a1"),
        ("user", "ticket 2"),
    ]
    assert (record.response, record.response_tool_calls) == ("", (custom,))


def test_a_legacy_function_call_message_is_a_tool_call() -> None:
    legacy = {"name": "route", "arguments": '{"team": "a"}'}
    message = {"role": "assistant", "content": None, "function_call": legacy}
    row = {"trace_id": "1", "ts": "2026-08-01T00:00:00Z", "messages": "hi", "response": message}
    record = generic.bind(None).to_record(row)
    assert record is not None
    assert (record.response, record.response_tool_calls) == ("", (legacy,))


def test_missing_required_value_is_malformed() -> None:
    to_record = generic.bind(None).to_record
    row = {"trace_id": "1", "ts": "2026-08-01T00:00:00Z", "messages": "hi", "response": ""}
    with pytest.raises(generic.MalformedRowError, match="missing response"):
        to_record(row)  # an empty CSV cell is an absent value


def test_a_plain_prompt_that_starts_with_a_bracket_is_a_prompt() -> None:
    # 10% of a CSV's prompts began "[URGENT] ..." and the scan aborted as malformed.
    to_record = generic.bind(None).to_record
    row = {"trace_id": "1", "ts": "2026-08-01T00:00:00Z", "response": "r"}
    for prompt in ("[URGENT] my card was charged twice", "{no json here"):
        record = to_record({**row, "messages": prompt})
        assert record is not None
        assert record.messages == (Message("user", prompt),)


BEDROCK_LOG = {
    "schemaVersion": "1.0",
    "timestamp": "2026-09-01T00:00:00Z",
    "requestId": "r1",
    "operation": "Converse",
    "modelId": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "input": {
        "inputBodyJson": {
            "system": [{"text": "Label: a/b"}],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        },
        "inputTokenCount": 10,
    },
    "output": {
        "outputBodyJson": {
            "output": {"message": {"role": "assistant", "content": [{"text": "a"}]}}
        },
        "outputTokenCount": 1,
    },
}
BEDROCK_MAP = {
    "trace_id": "requestId",
    "ts": "timestamp",
    "model": "modelId",
    "system": "input.inputBodyJson.system",
    "messages": "input.inputBodyJson.messages",
    "response": "output.outputBodyJson.output.message.content",
    "prompt_tokens": "input.inputTokenCount",
    "completion_tokens": "output.outputTokenCount",
}


def test_map_reaches_nested_fields_with_dotted_paths(tmp_path: Path) -> None:
    # A Bedrock invocation log is nested: top-level-only --map could not read it at all.
    path = tmp_path / "bedrock.jsonl"
    path.write_text(json.dumps(BEDROCK_LOG) + "\n")

    records, stats = read_traces(path, source="jsonl", column_map=BEDROCK_MAP)
    (record,) = list(records)

    assert stats.rows_malformed == 0
    assert record.system == "Label: a/b"
    assert record.messages == (Message("user", "hi"),)
    assert record.response == "a"
    assert (record.prompt_tokens, record.completion_tokens) == (10, 1)
    assert record.model == "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


def test_a_dotted_column_name_is_read_as_a_column_first() -> None:
    # A flattened CSV header like ``usage.prompt_tokens`` is one column, not a path.
    to_record = generic.bind({"prompt_tokens": "usage.prompt_tokens"}).to_record
    row = {"trace_id": "1", "ts": "2026-08-01T00:00:00Z", "messages": "hi", "response": "r"}
    record = to_record({**row, "usage.prompt_tokens": "7"})
    assert record is not None
    assert record.prompt_tokens == 7


def test_a_missing_dotted_required_field_is_an_unsupported_export(tmp_path: Path) -> None:
    path = tmp_path / "bedrock.jsonl"
    path.write_text(json.dumps({**BEDROCK_LOG, "output": {}}) + "\n")
    records, _ = read_traces(path, source="jsonl", column_map=BEDROCK_MAP)
    with pytest.raises(UnsupportedExportError, match=r"output\.outputBodyJson"):
        next(records)


@pytest.mark.parametrize(
    ("where", "kept"),
    [
        ({"span.type": "llm"}, ["1", "3"]),
        ({"span.type": "llm", "ok": "true"}, ["1"]),
        ({"span.kind": "llm"}, []),
    ],
)
def test_where_keeps_only_the_rows_that_hold_every_value(
    tmp_path: Path, where: dict[str, str], kept: list[str]
) -> None:
    row = {"ts": "2026-08-01T00:00:00Z", "messages": "hi", "response": "ok"}
    rows = [
        {"span": {"type": "tool"}, "trace_id": "0"},  # first, and no model call: not judged
        {**row, "span": {"type": "llm"}, "ok": True, "trace_id": "1"},
        {"trace_id": "2"},
        {**row, "span": {"type": "llm"}, "ok": False, "trace_id": "3"},
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    records, stats = read_traces(path, source="jsonl", where=where)

    assert [r.trace_id for r in records] == kept
    assert (stats.rows_seen, stats.rows_malformed) == (len(kept), 0)


def test_where_reads_a_csv_header_as_one_column(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    path.write_text(
        "trace_id,ts,messages,response,span.type\n"
        "1,2026-08-01T00:00:00Z,hi,ok,llm\n"
        "2,2026-08-01T00:00:00Z,hi,ok,tool\n",
        encoding="utf-8",
    )

    records, _ = read_traces(path, source="csv", where={"span.type": "llm"})

    assert [r.trace_id for r in records] == ["1"]


def test_where_is_refused_for_a_source_with_a_fixed_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="where applies to the jsonl and csv sources only"):
        read_traces(tmp_path / "x.jsonl", source="openai", where={"a": "b"})


def test_a_malformed_export_says_when_where_left_rows_out_of_the_share(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("not json\n" + '{"kind": "tool"}\n' * 100, encoding="utf-8")
    records, _ = read_traces(path, source="jsonl", where={"kind": "llm"})

    with pytest.raises(MalformedExportError, match="rows left out by --where are not counted"):
        list(records)
