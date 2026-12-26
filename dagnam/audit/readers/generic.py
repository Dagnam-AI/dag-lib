"""Generic JSONL/CSV export -> :class:`TraceRecord` through a ``{target: source}`` column map.

The map names, per :class:`TraceRecord` field (the *target*), the export
column that holds it (the *source*). A target left out of the map reads the
column of its own name, so an export that already uses the record's field
names needs no map at all. The map is validated once, before any row is read:
an unknown target is a :class:`ValueError`; a mapped column that the export
lacks surfaces as :class:`UnsupportedExportError` on the first row.

Required targets: ``trace_id``, ``ts``, ``messages``, ``response``. Every
other target is optional and defaults (``model`` to ``"unknown"``, token
counts to 0, ``latency_ms`` to 0, the rest to ``None``). ``messages`` may be
a chat message list, a JSON string encoding one, or a plain prompt string;
``response_tool_calls`` a list of objects or a JSON string encoding one; an
explicit ``system`` column wins over system turns found in ``messages``.
A ``where`` map of ``{path: value}`` keeps only the rows that hold all of them (:func:`matcher`).
``response`` is the answer text, or a reply (a message, a Chat Completions or
Responses object, a list of blocks or items) as an object or as JSON text: a
reply is read the way every other source's is, reasoning dropped, and an
answer that is JSON itself stays its text.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields
import json

from dagnam.audit.readers.base import (
    UNKNOWN_MODEL,
    ExportInputError,
    MalformedRowError,
    Reader,
    Row,
    as_int,
    field,
    optional_float,
    optional_outcome,
    parse_ts,
    text,
)
from dagnam.audit.readers.messages import (
    content_text,
    has_media,
    has_reply_parts,
    is_text_parts,
    merge_calls,
    response_of,
    split_prompt,
    tool_calls,
)
from dagnam.audit.record import TraceRecord

TARGETS = tuple(f.name for f in fields(TraceRecord) if f.name != "has_media")  # read off the prompt
REQUIRED_TARGETS = ("trace_id", "ts", "messages", "response")


def _decoded(value: object) -> object:
    """A JSON string (as a CSV cell must carry a list) decodes to its value; anything else passes."""
    if isinstance(value, str) and value[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except (ValueError, RecursionError) as exc:
            raise MalformedRowError(f"not JSON: {value[:80]!r}") from exc
    return value


def _prompt(value: object) -> object:
    """A message list, JSON-encoded or not; a plain prompt that merely starts ``[URGENT]`` stays text."""
    try:
        return _decoded(value)
    except MalformedRowError:
        return value


def matcher(where: Mapping[str, str]) -> Callable[[Row], bool]:
    """Whether a row holds every ``path: value`` of ``where``.

    A path is read as a mapped column is: the exact name, else dotted. A value that is not text
    is compared as JSON writes it (``true``, ``3``); a missing one matches nothing.
    """

    def holds(row: Row, path: str, expected: str) -> bool:
        value = field(row, path)
        if value is None:
            return False
        written = value if isinstance(value, str) else json.dumps(value, default=str)
        return written == expected

    return lambda row: all(holds(row, path, expected) for path, expected in where.items())


def _is_text_parts(value: object) -> bool:
    return isinstance(value, list) and not has_reply_parts(value) and is_text_parts(value)


def bind(column_map: Mapping[str, str] | None) -> Reader:
    """Validate ``column_map`` and return the reader that applies it."""
    columns = {target: target for target in TARGETS}
    for target, source in (column_map or {}).items():
        if target not in columns:
            raise ExportInputError(
                f"unknown column_map target {target!r}; expected one of {', '.join(TARGETS)}"
            )
        columns[target] = source

    def value(row: Row, target: str) -> object:
        raw = field(row, columns[target])
        return None if raw == "" else raw  # an empty CSV cell (or a null) is an absent value

    def to_record(row: Row) -> TraceRecord:
        prompt = _prompt(_required(row, "messages"))
        system, messages = split_prompt(prompt)
        explicit_system = value(row, "system")
        raw = _required(row, "response")
        # A column mapped to ``message.content`` holds text parts; read as the text they are.
        reply = response_of(content_text(raw) if _is_text_parts(raw) else raw)
        return TraceRecord(
            trace_id=text(_required(row, "trace_id")),
            ts=parse_ts(_required(row, "ts")),
            model=text(value(row, "model") or UNKNOWN_MODEL),
            system=content_text(explicit_system) if explicit_system is not None else system,
            messages=messages,
            response=reply.text,
            response_tool_calls=merge_calls(
                tool_calls(_decoded(value(row, "response_tool_calls"))), reply.calls
            ),
            prompt_tokens=as_int(value(row, "prompt_tokens") or 0),
            completion_tokens=as_int(value(row, "completion_tokens") or 0),
            cached_prompt_tokens=as_int(value(row, "cached_prompt_tokens") or 0),
            latency_ms=optional_float(value(row, "latency_ms")) or 0.0,
            cost_usd=optional_float(value(row, "cost_usd")),
            session_id=_optional_text(value(row, "session_id")),
            outcome=optional_outcome(value(row, "outcome")),
            workload_hint=_optional_text(value(row, "workload_hint")),
            has_media=has_media(prompt),
            signature=_optional_text(value(row, "signature")),
            reasoning_only=reply.reasoning_only,
        )

    def _required(row: Row, target: str) -> object:
        raw = value(row, target)
        if raw is None:
            raise MalformedRowError(f"missing {columns[target]}")
        return raw

    return Reader(tuple(columns[target] for target in REQUIRED_TARGETS), to_record)


def _optional_text(value: object) -> str | None:
    return None if value is None else text(value)
