"""``evaluation_report.json``: the file a run leaves for its scores to be recorded from."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from dagnam.evaluation._base import DETAIL_MAX, Score

SCHEMA = 2
ROLES = ("subject", "baseline")
RESULTS_MAX = 40
SAMPLE_COUNT_MAX = 999_999_999
"""Most units the platform records for one score; a larger count is reported as this."""
REPORT_MAX = 262_144
"""Most bytes the report file may take."""
REASON_MAX = 500
"""Most characters of the reason a scorer has no value; a longer one is cut."""
VALUE_MAX = 1e300
"""Largest size of a number the platform stores; it refuses the whole report for one more."""


def _storable(score: Score) -> bool:
    # ``abs(nan) <= VALUE_MAX`` is false, so this refuses NaN and infinities too.
    return all(abs(number) <= VALUE_MAX for number in (score.value, *(score.interval or ())))


def _row(role: str, score: Score) -> dict[str, Any]:
    row: dict[str, Any] = {
        "role": role,
        "scorer_key": score.key,
        "value": score.value,
        "sample_count": min(score.sample_count, SAMPLE_COUNT_MAX),
    }
    if score.interval is not None:
        row["interval"] = list(score.interval)
    if score.detail is not None:
        row["detail"] = score.detail
        if len(json.dumps(score.detail)) > DETAIL_MAX:
            _drop_detail(row)
    return row


def _drop_detail(row: dict[str, Any]) -> None:
    del row["detail"]
    row["detail_dropped"] = True


def write_report(
    path: str | os.PathLike[str],
    results: Mapping[str, Sequence[Score]],
    sample_count: int,
    absent: Mapping[str, str] | None = None,
) -> None:
    """Write the scores of the ``subject`` and, when compared, the ``baseline``.

    The file appears whole or not at all. A score's ``detail`` is for display, so one
    over :data:`~dagnam.evaluation._base.DETAIL_MAX` bytes is left out and flagged
    ``detail_dropped`` rather than failing the run; so are the largest ones while the
    file would be over :data:`REPORT_MAX` bytes. A score's ``sample_count`` over
    :data:`SAMPLE_COUNT_MAX` (tokens of a very large split) is written as that.
    A score whose value or interval the platform cannot store (not a number, or over
    :data:`VALUE_MAX` in size, as the perplexity of a diverged model) is left out and
    listed under ``scorers_absent``, so that the other scores are still recorded.

    Args:
        path: The file to write; its folder must exist.
        results: The scores by role, ``"subject"`` or ``"baseline"``.
        sample_count: The examples the run scored.
        absent: The scorers that have no value, each with the sentence saying why:
            a metric can be undefined for the data it was fed, and its scorer then
            raises ``ValueError``. They are listed under ``scorers_absent``.

    Raises:
        ValueError: an unknown role, more than 40 results or absent scorers, or a
            ``detail`` holding a number that is not finite.
    """
    unknown = sorted(set(results) - set(ROLES))
    if unknown:
        raise ValueError(f"unknown role(s): {', '.join(unknown)}")
    scored = [(role, score) for role in ROLES for score in results.get(role, ())]
    if len(scored) > RESULTS_MAX:
        raise ValueError(f"a report holds at most {RESULTS_MAX} results, not {len(scored)}")
    rows: list[dict[str, Any]] = []
    reasons = dict(absent or {})
    for role, score in scored:
        if _storable(score):
            rows.append(_row(role, score))
            continue
        why = (
            f"the {role} score holds a number the platform cannot record "
            f"(value {score.value:g}; the largest it takes is {VALUE_MAX:g} in size)"
        )
        reasons[score.key] = f"{reasons[score.key]}; {why}" if score.key in reasons else why
    missing = [{"key": key, "reason": why[:REASON_MAX]} for key, why in reasons.items()]
    if len(missing) > RESULTS_MAX:
        raise ValueError(f"a report names at most {RESULTS_MAX} absent scorers, not {len(missing)}")
    document = {
        "schema": SCHEMA,
        "sample_count": sample_count,
        "results": rows,
        "scorers_absent": missing,
    }
    # The dump is ASCII, so its length is its size in bytes.
    text = json.dumps(document, allow_nan=False)
    while len(text) > REPORT_MAX:
        _drop_detail(
            max(
                (row for row in rows if "detail" in row),
                key=lambda row: len(json.dumps(row["detail"])),
            )
        )
        text = json.dumps(document, allow_nan=False)

    target = Path(path)
    descriptor, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
