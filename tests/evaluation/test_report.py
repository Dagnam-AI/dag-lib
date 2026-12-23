"""The report file, and the scorer table as data."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest

from dagnam.evaluation import Score, _registry, report, scorer, write_report

CONTRACT = Path(__file__).with_name("contract_scorers.json")


def contract_param(param: _registry.Param) -> dict[str, Any]:
    """A param as the file states it: a float's bound of zero is exclusive, ``null`` is none."""
    minimum, maximum = param.minimum, param.maximum
    return {
        "name": param.name,
        "kind": param.kind,
        "default": param.default,
        "min": 0.0 if param.kind == "float" and minimum <= sys.float_info.min else minimum,
        "max": None if math.isinf(maximum) else maximum,
    }


def test_the_registry_equals_the_contract_file() -> None:
    rows = [
        {
            "key": key,
            "output": spec.output,
            "needs": list(spec.needs),
            "params": [contract_param(param) for param in spec.params],
        }
        for key, spec in sorted(_registry.SCORERS.items())
    ]
    assert rows == json.loads(CONTRACT.read_text(encoding="utf-8"))


def written(tmp_path: Path, results: dict[str, list[Score]]) -> dict[str, Any]:
    path = tmp_path / "evaluation_report.json"
    write_report(path, results, 100)
    assert list(tmp_path.iterdir()) == [path]
    assert path.stat().st_size <= report.REPORT_MAX
    return json.loads(path.read_text(encoding="utf-8"))


def test_report_round_trips(tmp_path: Path) -> None:
    subject = Score("accuracy@1", 0.91, 100, (0.891, 0.927), {"majority_class": 0.52})
    baseline = Score("mae@1", 0.5, 100)
    # The subject is listed first however the mapping is ordered.
    assert written(tmp_path, {"baseline": [baseline], "subject": [subject]}) == {
        "schema": 2,
        "sample_count": 100,
        "results": [
            {
                "role": "subject",
                "scorer_key": "accuracy@1",
                "value": 0.91,
                "sample_count": 100,
                "interval": [0.891, 0.927],
                "detail": {"majority_class": 0.52},
            },
            {"role": "baseline", "scorer_key": "mae@1", "value": 0.5, "sample_count": 100},
        ],
        "scorers_absent": [],
    }


def test_a_count_above_what_is_recorded_is_capped(tmp_path: Path) -> None:
    # Token scorers count tokens, which a large split has more of than a report may state.
    scores = [Score("perplexity@1", 2.0, 999_999_999), Score("bits-per-byte@1", 1.0, 1_200_000_000)]
    rows = written(tmp_path, {"subject": scores})["results"]
    assert [row["sample_count"] for row in rows] == [999_999_999, 999_999_999]


def test_a_scorer_without_a_value_is_listed_with_its_reason(tmp_path: Path) -> None:
    path = tmp_path / "evaluation_report.json"
    built = scorer("r2@1")
    built.update([1.0, 2.0], [3.0, 3.0])
    with pytest.raises(ValueError, match="r2@1") as undefined:
        built.result()
    absent = {"r2@1": str(undefined.value), "roc-auc@1": "x" * 600}
    write_report(path, {"subject": []}, 2, absent)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["results"] == []
    assert document["scorers_absent"] == [
        {"key": "r2@1", "reason": str(undefined.value)},
        {"key": "roc-auc@1", "reason": "x" * report.REASON_MAX},
    ]


def test_too_many_absent_scorers_raise(tmp_path: Path) -> None:
    absent = {f"scorer-{n}@1": "why" for n in range(41)}
    with pytest.raises(ValueError, match="at most 40 absent scorers, not 41"):
        write_report(tmp_path / "evaluation_report.json", {}, 1, absent)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("results", "message"),
    [
        ({"subject": [Score("mae@1", 1.0, 1, detail={"x": math.nan})]}, "not JSON compliant"),
        ({"teacher": []}, "unknown role.*teacher"),
        ({"subject": [Score("mae@1", 1.0, 1)] * 41}, "at most 40 results, not 41"),
        (
            {"subject": [Score("mae@1", 1.0, 1)] * 21, "baseline": [Score("mae@1", 1.0, 1)] * 20},
            "at most 40",
        ),
    ],
)
def test_a_nan_detail_an_unknown_role_and_too_many_results_raise(
    tmp_path: Path, results: dict[str, list[Score]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        write_report(tmp_path / "evaluation_report.json", results, 1)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "score",
    [
        Score("perplexity@1", math.nan, 1),
        Score("perplexity@1", math.inf, 1),
        Score("perplexity@1", -1.1e300, 1),
        Score("perplexity@1", 1.0, 1, (0.0, math.inf)),
    ],
)
def test_a_score_the_platform_cannot_store_is_left_out(tmp_path: Path, score: Score) -> None:
    kept = Score("mae@1", report.VALUE_MAX, 1)
    document = written(tmp_path, {"subject": [score, kept]})
    assert [row["scorer_key"] for row in document["results"]] == ["mae@1"]
    [left_out] = document["scorers_absent"]
    assert left_out["key"] == "perplexity@1"
    assert left_out["reason"].startswith("the subject score holds a number")


def test_both_roles_left_out_share_one_reason(tmp_path: Path) -> None:
    score = Score("perplexity@1", 1e301, 1)
    path = tmp_path / "evaluation_report.json"
    write_report(path, {"subject": [score], "baseline": [score]}, 1, {"perplexity@1": "before"})
    [left_out] = json.loads(path.read_text(encoding="utf-8"))["scorers_absent"]
    why = "score holds a number the platform cannot record (value 1e+301; the largest it takes is 1e+300 in size)"
    assert left_out["reason"] == f"before; the subject {why}; the baseline {why}"


def test_an_oversized_detail_is_dropped_and_flagged(tmp_path: Path) -> None:
    big = Score("macro-f1@1", 0.5, 100, detail={"per_class": "x" * 16_384})
    (row,) = written(tmp_path, {"subject": [big]})["results"]
    assert row["detail_dropped"] is True
    assert "detail" not in row


def test_the_largest_details_go_while_the_file_is_too_large(tmp_path: Path) -> None:
    large = [Score("macro-f1@1", 0.5, 100, detail={"rows": "x" * 16_000})] * 20
    small = Score("accuracy@1", 0.5, 100, detail={"majority_class": 0.5})
    rows = written(tmp_path, {"subject": [small, *large], "baseline": [small]})["results"]
    assert len(rows) == 22
    assert any(row.get("detail_dropped") for row in rows)
    assert rows[0]["detail"] == rows[-1]["detail"] == {"majority_class": 0.5}


def test_the_write_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "evaluation_report.json"
    path.write_text("old", encoding="utf-8")

    def refuse(_source: str, _target: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(report.os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        write_report(path, {"subject": [Score("mae@1", 1.0, 1)]}, 1)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text(encoding="utf-8") == "old"
