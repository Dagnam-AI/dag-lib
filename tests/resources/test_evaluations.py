"""The evaluation calls of ``dagnam.foundation``."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from dagnam import foundation
from dagnam._core.client import DagnamClient
from dagnam._types import JsonObject
from dagnam.resources.foundation import CatalogueRef, RunRef, Subject, VersionRef

RUN: dict[str, Any] = {"run_id": "e1", "training_job_id": "j1", "resolved_params": {}}

REQUIRED: dict[str, Any] = {
    "project_id": "p1",
    "dataset_version_id": "dv1",
    "dataset_split": "test",
    "scorer_keys": ["accuracy@1"],
}

SUBJECTS: list[tuple[Subject, dict[str, str]]] = [
    (VersionRef("v1"), {"version_id": "v1"}),
    (CatalogueRef("c1"), {"catalogue_id": "c1"}),
    (RunRef("j1"), {"training_job_id": "j1"}),
]


def _client() -> MagicMock:
    return MagicMock(
        spec=DagnamClient,
        create_evaluation=MagicMock(return_value=RUN),
        training_compute_options=MagicMock(return_value={"options": []}),
    )


@pytest.mark.parametrize(("subject", "sent"), SUBJECTS)
def test_each_subject_form_builds_its_body(subject: Subject, sent: dict[str, str]) -> None:
    c = _client()
    assert foundation.evaluate(**REQUIRED, subject=subject, baseline=subject, client=c) == RUN
    c.create_evaluation.assert_called_once_with(
        {
            "project_id": "p1",
            "subject": sent,
            "baseline": sent,
            "dataset_version_id": "dv1",
            "dataset_split": "test",
            "scorer_keys": ["accuracy@1"],
            "scorer_params": {},
            "confirm_resource_warning": False,
        }
    )


def test_the_version_id_keywords_are_version_refs() -> None:
    c = _client()
    foundation.evaluate(**REQUIRED, subject_version_id="v1", baseline_version_id="v0", client=c)
    sent = c.create_evaluation.call_args.args[0]
    assert (sent["subject"], sent["baseline"]) == ({"version_id": "v1"}, {"version_id": "v0"})


def test_every_optional_is_sent_when_given() -> None:
    c = _client()
    params: JsonObject = {"runner": {"batch_size": 8}, "accuracy@1": {"a_later_param": 7}}
    foundation.evaluate(
        **REQUIRED,
        subject=VersionRef("v1"),
        scorer_params=params,
        max_examples=10,
        max_duration_seconds=120,
        confirm_resource_warning=True,
        compute={"class": "a10g", "gpu_count": 1},
        rate_id="rate-1",
        client=c,
    )
    sent = c.create_evaluation.call_args.args[0]
    assert sent["baseline"] is None
    assert sent["scorer_params"] == params
    assert sent["max_examples"] == 10
    assert sent["max_duration_seconds"] == 120
    assert sent["confirm_resource_warning"] is True
    assert sent["compute"] == {"class": "a10g", "gpu_count": 1}
    assert sent["rate_id"] == "rate-1"


def test_a_run_is_priced_with_the_body_a_submit_would_send() -> None:
    c = _client()
    request: dict[str, Any] = {**REQUIRED, "subject": RunRef("j1"), "max_examples": 5}
    assert foundation.evaluation_compute_options(**request, client=c) == {"options": []}
    foundation.evaluate(**request, client=c)
    assert c.training_compute_options.call_args.args[0] == c.create_evaluation.call_args.args[0]


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({}, "Give the model to score"),
        ({"subject": VersionRef("v"), "subject_version_id": "v"}, "not both"),
        (
            {"subject_version_id": "v", "baseline": VersionRef("b"), "baseline_version_id": "b"},
            "Give baseline or baseline_version_id, not both",
        ),
    ],
)
def test_a_model_is_named_exactly_once(given: dict[str, Any], message: str) -> None:
    c = _client()
    with pytest.raises(ValueError, match=message):
        foundation.evaluate(**REQUIRED, **given, client=c)
    c.create_evaluation.assert_not_called()


@pytest.mark.parametrize(("subject", "sent"), SUBJECTS)
def test_list_scorers_passes_the_answer_through(subject: Subject, sent: dict[str, str]) -> None:
    answer = {"runner": "r", "offered": [{"key": "mae@1"}], "not_offered": []}
    c = MagicMock(spec=DagnamClient, list_evaluation_scorers=MagicMock(return_value=answer))
    assert foundation.list_scorers(subject, "dv1", client=c) is answer
    c.list_evaluation_scorers.assert_called_once_with(
        {**sent, "dataset_version_id": "dv1", "dataset_split": "test"}
    )


def test_predictions_are_saved_under_the_run_id(tmp_path: Path) -> None:
    c = MagicMock(spec=DagnamClient)
    saved = foundation.download_predictions("e 1", tmp_path, client=c)
    c.download_evaluation_predictions.assert_called_once_with(
        "e 1", tmp_path / "e%201-predictions.jsonl"
    )
    assert saved == c.download_evaluation_predictions.return_value


def test_get_evaluation_delegates() -> None:
    c = MagicMock(spec=DagnamClient, get_evaluation=MagicMock(return_value=RUN))
    assert foundation.get_evaluation("e1", client=c) == RUN
    c.get_evaluation.assert_called_once_with("e1")


def test_list_evaluations_delegates() -> None:
    results = {"items": [{"scorer_key": "accuracy@1", "value": 0.9}]}
    c = MagicMock(spec=DagnamClient, list_version_evaluations=MagicMock(return_value=results))
    assert foundation.list_evaluations("v1", client=c) == results
    c.list_version_evaluations.assert_called_once_with("v1")
