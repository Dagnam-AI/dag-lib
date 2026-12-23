"""Scoring a model on a dataset split, on the platform. Public as ``dagnam.foundation``.

.. code-block:: python

    import dagnam

    subject = dagnam.foundation.VersionRef(version_id)
    offered = dagnam.foundation.list_scorers(subject, dataset_version_id)["offered"]
    request = dict(
        project_id=project_id,
        subject=subject,
        dataset_version_id=dataset_version_id,
        dataset_split="test",
        scorer_keys=[offered[0]["key"]],
    )
    # Starts nothing. Show the price, and submit the row the user agrees to.
    priced = dagnam.foundation.evaluation_compute_options(**request)
    row = next(row for row in priced["options"] if row["selectable"])
    run = dagnam.foundation.evaluate(
        **request,
        compute={"class": row["class"], "gpu_count": row["gpu_count"]},
        rate_id=row["rate_id"],
    )
    dagnam.foundation.get_evaluation(run["run_id"])["results"]

Every answer comes back as served. To score predictions on your own machine,
with the same metrics, use :func:`dagnam.evaluation.score`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from dagnam._core.client import DagnamClient
from dagnam._core.client.common import quote_path_segment
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject


@dataclass(frozen=True)
class VersionRef:
    """A model version in your workspace's registry."""

    version_id: str


@dataclass(frozen=True)
class CatalogueRef:
    """A base model of the catalogue, as the platform holds it."""

    catalogue_id: str


@dataclass(frozen=True)
class RunRef:
    """The final model of a completed training run of one of your designs."""

    training_job_id: str


type Subject = VersionRef | CatalogueRef | RunRef
"""What an evaluation can score."""


def _side(ref: Subject | None, version_id: str | None, name: str) -> JsonObject | None:
    """One side of a run as the API reads it, from its ref or from ``<name>_version_id``."""
    if ref is not None and version_id is not None:
        raise ValueError(f"Give {name} or {name}_version_id, not both.")
    if version_id is not None:
        ref = VersionRef(version_id)
    return None if ref is None else dict(asdict(ref))


def _evaluation_body(
    project_id: str,
    subject: Subject | None,
    subject_version_id: str | None,
    baseline: Subject | None,
    baseline_version_id: str | None,
    dataset_version_id: str,
    dataset_split: str,
    scorer_keys: list[str],
    scorer_params: JsonObject | None,
    max_examples: int | None,
    confirm_resource_warning: bool,
    max_duration_seconds: int | None,
) -> JsonObject:
    """The body that a run's price and its create share, so both size the same run."""
    scored = _side(subject, subject_version_id, "subject")
    if scored is None:
        raise ValueError("Give the model to score: subject=VersionRef, CatalogueRef or RunRef.")
    body: JsonObject = {
        "project_id": project_id,
        "subject": scored,
        "baseline": _side(baseline, baseline_version_id, "baseline"),
        "dataset_version_id": dataset_version_id,
        "dataset_split": dataset_split,
        "scorer_keys": [str(key) for key in scorer_keys],
        "scorer_params": scorer_params or {},
        "confirm_resource_warning": confirm_resource_warning,
    }
    if max_examples is not None:
        body["max_examples"] = max_examples
    if max_duration_seconds is not None:
        body["max_duration_seconds"] = max_duration_seconds
    return body


def list_scorers(
    subject: Subject,
    dataset_version_id: str,
    dataset_split: str = "test",
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """What can score ``subject`` on this split. Starts nothing and costs nothing.

    ``offered`` lists each scorer with its ``params`` (name, default, bounds);
    ``not_offered`` names what the data lacks for the others (``missing``).
    ``runner`` and ``runner_params`` say how the predictions are made.

    Raises:
        APIError: an id did not resolve to something this caller may use (404),
            or nothing can run this model (422, ``evaluation_subject_unsupported``).
    """
    resolved = resolve_client(client, api_key, api_url)
    params = {
        **asdict(subject),
        "dataset_version_id": dataset_version_id,
        "dataset_split": dataset_split,
    }
    return resolved.list_evaluation_scorers(params)


def evaluation_compute_options(
    *,
    project_id: str,
    dataset_version_id: str,
    dataset_split: str,
    scorer_keys: list[str],
    subject: Subject | None = None,
    subject_version_id: str | None = None,
    baseline: Subject | None = None,
    baseline_version_id: str | None = None,
    scorer_params: JsonObject | None = None,
    max_examples: int | None = None,
    confirm_resource_warning: bool = False,
    max_duration_seconds: int | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Price an evaluation before submitting it. Starts and reserves nothing.

    Takes :func:`evaluate`'s arguments without ``compute`` and ``rate_id``. The
    answer has the shape of :func:`dagnam.foundation.compute_options`: one row of
    ``options`` per compute choice, and ``default`` naming the row a submit
    without ``compute`` takes.
    """
    body = _evaluation_body(
        project_id,
        subject,
        subject_version_id,
        baseline,
        baseline_version_id,
        dataset_version_id,
        dataset_split,
        scorer_keys,
        scorer_params,
        max_examples,
        confirm_resource_warning,
        max_duration_seconds,
    )
    return resolve_client(client, api_key, api_url).training_compute_options(body)


def evaluate(
    *,
    project_id: str,
    dataset_version_id: str,
    dataset_split: str,
    scorer_keys: list[str],
    subject: Subject | None = None,
    subject_version_id: str | None = None,
    baseline: Subject | None = None,
    baseline_version_id: str | None = None,
    scorer_params: JsonObject | None = None,
    max_examples: int | None = None,
    confirm_resource_warning: bool = False,
    max_duration_seconds: int | None = None,
    compute: JsonObject | None = None,
    rate_id: str | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Score a model on a dataset split. This spends credits.

    ``subject`` is the model: a :class:`VersionRef`, :class:`CatalogueRef` or
    :class:`RunRef`; ``subject_version_id=`` is short for a ``VersionRef``.
    ``baseline`` scores a second model in the same run, to compare. Ask
    :func:`list_scorers` which ``scorer_keys`` apply. ``scorer_params`` maps a
    scorer key, or ``"runner"`` (``batch_size``, ``max_new_tokens``,
    ``max_length``), to its params. ``max_examples`` scores a random sample of that
    many rows of the split, drawn with a fixed seed (not the first rows).
    ``max_duration_seconds`` caps the run (60 to 86,400; an hour when omitted).
    ``compute`` and ``rate_id`` come from a row of :func:`evaluation_compute_options`.

    Returns the created run: ``run_id``, ``training_job_id`` (follow the job
    with the training APIs), and the ``resolved_params`` it was frozen with.

    Raises:
        ValueError: no subject, or a model named both ways.
        APIError: an id in the request did not resolve to something this
            caller may use (404, uniform for every id so it cannot be used to
            probe for other people's projects, models or datasets), or the
            request was refused (400 or 422; ``code`` says why).
        PriceChangedError: ``rate_id`` is no longer the price in force.
        QuotaExceededError: the account is at its concurrent-training limit.
    """
    resolved = resolve_client(client, api_key, api_url)
    payload = _evaluation_body(
        project_id,
        subject,
        subject_version_id,
        baseline,
        baseline_version_id,
        dataset_version_id,
        dataset_split,
        scorer_keys,
        scorer_params,
        max_examples,
        confirm_resource_warning,
        max_duration_seconds,
    )
    choice: JsonObject = {"compute": compute, "rate_id": rate_id}
    payload.update({key: value for key, value in choice.items() if value is not None})
    return resolved.create_evaluation(payload)


def download_predictions(
    run_id: str,
    out: str | Path = ".",
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> Path:
    """Save an evaluation run's predictions in the directory ``out`` and return the file.

    JSON lines of the subject's first rows (at most 1,000), each ``{"index", "input",
    "reference", "output"}``, checked against the platform's SHA-256.

    Raises:
        APIError: ``status_code`` 404 while the run has none, 410 once the file is gone.
        ChecksumError: the file does not match its digest; nothing is written.
    """
    dest = Path(out) / f"{quote_path_segment(run_id)}-predictions.jsonl"
    return resolve_client(client, api_key, api_url).download_evaluation_predictions(run_id, dest)


def get_evaluation(
    run_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Read an evaluation run: what it was frozen to score, and the scores so far.

    Each of ``results`` carries its ``scorer_key``, ``value`` and ``sample_count``,
    and where the platform records them ``role`` (``subject`` or ``baseline``),
    ``interval_low`` and ``interval_high`` (95%) and ``detail``.

    Raises:
        EvaluationRunNotFoundError: no such run for this caller. The API
            answers the same 404 for a run that does not exist and one that
            belongs to someone else.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_evaluation(run_id)


def list_evaluations(
    version_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """List the evaluation runs that score a registry model version.

    Newest first, one page of at most 50. A version no run has scored answers
    an empty ``items``, and is not an error.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_version_evaluations(version_id)
