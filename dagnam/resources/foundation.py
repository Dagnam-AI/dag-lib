"""Foundation fine-tuning — the public SDK surface.

Fine-tune a curated base model with a shipped training recipe:

.. code-block:: python

    import dagnam

    recipe = dagnam.foundation.list_recipes()["items"][0]
    base = dagnam.foundation.list_bases(limit=5)["items"][0]
    # `recipe["hyperparameters"]` is a JSON Schema document -- the same one the
    # API validates against. Read the bounds from it; never restate them.
    request = dict(
        project_id=project_id,
        base_catalog_entry_id=base["id"],
        dataset_version_id=dataset_version_id,
        recipe_key=recipe["key"],
        hyperparameters={"max_seq_length": 2048},
    )
    # Starts nothing. Show the price, and submit the row the user agrees to.
    priced = dagnam.foundation.compute_options(**request)
    row = next(row for row in priced["options"] if row["selectable"])
    run = dagnam.foundation.submit(
        **request,
        compute={"class": row["class"], "gpu_count": row["gpu_count"]},
        rate_id=row["rate_id"],
    )
    dagnam.foundation.get_run(run["run_id"])["status"]

Scoring a model (``list_scorers``, ``evaluate``) is described in
:mod:`dagnam.resources.evaluations`.

Recipes and catalog entries come back exactly as served, and
``hyperparameters`` is forwarded exactly as given. That is the one design rule
of this module: a recipe declares its own hyperparameters once, and both the
form a caller renders and the validation the API performs must read that same
declaration. A convenience here that re-typed a field, capped a value, or
dropped an unrecognised key would create a second source that can disagree
with the first -- and would make every recipe published after this release
partly unusable. The API owns the verdict; this module owns the round trip.
"""

from __future__ import annotations

from collections.abc import Callable
import time

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import RunFailedError
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject
from dagnam.resources.evaluations import (
    CatalogueRef,
    RunRef,
    Subject,
    VersionRef,
    download_predictions,
    evaluate,
    evaluation_compute_options,
    get_evaluation,
    list_evaluations,
    list_scorers,
)

# The job status values a run can settle on; everything else is still moving.
_COMPLETED = "completed"
_FAILED_STATES = frozenset({"failed", "cancelled", "timeout"})


def list_bases(
    *,
    cursor: str | None = None,
    limit: int | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """List curated base models, one page at a time (``items``, ``next_cursor``, ``total``).

    Each entry carries the ``family`` a recipe's ``compatible_families``
    matches on, and the ``gated`` flag the submit gate refuses on -- so a
    caller can narrow the list to what it may actually fine-tune.

    Walk every page with ``dagnam.iter_items(lambda c: list_bases(cursor=c))``.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_foundation_catalog(cursor=cursor, limit=limit)


def list_recipes(
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """List the shipped training recipes, serialized as the API published them.

    Each entry's ``"hyperparameters"`` describes every tunable the recipe
    accepts, with its type, default and bounds. It is returned untouched: render
    from it, and the form cannot advertise a limit the API does not enforce.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_training_recipes()


def _run_body(
    project_id: str,
    base_catalog_entry_id: str,
    dataset_version_id: str,
    recipe_key: str,
    hyperparameters: JsonObject | None,
    dataset_field_bindings: JsonObject | None,
    confirm_resource_warning: bool | None,
) -> JsonObject:
    """The body that a run's price and its create share, so both size the same run."""
    body: JsonObject = {
        "project_id": project_id,
        "base_catalog_entry_id": base_catalog_entry_id,
        "dataset_version_id": dataset_version_id,
        "recipe_key": recipe_key,
        "hyperparameters": hyperparameters or {},
        "dataset_field_bindings": dataset_field_bindings or {},
    }
    if confirm_resource_warning is not None:
        body["confirm_resource_warning"] = confirm_resource_warning
    return body


def compute_options(
    *,
    project_id: str,
    base_catalog_entry_id: str,
    dataset_version_id: str,
    recipe_key: str,
    hyperparameters: JsonObject | None = None,
    dataset_field_bindings: JsonObject | None = None,
    confirm_resource_warning: bool | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Price a fine-tuning run before submitting it. Starts and reserves nothing.

    Takes :func:`submit`'s arguments without ``compute`` and ``rate_id``. Each row
    of ``options`` is one GPU class and count with ``selectable``,
    ``credits_per_hour``, ``credits_min``/``credits_max`` and ``rate_id``;
    ``default`` names the row a submit without ``compute`` takes, and
    ``nothing_fits`` says why when no row can be chosen.
    """
    body = _run_body(
        project_id,
        base_catalog_entry_id,
        dataset_version_id,
        recipe_key,
        hyperparameters,
        dataset_field_bindings,
        confirm_resource_warning,
    )
    return resolve_client(client, api_key, api_url).training_compute_options(body)


def submit(
    *,
    project_id: str,
    base_catalog_entry_id: str,
    dataset_version_id: str,
    recipe_key: str,
    hyperparameters: JsonObject | None = None,
    dataset_field_bindings: JsonObject | None = None,
    compute: JsonObject | None = None,
    rate_id: str | None = None,
    confirm_resource_warning: bool | None = None,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Submit a fine-tuning run and return its frozen specification.

    ``hyperparameters`` is forwarded verbatim and validated by the API against
    the recipe's own schema -- omit it to train on the recipe's defaults.
    ``dataset_field_bindings`` maps the recipe's expected fields onto the
    dataset's actual column names. ``compute`` is ``{"class": ..., "gpu_count": ...}``
    and ``rate_id`` the price it was shown at; read both from a row of
    :func:`compute_options` and show its price before submitting.

    Returns the created run: ``run_id``, ``training_job_id`` (follow the job
    with the training APIs), the ``resolved_hyperparameters`` the run was
    frozen with, and its cost estimate.

    Raises:
        APIError: an id in the request did not resolve to something this
            caller may use (404, uniform for every id so it cannot be used to
            probe for other people's projects or datasets).
        APIError: the request was refused (422) -- the recipe rejected the base,
            the dataset or a hyperparameter, an id is not a well-formed UUID, or
            a field the API declares is not honoured yet.
        PriceChangedError: ``rate_id`` is no longer the price in force.
        QuotaExceededError: the account is at its concurrent-training limit.
        ComputeNotSelectableError: the model does not fit the chosen compute; carries
            the platform's ``suggestion``.
    """
    resolved = resolve_client(client, api_key, api_url)
    payload = _run_body(
        project_id,
        base_catalog_entry_id,
        dataset_version_id,
        recipe_key,
        hyperparameters,
        dataset_field_bindings,
        confirm_resource_warning,
    )
    choice: JsonObject = {"compute": compute, "rate_id": rate_id}
    payload.update({key: value for key, value in choice.items() if value is not None})
    return resolved.create_foundation_run(payload)


def get_run(
    run_id: str,
    *,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Read a run: its frozen specification plus its job's live status.

    Raises:
        FoundationRunNotFoundError: no such run for this caller. The API
            answers the same 404 for a run that does not exist and one that
            belongs to someone else.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_foundation_run(run_id)


def wait_run(
    run_id: str,
    *,
    poll_seconds: float = 15.0,
    timeout: float = 7200.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    client: DagnamClient | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
) -> JsonObject:
    """Poll :func:`get_run` every ``poll_seconds`` until the run settles.

    Returns the completed run. ``sleep``/``now`` are injectable so a caller
    (or a test) can drive the clock.

    Raises:
        RunFailedError: the run ended ``failed``, ``cancelled`` or ``timeout``;
            carries the server's ``error_message`` as ``reason``.
        TimeoutError: ``timeout`` seconds elapsed with the run still moving.
        FoundationRunNotFoundError: no such run for this caller.
    """
    resolved = resolve_client(client, api_key, api_url)
    deadline = now() + timeout
    while True:
        run = resolved.get_foundation_run(run_id)
        status = str(run.get("status") or "")
        if status == _COMPLETED:
            return run
        if status in _FAILED_STATES:
            reason = run.get("error_message")
            raise RunFailedError(run_id, status, reason if isinstance(reason, str) else None)
        remaining = deadline - now()
        if remaining <= 0:
            raise TimeoutError(
                f"Foundation run '{run_id}' still {status or 'unknown'!r} after {timeout:.0f}s"
            )
        sleep(min(poll_seconds, remaining))


__all__ = [
    "CatalogueRef",
    "RunRef",
    "Subject",
    "VersionRef",
    "compute_options",
    "download_predictions",
    "evaluate",
    "evaluation_compute_options",
    "get_evaluation",
    "get_run",
    "list_bases",
    "list_evaluations",
    "list_recipes",
    "list_scorers",
    "submit",
]
