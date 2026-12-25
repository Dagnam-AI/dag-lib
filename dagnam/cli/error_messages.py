"""CLI reports keyed on the platform's error ``code`` and on the API v2 refusals.

:mod:`dagnam.cli.errors` dispatches to these by exception type. The wording of a code lives here,
so the renderer there stays a registry.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from dagnam.cli.presentation import ErrorReport

if TYPE_CHECKING:
    from dagnam._core.exceptions import TrainingStateError
    from dagnam._core.exceptions_platform import (
        ClientTooOldError,
        ComputeNotSelectableError,
        PriceChangedError,
    )

_JOB_GET_TRY = ("dagnam training get <id>", "check the job's current status")
_TRAINING_STATE_TITLES: dict[str | None, tuple[str, tuple[str, str]]] = {
    "not_paused": ("the training job is not paused", _JOB_GET_TRY),
    "resume_optimizer_state_unsupported": (
        "this run's checkpoints hold no optimizer state",
        (
            "--optimizer-state weights_only",
            "run the command again with this to start with a fresh optimizer",
        ),
    ),
    "resume_weights_only_not_offered": (
        "this run's checkpoints restore the optimizer state",
        ("", "Run the command again without --optimizer-state weights_only."),
    ),
    "checkpoint_unavailable": (
        "the paused job's saved checkpoint cannot be read",
        ("dagnam checkpoint list <id>", "see which checkpoints are saved, then restore one"),
    ),
    "storage_full": (
        "the workspace's storage is full",
        ("dagnam usage", "see what is used; free some storage, then pause again"),
    ),
    # ``training save-model`` refusals that no amount of waiting changes.
    **dict.fromkeys(
        (
            "not_a_design_run",
            "not_a_platform_run",
            "design_framework_unsupported",
            "no_final_model",
            "final_model_too_large",
            "design_unavailable",
        ),
        ("this run's model cannot be saved", _JOB_GET_TRY),
    ),
    "not_accepting_checkpoints": ("the training job is not accepting checkpoints", _JOB_GET_TRY),
    "job_not_cancellable": ("the training job cannot be cancelled now", _JOB_GET_TRY),
    "job_not_restartable": ("the training job cannot be restarted now", _JOB_GET_TRY),
    "retrain_live": (
        "this workload already has a retrain",
        ("dagnam training list", "find the retrain that is already running"),
    ),
}
_CANNOT_RESUME = (
    "the training job cannot be resumed",
    ("dagnam checkpoint list <id>", "see which checkpoints are saved"),
)
_TRAINING_NOT_READY = (
    "the training job is not ready for that yet",
    ("", "Wait a few minutes, then retry."),
)


def training_state_report(exc: BaseException) -> ErrorReport:
    state = cast("TrainingStateError", exc)
    fallback = _TRAINING_NOT_READY
    if (state.reason or "").startswith("resume_"):
        fallback = _CANNOT_RESUME
    title, hint = _TRAINING_STATE_TITLES.get(state.reason, fallback)
    return ErrorReport(title=title, fields=[("Detail", state.message)], tries=[hint])


def platform_too_old_report(exc: BaseException) -> ErrorReport:
    return ErrorReport(
        title="this platform does not serve API v2 yet",
        fields=[("Detail", str(exc))],
        tries=[
            ("pip install 'dagnam<0.26'", "use the release that matches this platform"),
            ("dagnam config list", "check api_url / DAGNAM_API_URL"),
        ],
    )


def client_too_old_report(exc: BaseException) -> ErrorReport:
    minimum = cast("ClientTooOldError", exc).minimum_version
    fields = [("Needs", f"dagnam {minimum} or newer")] if minimum else []
    return ErrorReport(
        title="this version of dagnam is too old for the platform",
        fields=fields,
        tries=[("pip install -U dagnam", "upgrade the library")],
    )


def _suggestion_text(suggestion: Mapping[str, object]) -> str:
    return ", ".join(f"{key}={value}" for key, value in suggestion.items())


def compute_refusal_report(exc: BaseException) -> ErrorReport:
    """A compute choice that cannot be made, with the platform's one change that would fit."""
    refusal = cast("ComputeNotSelectableError", exc)
    fields = [("Detail", refusal.message)]
    if refusal.reason_code:
        fields.append(("Reason", refusal.reason_code))
    if refusal.needed_bytes is not None and refusal.have_bytes is not None:
        fields.append(("Memory", f"needs {refusal.needed_bytes} bytes, has {refusal.have_bytes}"))
    if refusal.suggestion:
        tries = [("", f"The platform suggests: {_suggestion_text(refusal.suggestion)}")]
    elif refusal.reason_code == "gpu_cap":
        tries = [("dagnam deployments list", "delete a deployment that holds a GPU, then retry")]
    else:
        tries = [("", "No change to this request makes it fit; choose a different compute class.")]
    return ErrorReport(title="that compute choice cannot be used", fields=fields, tries=tries)


def price_changed_report(exc: BaseException) -> ErrorReport:
    moved = cast("PriceChangedError", exc)
    fields = [("Detail", moved.message)]
    if moved.credits_per_hour is not None:
        fields.append(("New price", f"{moved.credits_per_hour} credits per hour"))
    if moved.offer is not None:
        fields.append(
            (
                "In force",
                f"offer {moved.offer}: {moved.tokens_in} credits per million input tokens,"
                f" {moved.tokens_out} per million output tokens; a wake-up at most"
                f" {moved.wake_fee_credits_max} credits",
            )
        )
    return ErrorReport(
        title="the price moved since you looked",
        fields=fields,
        tries=[("", "Run the options command again, then confirm the new price.")],
    )
