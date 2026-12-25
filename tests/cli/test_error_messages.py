"""CLI wording for the API v2 refusals and the platform's error codes."""

from __future__ import annotations

import pytest

from dagnam._core.exceptions import TrainingStateError
from dagnam._core.exceptions_platform import (
    ClientTooOldError,
    ComputeNotSelectableError,
    PlatformTooOldError,
    PriceChangedError,
)
from dagnam.cli import error_messages, errors


def _plain(exc: BaseException) -> str:
    return errors.render_report(errors._report_for(exc), color=False)


def test_a_platform_without_api_v2_says_which_release_to_use() -> None:
    text = _plain(PlatformTooOldError())
    assert "this platform does not serve API v2 yet" in text
    assert "pip install 'dagnam<0.26'" in text
    assert "DAGNAM_API_URL" in text


def test_a_library_too_old_names_the_minimum_when_the_platform_does() -> None:
    named = _plain(ClientTooOldError(minimum_version="0.26.1"))
    assert "dagnam 0.26.1 or newer" in named
    assert "pip install -U dagnam" in named
    anonymous = _plain(ClientTooOldError())
    assert "Needs" not in anonymous
    assert "pip install -U dagnam" in anonymous


def test_a_compute_refusal_shows_the_platforms_suggestion() -> None:
    exc = ComputeNotSelectableError(
        "The weights do not fit.",
        code="compute_not_selectable",
        reason_code="weights_do_not_fit",
        needed_bytes=10,
        have_bytes=4,
        suggestion={"kind": "choose", "class": "big", "gpu_count": 2},
    )
    text = _plain(exc)
    assert "that compute choice cannot be used" in text
    assert "weights_do_not_fit" in text
    assert "needs 10 bytes, has 4" in text
    assert "The platform suggests: kind=choose, class=big, gpu_count=2" in text


def test_a_compute_refusal_without_a_suggestion_says_none_would_fit() -> None:
    exc = ComputeNotSelectableError("Too big.", code="no_gpu_tier_fits")
    text = _plain(exc)
    assert "Reason" not in text
    assert "Memory" not in text
    assert "No change to this request makes it fit" in text


def test_a_moved_price_says_to_look_again() -> None:
    known = _plain(PriceChangedError("Look again.", rate_id="r", credits_per_hour=12))
    assert "the price moved since you looked" in known
    assert "12 credits per hour" in known
    assert "Run the options command again" in known
    assert "New price" not in _plain(PriceChangedError("Look again."))


def test_a_moved_token_price_names_the_terms_in_force() -> None:
    moved = PriceChangedError(
        "Look again.", offer="demo-pool", tokens_in=12, tokens_out=23, wake_fee_credits_max=4
    )
    text = " ".join(_plain(moved).split())
    assert "offer demo-pool" in text
    assert "12 credits per million input tokens, 23 per million output tokens" in text
    assert "at most 4 credits" in text


@pytest.mark.parametrize(
    ("reason", "title"),
    [
        ("job_not_cancellable", "cannot be cancelled"),
        ("job_not_restartable", "cannot be restarted"),
        ("retrain_live", "already has a retrain"),
        ("not_paused", "not paused"),
        ("something_new", "not ready for that yet"),
        (None, "not ready for that yet"),
    ],
)
def test_a_training_state_reason_has_its_own_wording(reason: str | None, title: str) -> None:
    report = error_messages.training_state_report(TrainingStateError("Nope.", reason=reason))
    assert title in report.title
    assert ("Detail", "Nope.") in report.fields


@pytest.mark.parametrize(
    ("reason", "title", "command", "note"),
    [
        (
            "resume_optimizer_state_unsupported",
            "this run's checkpoints hold no optimizer state",
            "--optimizer-state weights_only",
            "run the command again with this to start with a fresh optimizer",
        ),
        (
            "resume_weights_only_not_offered",
            "this run's checkpoints restore the optimizer state",
            "",
            "Run the command again without --optimizer-state weights_only.",
        ),
    ],
)
def test_an_optimizer_state_refusal_names_the_flag(
    reason: str, title: str, command: str, note: str
) -> None:
    report = error_messages.training_state_report(TrainingStateError("Nope.", reason=reason))
    assert report.title == title
    assert report.tries == [(command, note)]


@pytest.mark.parametrize(
    "reason",
    [
        "not_a_design_run",
        "not_a_platform_run",
        "design_framework_unsupported",
        "no_final_model",
        "final_model_too_large",
        "design_unavailable",
    ],
)
def test_a_model_that_can_never_be_saved_does_not_say_to_wait(reason: str) -> None:
    report = error_messages.training_state_report(TrainingStateError("Nope.", reason=reason))
    assert report.title == "this run's model cannot be saved"
    assert report.tries == [("dagnam training get <id>", "check the job's current status")]
