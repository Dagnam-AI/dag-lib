"""Credit, permission, deployment-limit and idempotency refusals."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from tests.core.client.rejection_stubs import (
    EVERY_MAPPER as _EVERY_MAPPER,
    Resp as _Resp,
    account_body as _account_body,
    json_resp as _json,
    resp as _resp,
)

from dagnam._core._resume import IN_PROGRESS_TEXT
from dagnam._core.client import common, rejections
from dagnam._core.exceptions import (
    AccountPendingDeletionError,
    AccountSuspendedError,
    APIError,
    DeploymentStateError,
    InsufficientCreditsError,
    PermissionDeniedError,
    QuotaExceededError,
)


def test_insufficient_credits_402_reads_user_message_and_carries_the_numbers() -> None:
    # The credit preflight wraps its body in ``detail`` and names the text
    # ``user_message``: both used to be missed, leaving "Plan limit reached".
    # The sentence is the platform's own, so nothing is appended to it.
    body = {
        "detail": {
            "error": "insufficient_credits",
            "user_message": "Your credit balance does not cover this job's estimated cost.",
            "required_credits": 120,
            "available_credits": 40,
        }
    }
    with pytest.raises(InsufficientCreditsError) as ei:
        common.raise_for_training_job(_json(402, body), "job-1")
    assert str(ei.value) == "Your credit balance does not cover this job's estimated cost."
    assert ei.value.required_credits == 120
    assert ei.value.available_credits == 40


def test_402_credit_numbers_must_be_integers() -> None:
    body = {"error": "insufficient_credits", "required_credits": "lots", "available_credits": True}
    with pytest.raises(QuotaExceededError) as ei:
        common.raise_for_generic(_json(402, body))
    assert not isinstance(ei.value, InsufficientCreditsError)
    assert str(ei.value) == "Plan limit reached"


def test_402_string_detail_surfaces_the_text() -> None:
    with pytest.raises(QuotaExceededError) as ei:
        common.raise_for_generic(_json(402, {"detail": "plan limit"}))
    assert str(ei.value) == "plan limit"


_PERMISSION_BODIES = [
    ("insufficient_scope", {"detail": {"error": "insufficient_scope", "message": "Needs write."}}),
    (
        "api_key_not_allowed",
        {"detail": {"error": "api_key_not_allowed", "message": "Needs a web session."}},
    ),
    ("feature_gated", {"error": "feature_gated", "message": "Not on your plan."}),
    (
        "remote_gpu_not_entitled",
        {"detail": {"error": "remote_gpu_not_entitled", "user_message": "No remote GPU."}},
    ),
    (
        "compute_strategy_not_in_tier",
        {
            "detail": {
                "error": "compute_strategy_not_in_tier",
                "user_message": "Strategy needs Pro.",
                "remediation_hints": ["upgrade_to_pro"],
            }
        },
    ),
]


@pytest.mark.parametrize(("reason", "payload"), _PERMISSION_BODIES)
@pytest.mark.parametrize("raiser", _EVERY_MAPPER)
def test_permission_refusals_are_typed_on_every_mapper(
    raiser: Callable[[_Resp], None], reason: str, payload: dict[str, object]
) -> None:
    with pytest.raises(PermissionDeniedError) as ei:
        raiser(_json(403, payload))
    assert ei.value.reason == reason
    assert ei.value.status_code == 403
    assert "{" not in str(ei.value)  # a readable message, never the raw JSON body


def test_insufficient_scope_carries_the_required_scopes() -> None:
    body = {
        "detail": {
            "error": "insufficient_scope",
            "message": "API key does not have permission for this operation",
            "required_scopes": ["write", "write:datasets"],
        }
    }
    with pytest.raises(PermissionDeniedError) as ei:
        common.raise_for_generic(_json(403, body))
    assert ei.value.required_scopes == ["write", "write:datasets"]


@pytest.mark.parametrize(
    ("scopes", "expected"),
    [
        (None, None),
        ("write", None),  # not a list
        (["write", 3, None, "read"], ["write", "read"]),  # non-strings dropped
    ],
)
def test_required_scopes_ignores_malformed_values(scopes: object, expected: object) -> None:
    detail: dict[str, object] = {"error": "insufficient_scope", "message": "No."}
    if scopes is not None:
        detail["required_scopes"] = scopes
    with pytest.raises(PermissionDeniedError) as ei:
        common.raise_for_generic(_json(403, {"detail": detail}))
    assert ei.value.required_scopes == expected


def test_permission_refusal_without_message_names_the_reason() -> None:
    with pytest.raises(PermissionDeniedError) as ei:
        common.raise_for_generic(_json(403, {"detail": {"error": "insufficient_scope"}}))
    assert "insufficient_scope" in str(ei.value)


def test_unknown_403_marker_stays_plain_api_error() -> None:
    with pytest.raises(APIError) as ei:
        common.raise_for_generic(_json(403, {"detail": {"error": "admin_only"}}))
    assert not isinstance(ei.value, PermissionDeniedError)


def test_permission_marker_on_another_status_is_not_misread() -> None:
    with pytest.raises(APIError) as ei:
        common.raise_for_generic(_json(400, {"error": "feature_gated", "message": "x"}))
    assert not isinstance(ei.value, PermissionDeniedError)


@pytest.mark.parametrize("raiser", _EVERY_MAPPER)
def test_account_pending_deletion_is_typed_on_every_mapper(
    raiser: Callable[[_Resp], None],
) -> None:
    with pytest.raises(AccountPendingDeletionError) as ei:
        raiser(
            _resp(
                403,
                text=_account_body("account_pending_deletion", "Scheduled."),
                content_type="application/json",
            )
        )
    assert "Scheduled." in str(ei.value)
    assert isinstance(ei.value, AccountSuspendedError)  # existing handlers keep catching it


def test_account_pending_deletion_default_message() -> None:
    with pytest.raises(AccountPendingDeletionError, match="scheduled for deletion"):
        common.raise_for_generic(_json(403, {"detail": {"error": "account_pending_deletion"}}))


def test_deployment_limit_409_is_a_state_error_with_its_reason() -> None:
    body = {"detail": {"error": "deployment_limit_reached", "message": "Stop one first."}}
    with pytest.raises(DeploymentStateError) as ei:
        common.raise_for_deployment(_json(409, body), "deployment")
    assert ei.value.reason == "deployment_limit_reached"
    assert str(ei.value) == "Stop one first."


# The idempotency conflict: older servers send only the text, newer ones add the
# ``idempotency_in_progress`` marker. Both normalize to the one message the
# retry driver keys on.
_IDEMPOTENCY_BODIES = [
    pytest.param({"detail": IN_PROGRESS_TEXT}, id="text-only"),
    pytest.param(
        {"detail": {"error": "idempotency_in_progress", "message": IN_PROGRESS_TEXT}},
        id="marker-and-text",
    ),
    pytest.param(
        {"detail": {"error": "idempotency_in_progress", "message": "Still running."}},
        id="marker-with-other-text",
    ),
    pytest.param(
        {"detail": IN_PROGRESS_TEXT, "error": "idempotency_in_progress"},
        id="top-level-marker",
    ),
]


@pytest.mark.parametrize("payload", _IDEMPOTENCY_BODIES)
@pytest.mark.parametrize(
    "raiser",
    [
        common.raise_for_generic,
        lambda r: common.raise_for_deployment(r, "deployment"),
        lambda r: common.raise_for_model(r),
    ],
)
def test_idempotency_conflict_normalizes_to_the_retryable_api_error(
    raiser: Callable[[_Resp], None], payload: dict[str, object]
) -> None:
    with pytest.raises(APIError) as ei:
        raiser(_json(409, payload))
    assert type(ei.value) is APIError  # never DeploymentStateError / ModelError
    assert ei.value.status_code == 409
    assert ei.value.message == IN_PROGRESS_TEXT


def test_idempotency_marker_on_another_status_is_not_misread() -> None:
    body = {"detail": {"error": "idempotency_in_progress", "message": "x"}}
    with pytest.raises(APIError) as ei:
        common.raise_for_generic(_json(422, body))
    assert ei.value.message == "x"


def test_check_common_returns_the_decoded_detail_when_nothing_matches() -> None:
    source = rejections.check_common(_json(400, {"detail": {"error": "invalid_url"}}))
    assert source == {"error": "invalid_url"}
