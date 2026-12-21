"""Every row of the API v2 error table: a real problem document in, the named exception out."""

from __future__ import annotations

import json
from typing import NoReturn

import httpx
import pytest
import requests

from dagnam._core._resume import IN_PROGRESS_TEXT
from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client import common, common_raise
from dagnam._core.client.base import BaseDagnamClient
from dagnam._core.exceptions import (
    AccountLockedError,
    AccountPendingDeletionError,
    AccountSuspendedError,
    APIError,
    ArchitectureValidationError,
    AuthError,
    CheckpointNotFoundError,
    CodegenError,
    CodegenValidationError,
    DeploymentStateError,
    DeploymentValidationError,
    EmailNotVerifiedError,
    InsufficientCreditsError,
    InvalidURLError,
    PayloadTooLargeError,
    PermissionDeniedError,
    QuotaExceededError,
    TeardownInProgressError,
    TrainingStateError,
    UploadError,
)
from dagnam._core.exceptions_platform import ComputeNotSelectableError, PriceChangedError

URL = "https://api.test/v2/things/t1"
PROBLEM = "application/problem+json"


class _Resp:
    """The surface of a response the mappers read."""

    def __init__(self, status: int, body: object, headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self.url = URL
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.content = self.text.encode()
        self._content = self.content
        self.headers = {"Content-Type": PROBLEM, **(headers or {})}
        self.ok = False


def _problem(status: int, code: str, **members: object) -> dict[str, object]:
    return {
        "type": "about:blank",
        "title": "A title",
        "status": status,
        "code": code,
        **members,
    }


def _raise(status: int, code: str, **members: object) -> NoReturn:
    resp = _Resp(status, _problem(status, code, **members))
    common.raise_for_generic(resp)
    raise AssertionError("nothing was raised")


def _exc(status: int, code: str, **members: object) -> Exception:
    with pytest.raises(Exception) as caught:
        _raise(status, code, **members)
    return caught.value


# 401, 402 ----------------------------------------------------------------------


def test_a_401_is_an_auth_error_whatever_its_code() -> None:
    assert isinstance(_exc(401, "unauthorized"), AuthError)


def test_insufficient_credits_carries_the_figures() -> None:
    exc = _exc(
        402,
        "insufficient_credits",
        detail="You need 50 credits.",
        required=50,
        balance=20,
        next_steps=["add_credits", 7, "reduce_max_duration_seconds"],
    )
    assert isinstance(exc, InsufficientCreditsError)
    assert (exc.required_credits, exc.available_credits) == (50, 20)
    assert exc.next_steps == ("add_credits", "reduce_max_duration_seconds")
    assert str(exc) == "You need 50 credits."


def test_insufficient_credits_without_figures_is_a_plain_quota_error() -> None:
    exc = _exc(402, "insufficient_credits", detail="Not enough credits.", next_steps="add")
    assert type(exc) is QuotaExceededError
    assert str(exc) == "Not enough credits."


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (402, "limit_exceeded"),
        (409, "deployment_limit_reached"),
        (402, "spend_cap_reached"),
        (402, "billing_past_due"),
        (402, "payment_required"),
    ],
)
def test_a_limit_or_a_refused_spend_is_a_quota_error(status: int, code: str) -> None:
    exc = _exc(status, code, message="Limit reached.", limit=3, required_plan="higher")
    assert type(exc) is QuotaExceededError
    assert (exc.limit, exc.required_plan) == (3, "higher")
    assert str(exc) == "Limit reached."


def test_a_limit_answer_without_figures_has_none_and_shows_the_hints() -> None:
    exc = _exc(402, "limit_exceeded", message="Full.", remediation_hints=["Delete one", "Upgrade"])
    assert isinstance(exc, QuotaExceededError)
    assert (exc.limit, exc.required_plan) == (None, None)
    assert str(exc) == "Full. (Delete one; Upgrade)"


# 403, 423 ----------------------------------------------------------------------


def test_an_unverified_email_names_the_https_verification_link() -> None:
    exc = _exc(403, "email_not_verified", detail="Verify.", verification_url="https://x.test/v")
    assert isinstance(exc, EmailNotVerifiedError)
    assert exc.verification_url == "https://x.test/v"
    assert "https://x.test/v" in str(exc)


@pytest.mark.parametrize("url", ["javascript:alert(1)", "http://x.test/v", "https://", "", 5])
def test_an_unsafe_verification_link_is_dropped(url: object) -> None:
    exc = _exc(403, "email_not_verified", detail="Verify.", verification_url=url)
    assert isinstance(exc, EmailNotVerifiedError)
    assert exc.verification_url is None
    assert str(exc).endswith("Verify.")


def test_the_three_account_states() -> None:
    assert type(_exc(403, "account_suspended", detail="x")) is AccountSuspendedError
    assert type(_exc(403, "account_pending_deletion", detail="x")) is AccountPendingDeletionError
    locked = _exc(423, "account_locked", detail="x")
    assert type(locked) is AccountLockedError
    assert locked.status_code == 423


PERMISSION_CODES = [
    (403, "insufficient_scope"),
    (403, "feature_gated"),
    (403, "api_key_not_allowed"),
    (403, "api_key_paused"),
    (403, "device_session_not_allowed"),
    (403, "not_your_work"),
    (409, "workspace_without_plan"),
    (402, "billing_frozen"),
    (403, "admin_required"),
    (403, "blocked_ip"),
    (403, "cross_site_request"),
]


@pytest.mark.parametrize(("status", "code"), PERMISSION_CODES)
def test_a_refusal_of_who_is_asking_is_a_permission_error(status: int, code: str) -> None:
    exc = _exc(status, code, detail="Not for you.", required_scopes=["a:read", 3, "b:read"])
    assert isinstance(exc, PermissionDeniedError)
    assert (exc.reason, exc.code, exc.status_code) == (code, code, status)
    assert exc.required_scopes == ["a:read", "b:read"]


def test_scopes_that_are_not_a_list_are_none() -> None:
    exc = _exc(403, "insufficient_scope", required_scopes="a:read")
    assert isinstance(exc, PermissionDeniedError)
    assert exc.required_scopes is None


# 409 ---------------------------------------------------------------------------


def test_idempotency_in_progress_is_the_retryable_api_error() -> None:
    exc = _exc(409, "idempotency_in_progress", detail="whatever")
    assert type(exc) is APIError
    assert (exc.status_code, exc.message, exc.code) == (
        409,
        IN_PROGRESS_TEXT,
        "idempotency_in_progress",
    )


def test_idempotency_mismatch_is_a_plain_api_error_with_the_platforms_sentence() -> None:
    exc = _exc(409, "idempotency_mismatch", detail="Different body.")
    assert type(exc) is APIError
    assert (exc.message, exc.code) == ("Different body.", "idempotency_mismatch")


@pytest.mark.parametrize(
    "code",
    ["job_not_cancellable", "job_not_restartable", "not_accepting_checkpoints", "retrain_live"],
)
def test_a_training_state_refusal(code: str) -> None:
    exc = _exc(409, code, detail="Not now.")
    assert isinstance(exc, TrainingStateError)
    assert (exc.reason, exc.message) == (code, "Not now.")


@pytest.mark.parametrize("code", ["invalid_transition", "operation_running", "endpoints_serving"])
def test_a_deployment_state_refusal(code: str) -> None:
    exc = _exc(409, code, detail="Not now.")
    assert isinstance(exc, DeploymentStateError)
    assert exc.reason == code


def test_a_moved_price_carries_the_rate_and_the_cost() -> None:
    exc = _exc(409, "price_changed", detail="Look again.", rate_id="r1", credits_per_hour=12)
    assert isinstance(exc, PriceChangedError)
    assert (exc.rate_id, exc.credits_per_hour, exc.status_code, exc.code) == (
        "r1",
        12,
        409,
        "price_changed",
    )


def test_a_teardown_in_progress() -> None:
    exc = _exc(409, "teardown_in_progress", detail="Walking.")
    assert type(exc) is TeardownInProgressError
    assert exc.code == "teardown_in_progress"


@pytest.mark.parametrize(
    "code",
    [
        "upload_not_pending",
        "upload_expired",
        "upload_incomplete",
        "upload_size_mismatch",
        "too_many_pending_uploads",
    ],
)
def test_an_upload_state_refusal(code: str) -> None:
    assert type(_exc(409, code, detail="Upload.")) is UploadError


def test_a_409_the_table_does_not_name_is_left_for_the_route() -> None:
    resp = _Resp(409, _problem(409, "conflict", detail="Taken."))
    with pytest.raises(DeploymentStateError) as caught:
        common.raise_for_deployment(resp, "d1")
    assert caught.value.reason == "conflict"


# 410, 413 ----------------------------------------------------------------------


def test_a_gone_checkpoint_is_not_found() -> None:
    resp = _Resp(410, _problem(410, "gone"))
    with pytest.raises(CheckpointNotFoundError):
        common.raise_for_checkpoint(resp, "c1")


def test_a_413_is_a_payload_too_large_error() -> None:
    exc = _exc(413, "payload_too_large", detail="Too big.", max_bytes=10)
    assert type(exc) is PayloadTooLargeError
    assert str(exc) == "Too big."


# 422 ---------------------------------------------------------------------------


def test_an_invalid_architecture_carries_its_parameter_errors() -> None:
    exc = _exc(
        422,
        "architecture_invalid",
        errors=[
            {"message": "padding bad", "node_id": "c1", "code": "range", "fix_hint": "use 1"},
            {"message": "no ids"},
            {"no_message": True},
            "not an object",
        ],
    )
    assert isinstance(exc, ArchitectureValidationError)
    assert [(e.message, e.node_id, e.type, e.severity) for e in exc.errors] == [
        ("padding bad", "c1", "parameter_error", "error"),
        ("no ids", None, "parameter_error", "error"),
    ]
    assert (exc.errors[0].code, exc.errors[0].fix_hint) == ("range", "use 1")


def test_an_architecture_error_without_a_list_is_empty() -> None:
    exc = _exc(422, "architecture_invalid", errors="nope")
    assert isinstance(exc, ArchitectureValidationError)
    assert exc.errors == []


@pytest.mark.parametrize("code", ["invalid_diagram", "unsupported_layer"])
def test_a_diagram_the_generator_refuses(code: str) -> None:
    assert type(_exc(422, code, detail="Bad.")) is CodegenValidationError


def test_a_generation_failure() -> None:
    assert type(_exc(422, "code_generation_failed", detail="Broke.")) is CodegenError


@pytest.mark.parametrize(
    "code", ["compute_not_selectable", "no_gpu_tier_fits", "model_not_deployable"]
)
def test_a_compute_choice_that_cannot_be_made(code: str) -> None:
    suggestion = {"kind": "choose", "class": "big", "gpu_count": 2, "extra": {"a": 1}}
    exc = _exc(
        422,
        code,
        detail="Too small.",
        reason_code="weights_do_not_fit",
        needed_bytes=10,
        have_bytes=4,
        suggestion=suggestion,
    )
    assert isinstance(exc, ComputeNotSelectableError)
    assert (exc.code, exc.reason_code, exc.needed_bytes, exc.have_bytes) == (
        code,
        "weights_do_not_fit",
        10,
        4,
    )
    assert exc.suggestion == suggestion
    assert exc.status_code == 422


def test_a_suggestion_is_passed_through_untouched() -> None:
    nested = {"kind": "micro_batch", "micro_batch": 2, "gradient_checkpointing": True}
    exc = _exc(422, "compute_not_selectable", suggestion=nested)
    assert isinstance(exc, ComputeNotSelectableError)
    assert exc.suggestion == nested
    none = _exc(422, "compute_not_selectable", suggestion=None, reason_code=3)
    assert isinstance(none, ComputeNotSelectableError)
    assert (none.suggestion, none.reason_code) == (None, None)


def test_an_unsupported_model_format_carries_the_conversion_hint() -> None:
    with_hint = _exc(
        422,
        "model_format_unsupported",
        detail="Not allowed.",
        family="pickle",
        convert_with="dagnam convert-to-safetensors",
    )
    assert type(with_hint) is UploadError
    assert "Not allowed." in str(with_hint)
    assert "dagnam convert-to-safetensors" in str(with_hint)
    assert str(_exc(422, "model_format_unsupported", detail="Not allowed.")) == "Not allowed."


@pytest.mark.parametrize("code", ["invalid_url", "url_rejected"])
def test_a_rejected_url(code: str) -> None:
    assert type(_exc(422, code, detail="No.")) is InvalidURLError


def test_validation_failed_is_read_by_the_route() -> None:
    resp = _Resp(422, _problem(422, "validation_failed", detail="name: required"))
    with pytest.raises(CodegenValidationError):
        common.raise_for_codegen(resp)
    with pytest.raises(UploadError):
        common.raise_for_upload(resp)
    with pytest.raises(DeploymentValidationError):
        common.raise_for_deployment(resp, "d1")


# 429, 5xx ----------------------------------------------------------------------

BUSY_CODES = [
    (429, "rate_limited"),
    (429, "too_many_event_streams"),
    (429, "too_many_streams"),
    (503, "unavailable"),
    (503, "busy"),
    (503, "hash_capacity"),
    (503, "model_not_ready"),
    (503, "model_warming"),
    (503, "scan_queue_full"),
    (503, "scan_unavailable"),
    (503, "billing_unavailable"),
]


@pytest.mark.parametrize(("status", "code"), BUSY_CODES)
def test_a_busy_answer_is_an_api_error_with_the_wait(status: int, code: str) -> None:
    resp = _Resp(status, _problem(status, code, detail="Wait."), {"Retry-After": "7"})
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(resp)
    exc = caught.value
    assert type(exc) is APIError
    assert (exc.status_code, exc.code, exc.retry_after_header) == (status, code, "7")


def test_a_server_error_message_carries_the_request_id_and_no_body_text() -> None:
    body = _problem(500, "internal_error", request_id="req_9", detail="select * from secrets")
    body["extra"] = "stack trace"
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(500, body))
    assert caught.value.message == "A title (request req_9)"
    assert caught.value.request_id == "req_9"
    assert "secrets" not in str(caught.value)
    assert "stack trace" not in str(caught.value)


def test_a_server_error_without_a_document_is_named_by_its_status() -> None:
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(502, "<html>bad gateway</html>"))
    assert caught.value.message == "HTTP 502"
    assert caught.value.code is None


def test_the_request_id_prefers_the_body() -> None:
    body = _problem(500, "internal_error", request_id="from-body")
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(500, body, {"X-Request-Id": "from-header"}))
    assert caught.value.request_id == "from-body"
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(
            _Resp(500, _problem(500, "internal_error"), {"X-Request-Id": "from-header"})
        )
    assert caught.value.request_id == "from-header"


# the sentence, the cap, the old shapes -----------------------------------------


def test_the_message_is_detail_then_title() -> None:
    assert common_raise.problem_message({"detail": "D", "message": "M", "title": "T"}) == "D"
    assert common_raise.problem_message({"message": "M", "title": "T"}) == "M"
    assert common_raise.problem_message({"title": "T"}) == "T"
    assert common_raise.problem_message({"detail": 3}) is None
    resp = _Resp(422, _problem(422, "other_code", title="Unprocessable"))
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(resp)
    assert caught.value.message == "Unprocessable"


def test_a_body_over_the_cap_is_not_parsed() -> None:
    assert common_raise.decode_problem("x" * (common_raise.MAX_PROBLEM_BODY + 1)) is None
    big = json.dumps(_problem(402, "insufficient_credits", pad="x" * common_raise.MAX_PROBLEM_BODY))
    assert common_raise.decode_problem(big) is None
    with pytest.raises(QuotaExceededError) as caught:
        common.raise_for_generic(_Resp(402, big))
    assert type(caught.value) is QuotaExceededError
    assert common_raise.decode_problem('{"code": "x"}') == {"code": "x"}
    assert common_raise.decode_problem("[1]") is None
    assert common_raise.decode_problem("nope") is None


def test_a_v1_shaped_error_body_is_no_longer_understood() -> None:
    old_email = {"detail": {"error": "email_not_verified", "message": "Verify."}}
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(403, old_email))
    assert type(caught.value) is APIError
    old_scope = {"error": "insufficient_scope", "message": "Scope."}
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(403, old_scope))
    assert type(caught.value) is APIError
    old_state = {"error": "not_paused", "message": "Nope."}
    with pytest.raises(APIError):
        common.raise_for_generic(_Resp(409, old_state))


# what _request attaches --------------------------------------------------------


def test_request_gives_a_mapped_error_the_code_and_the_request_id(requests_mock) -> None:
    body = _problem(422, "validation_failed", detail="name: required")
    requests_mock.post(
        URL,
        status_code=422,
        json=body,
        headers={"Content-Type": PROBLEM, "X-Request-Id": "req_h"},
    )
    client = BaseDagnamClient("https://api.test", "k")
    with pytest.raises(APIError) as caught:
        client._request("POST", "/v2/things/t1", raise_for=common.raise_for_generic)
    assert (caught.value.code, caught.value.request_id) == ("validation_failed", "req_h")
    assert requests_mock.called


def test_request_leaves_what_the_mapper_already_set(requests_mock) -> None:
    requests_mock.get(
        URL,
        status_code=503,
        json=_problem(503, "busy", request_id="r"),
        headers={"Content-Type": PROBLEM},
    )
    client = BaseDagnamClient("https://api.test", "k")
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    with pytest.raises(APIError) as caught:
        client._request("GET", "/v2/things/t1", raise_for=common.raise_for_generic)
    assert (caught.value.code, caught.value.request_id) == ("busy", "r")


def test_request_does_not_read_an_older_route_body(requests_mock) -> None:
    requests_mock.get(
        "https://api.test/api/v1/things",
        status_code=422,
        json={"code": "looks_like_a_code"},
    )
    client = BaseDagnamClient("https://api.test", "k")
    with pytest.raises(APIError) as caught:
        client._request("GET", "/api/v1/things", raise_for=common.raise_for_generic)
    assert caught.value.code is None


@pytest.mark.anyio
async def test_async_request_gives_a_mapped_error_the_code_and_the_request_id() -> None:
    import respx

    body = _problem(422, "validation_failed", detail="name: required")
    base = BaseAsyncDagnamClient("https://api.test", "k")
    try:
        with respx.mock(base_url="https://api.test") as router:
            route = router.get("/v2/things/t1").mock(
                return_value=httpx.Response(
                    422, json=body, headers={"Content-Type": PROBLEM, "X-Request-Id": "req_h"}
                )
            )
            with pytest.raises(APIError) as caught:
                await base._request("GET", "/v2/things/t1", raise_for=common.raise_for_generic)
            assert route.called
        assert (caught.value.code, caught.value.request_id) == ("validation_failed", "req_h")
    finally:
        await base._client.aclose()


def test_a_real_requests_response_is_read_the_same(requests_mock) -> None:
    requests_mock.get(
        URL,
        status_code=402,
        json=_problem(402, "limit_exceeded", message="Full.", limit=2),
        headers={"Content-Type": PROBLEM},
    )
    resp = requests.get(URL, timeout=5)
    with pytest.raises(QuotaExceededError) as caught:
        common.raise_for_generic(resp)
    assert caught.value.limit == 2
