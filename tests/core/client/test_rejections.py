"""Coverage for ``dagnam._core.client.rejections``: the error bodies any route can return.

Most cases go through the ``raise_for_*`` mappers, which all run
``check_common`` first, so each rejection is proven typed on every mapper.
"""

from __future__ import annotations

import json
from typing import ClassVar

import pytest
from tests.core.client.problem_stubs import exc as _problem_exc
from tests.core.client.rejection_stubs import (
    Resp as _Resp,
    account_body as _account_body,
    email_body as _email_body,
    resp as _resp,
)

from dagnam._core.client import common, rejections
from dagnam._core.exceptions import (
    AccountSuspendedError,
    APIError,
    EmailNotVerifiedError,
    PermissionDeniedError,
    QuotaExceededError,
)


def test_entitlement_402_raises_quota_with_actionable_message() -> None:
    """A backend plan-limit rejection (402) maps to QuotaExceededError carrying the
    rejection message + remediation hints, across every raise_for_* entry point."""
    body = json.dumps(
        {
            "error": "limit_exceeded",
            "limit_key": "projects.count",
            "message": "You have reached the Pro plan limit for projects.count.",
            "remediation_hints": ["Upgrade your plan", "Delete unused projects"],
        }
    )
    for raiser in (
        common.raise_for_generic,
        common.raise_for_project,
        common.raise_for_codegen,
        common.raise_for_hub,
        common.raise_for_upload,
    ):
        with pytest.raises(QuotaExceededError) as excinfo:
            raiser(_resp(402, text=body, content_type="application/json"))
        message = str(excinfo.value)
        assert "Pro plan limit for projects.count" in message
        assert "Upgrade your plan" in message


def test_entitlement_402_falls_back_to_default_on_non_json_body() -> None:
    with pytest.raises(QuotaExceededError) as excinfo:
        common.raise_for_generic(_resp(402, text=""))
    assert "Plan limit reached" in str(excinfo.value)


def test_entitlement_402_message_without_hints() -> None:
    body = json.dumps({"message": "Limit reached", "remediation_hints": []})
    with pytest.raises(QuotaExceededError) as excinfo:
        common.raise_for_generic(_resp(402, text=body, content_type="application/json"))
    assert str(excinfo.value) == "Limit reached"


def test_entitlement_402_plain_text_body_is_the_message() -> None:
    with pytest.raises(QuotaExceededError) as excinfo:
        common.raise_for_generic(_resp(402, text="Out of credits for this month.\n"))
    assert str(excinfo.value) == "Out of credits for this month."


def test_entitlement_402_plain_text_body_is_capped() -> None:
    with pytest.raises(QuotaExceededError) as excinfo:
        common.raise_for_generic(_resp(402, text="x" * 5000))
    assert len(str(excinfo.value)) == rejections.MAX_ERROR_BODY


def test_entitlement_402_unread_streaming_body_is_not_drained() -> None:
    class _StreamingResp:
        _content = False
        status_code = 402
        content = b""
        headers: ClassVar[dict[str, str]] = {"Content-Type": "text/plain"}
        text_reads = 0

        @property
        def text(self) -> str:
            type(self).text_reads += 1
            return "Out of credits."

    with pytest.raises(QuotaExceededError, match="Plan limit reached"):
        rejections.check_common(_StreamingResp())  # pyright: ignore[reportArgumentType]
    assert _StreamingResp.text_reads == 0


def test_entitlement_402_unreadable_body_falls_back() -> None:
    class _NoText:
        _content = b"x"
        status_code = 402

        @property
        def text(self) -> str:
            raise RuntimeError("boom")

    with pytest.raises(QuotaExceededError, match="Plan limit reached"):
        rejections.check_common(_NoText())  # pyright: ignore[reportArgumentType]


def test_entitlement_402_non_dict_json_falls_back() -> None:
    with pytest.raises(QuotaExceededError) as excinfo:
        common.raise_for_generic(_resp(402, text="[1, 2, 3]", content_type="application/json"))
    assert "Plan limit reached" in str(excinfo.value)


# email-not-verified marker mapping ----------------------------------------


def test_email_not_verified_on_training_dispatch_via_generic():
    with pytest.raises(EmailNotVerifiedError) as ei:
        common.raise_for_generic(_resp(403, text=_email_body(), content_type="application/json"))
    assert ei.value.verification_url == "https://app.dagnam.ai/verify"
    assert "app.dagnam.ai/verify" in str(ei.value)


def test_email_not_verified_on_deployment_dispatch():
    with pytest.raises(EmailNotVerifiedError):
        common.raise_for_deployment(
            _resp(403, text=_email_body(), content_type="application/json"), "dep-1"
        )


def test_email_not_verified_on_upload_dispatch():
    with pytest.raises(EmailNotVerifiedError):
        common.raise_for_upload(_resp(403, text=_email_body(), content_type="application/json"))


def test_email_not_verified_top_level_error_key_without_detail_wrapper():
    body = json.dumps({"error": "email_not_verified", "message": "nope"})
    with pytest.raises(EmailNotVerifiedError) as ei:
        common.raise_for_generic(_resp(403, text=body, content_type="application/json"))
    assert ei.value.verification_url is None  # no url in body


def test_email_not_verified_without_url_message_only():
    with pytest.raises(EmailNotVerifiedError) as ei:
        common.raise_for_generic(
            _resp(403, text=_email_body(url=None), content_type="application/json")
        )
    assert ei.value.verification_url is None
    assert "Email not verified." in str(ei.value)


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(document.cookie)",
        "http://phishing.example/verify",
        "https://",
        "https://[unclosed",
        "/verify",
    ],
)
def test_unsafe_verification_url_is_dropped_not_echoed(url: str) -> None:
    """Only an absolute https URL is echoed as a "go here" instruction.

    The API base URL is caller-configurable, so a hostile or misconfigured host
    could otherwise have the SDK present a ``javascript:`` URL or a plaintext
    phishing origin as authoritative.
    """
    with pytest.raises(EmailNotVerifiedError) as ei:
        common.raise_for_generic(
            _resp(403, text=_email_body(url=url), content_type="application/json")
        )
    assert ei.value.verification_url is None
    assert url not in str(ei.value)
    assert "Email not verified." in str(ei.value)


def test_plain_403_without_marker_is_not_email_error():
    # A 403 that is not the email-verification gate falls through to APIError
    # (raise_for_generic has no dedicated 403 branch).
    with pytest.raises(APIError) as ei:
        common.raise_for_generic(_resp(403, text="Forbidden"))
    assert not isinstance(ei.value, EmailNotVerifiedError)
    assert ei.value.status_code == 403


def test_403_with_non_email_marker_is_not_email_error():
    body = json.dumps({"detail": {"error": "something_else"}})
    with pytest.raises(APIError):
        common.raise_for_generic(_resp(403, text=body, content_type="application/json"))


# account-status + blocked-IP marker mapping ------------------------------------


def _marker(resp: _Resp) -> str | None:
    return rejections.error_marker(rejections._error_detail_source(resp))


def test_error_code_reads_top_level_error():
    assert _marker(_resp(400, text='{"error":"invalid_url"}', content_type="application/json")) == (
        "invalid_url"
    )


def test_error_code_reads_detail_wrapped_error():
    assert (
        _marker(
            _resp(400, text='{"detail":{"error":"invalid_url"}}', content_type="application/json")
        )
        == "invalid_url"
    )


def test_error_code_none_when_error_not_string():
    assert _marker(_resp(400, text='{"error":123}', content_type="application/json")) is None


def test_error_code_none_on_unparseable_body():
    assert _marker(_resp(400, text="not json", content_type="text/plain")) is None


def test_response_payload_none_on_non_dict_json():
    assert (
        rejections._response_payload(_resp(400, text="[1,2,3]", content_type="application/json"))
        is None
    )


def test_response_payload_none_when_text_raises():
    class _NoText:
        status_code = 400

        @property
        def text(self) -> str:
            raise RuntimeError("boom")

    assert rejections._response_payload(_NoText()) is None  # pyright: ignore[reportArgumentType]


def test_response_payload_never_drains_an_unread_streaming_body():
    """A response opened with ``stream=True`` must not be materialized here.

    ``requests`` marks an unread streaming body with ``_content is False``;
    touching ``.text`` then drains the WHOLE body synchronously with no size
    cap (a hang or OOM on a large error response), which is exactly what
    ``safe_response_text`` already refuses to do.
    """

    class _StreamingResp:
        _content = False
        status_code = 403
        content = b""

        def __init__(self) -> None:
            self.headers = {"Content-Type": "application/json"}
            self.text_reads = 0

        @property
        def text(self) -> str:
            self.text_reads += 1
            return _account_body("account_suspended")

    resp = _StreamingResp()
    assert rejections._response_payload(resp) is None  # pyright: ignore[reportArgumentType]
    assert resp.text_reads == 0
    # Consequence of the guard: a marker is not recovered from an undrained
    # streaming body, so the mapper falls back to a plain APIError rather than
    # blocking on an unbounded read.
    with pytest.raises(APIError) as ei:
        common.raise_for_deployment(resp, "dep-1")  # pyright: ignore[reportArgumentType]
    assert not isinstance(ei.value, AccountSuspendedError)


def test_response_payload_caps_the_parsed_body_length():
    # A marker never appears past the cap; a huge body is truncated (and then
    # fails to parse) instead of being handed whole to json.loads.
    padding = " " * 4000
    body = "{" + padding + '"error":"email_not_verified"}'
    assert (
        rejections._response_payload(_resp(403, text=body, content_type="application/json")) is None
    )


def test_check_email_verification_no_op_on_non_403():
    # non-403 returns without raising even if the marker is present
    resp = _resp(200, text=_email_body(), content_type="application/json")
    rejections._check_email_verification(resp, rejections._error_detail_source(resp))


# credits, plan gates, scope and account state (the auth status convention) ------


# refusals that one credit purchase would lift ----------------------------------

_HINT = "Made-up hint: buy once."


@pytest.mark.parametrize(("status", "code"), [(402, "limit_exceeded"), (403, "feature_gated")])
def test_a_gated_refusal_carries_the_purchase_flag(status: int, code: str) -> None:
    refused = _problem_exc(
        status, code, message="Closed.", remediation_hints=[_HINT], opens_with_purchase=True
    )
    assert isinstance(refused, (QuotaExceededError, PermissionDeniedError))
    assert refused.opens_with_purchase is True
    assert str(refused).endswith(f"Closed. ({_HINT})")


@pytest.mark.parametrize(("status", "code"), [(402, "limit_exceeded"), (403, "feature_gated")])
@pytest.mark.parametrize("sent", [{}, {"opens_with_purchase": "yes"}])
def test_an_older_server_without_the_field_reads_false(
    status: int, code: str, sent: dict[str, str]
) -> None:
    refused = _problem_exc(status, code, message="Closed.", **sent)
    assert isinstance(refused, (QuotaExceededError, PermissionDeniedError))
    assert refused.opens_with_purchase is False
    assert str(refused).endswith("Closed.")


@pytest.mark.parametrize("sent", [{}, {"opens_with_purchase": False}])
def test_a_plan_gate_a_purchase_does_not_lift_keeps_its_message(sent: dict[str, bool]) -> None:
    refused = _problem_exc(
        403, "feature_gated", message="Closed.", remediation_hints=[_HINT], **sent
    )
    assert isinstance(refused, PermissionDeniedError)
    assert refused.opens_with_purchase is False
    assert refused.message == "Closed."
