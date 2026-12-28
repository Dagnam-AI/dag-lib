"""Read an API v2 problem document into the SDK's exceptions.

The platform answers every error with one body, ``{type, title, status, code, detail?,
request_id?, ...members}``, and the ``code`` is what a client matches on. This module is the one
table every route follows: a pure function of the decoded body, so it imports nothing that decodes
a response. What it does not raise (a missing object, a validation failure whose class depends on
the route) it leaves to the route's own mapper.
"""

from __future__ import annotations

import json
from urllib.parse import urlparse

from dagnam_contracts import ParamError

from dagnam._core._resume import IN_PROGRESS_TEXT
from dagnam._core.exceptions import (
    AccountLockedError,
    AccountPendingDeletionError,
    AccountSuspendedError,
    APIError,
    ArchitectureValidationError,
    AuthError,
    CodegenError,
    CodegenValidationError,
    DeploymentStateError,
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
from dagnam._core.exceptions_platform import (
    ComputeNotSelectableError,
    LicenseAcceptanceRequiredError,
    PriceChangedError,
    RolesChangedError,
)
from dagnam._types import JsonObject

MAX_PROBLEM_BODY = 64 * 1024
"""Most characters of a problem body that are read; a longer body is not parsed at all."""

_PERMISSION_CODES = frozenset(
    {
        "insufficient_scope",
        "feature_gated",
        "api_key_not_allowed",
        "api_key_paused",
        "device_session_not_allowed",
        "not_your_work",
        "workspace_without_plan",
        "billing_frozen",
        "admin_required",
        "blocked_ip",
        "cross_site_request",
    }
)
_QUOTA_CODES = frozenset({"limit_exceeded", "deployment_limit_reached", "spend_cap_reached"})
_TRAINING_STATE_CODES = frozenset(
    {"job_not_cancellable", "job_not_restartable", "not_accepting_checkpoints", "retrain_live"}
)
_DEPLOYMENT_STATE_CODES = frozenset(
    {"invalid_transition", "operation_running", "endpoints_serving"}
)
_UPLOAD_CODES = frozenset(
    {
        "upload_not_pending",
        "upload_expired",
        "upload_incomplete",
        "upload_size_mismatch",
        "too_many_pending_uploads",
    }
)
_COMPUTE_CODES = frozenset({"compute_not_selectable", "no_gpu_tier_fits", "model_not_deployable"})
_CODEGEN_VALIDATION_CODES = frozenset({"invalid_diagram", "unsupported_layer"})
_INVALID_URL_CODES = frozenset({"invalid_url", "url_rejected"})
_AUTH_TEXT = "Authentication failed: invalid or expired API key"


def _text(source: JsonObject, key: str) -> str | None:
    value = source.get(key)
    return value if isinstance(value, str) and value else None


def _whole(source: JsonObject, key: str) -> int | None:
    value = source.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def problem_message(source: JsonObject) -> str | None:
    """The sentence of a problem: its ``detail``, then a ``message`` member, then its ``title``."""
    return _text(source, "detail") or _text(source, "message") or _text(source, "title")


def problem_request_id(source: JsonObject | None, header: str | None) -> str | None:
    """The id to quote to support: the body's, else the ``X-Request-Id`` header's."""
    body = _text(source, "request_id") if source is not None else None
    return body or header or None


def safe_verification_url(source: JsonObject | None) -> str | None:
    """The server-supplied verification link, but only when it is safe to echo.

    The message built around this URL tells the user to go there, and the API base URL is
    caller-configurable (``DAGNAM_API_URL``), so a hostile or misconfigured host could otherwise
    have the SDK present a ``javascript:`` URL or a plaintext phishing origin as authoritative.
    Only an absolute ``https`` URL is surfaced; anything else is dropped.
    """
    return safe_https_url(source, "verification_url") if source is not None else None


def safe_https_url(source: JsonObject, key: str) -> str | None:
    """``source[key]`` when it is a link that is safe to print, else None."""
    url = _text(source, key)
    # ``urlparse`` drops newlines and tabs before judging, so they are refused first.
    if url is None or not url.isprintable() or " " in url:
        return None
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    if parsed.scheme.lower() != "https" or not parsed.netloc or "@" in parsed.netloc:
        return None
    return url


def required_scopes(source: JsonObject) -> list[str] | None:
    """The ``required_scopes`` an ``insufficient_scope`` answer names, or None."""
    scopes = source.get("required_scopes")
    if not isinstance(scopes, list):
        return None
    return [scope for scope in scopes if isinstance(scope, str)]


def _param_errors(source: JsonObject) -> list[ParamError]:
    found = source.get("errors")
    entries = found if isinstance(found, list) else []
    return [
        ParamError(
            type=_text(entry, "type") or "parameter_error",
            message=message,
            node_id=_text(entry, "node_id"),
            severity=_text(entry, "severity") or "error",
            code=_text(entry, "code"),
            field=_text(entry, "field"),
            expected=_text(entry, "expected"),
            got=_text(entry, "got"),
            fix_hint=_text(entry, "fix_hint"),
        )
        for entry in entries
        if isinstance(entry, dict) and (message := _text(entry, "message"))
    ]


def _suggestion(source: JsonObject) -> JsonObject | None:
    suggestion = source.get("suggestion")
    return suggestion if isinstance(suggestion, dict) else None


def _hinted(source: JsonObject, text: str) -> str:
    hints = source.get("remediation_hints")
    if isinstance(hints, list) and hints:
        return f"{text} ({'; '.join(str(hint) for hint in hints)})"
    return text


def _quota(source: JsonObject, text: str) -> QuotaExceededError:
    refusal = QuotaExceededError(
        _hinted(source, text),
        limit=_whole(source, "limit"),
        required_plan=_text(source, "required_plan"),
    )
    refusal.opens_with_purchase = source.get("opens_with_purchase") is True
    return refusal


def _denied(status: int, code: str, source: JsonObject, text: str) -> PermissionDeniedError:
    opens = source.get("opens_with_purchase") is True
    refusal = PermissionDeniedError(
        _hinted(source, text) if opens else text,
        reason=code,
        required_scopes=required_scopes(source),
        status_code=status,
    )
    refusal.opens_with_purchase = opens
    return refusal


def _credits(source: JsonObject, text: str) -> Exception:
    required = _whole(source, "required")
    steps = source.get("next_steps")
    return InsufficientCreditsError(
        text,
        required_credits=required,
        available_credits=_whole(source, "balance"),
        next_steps=tuple(s for s in steps if isinstance(s, str)) if isinstance(steps, list) else (),
        promo_credits_cpu_only=source.get("promo_credits_cpu_only") is True,
    )


def _license_owed(source: JsonObject, text: str) -> Exception:
    name = _text(source, "licence")
    url = safe_https_url(source, "terms_url")
    said = [text.rstrip(".") + "."]
    if name:
        said.append(f"License: {name}.")
    if url:
        said.append(f"Terms: {url}")
    return LicenseAcceptanceRequiredError(
        " ".join(said),
        model_id=_text(source, "model_id"),
        license=name,
        terms_url=url,
        terms_sha256=_text(source, "terms_sha256") or "",
        catalog_entry_id=_text(source, "catalog_entry_id"),
        version_id=_text(source, "version_id"),
        base_model_id=_text(source, "base_model_id"),
        inherited=source.get("inherited") is True,
    )


def _by_code(
    status: int, code: str, source: JsonObject, text: str, rid: str | None
) -> Exception | None:
    """The exception a ``code`` names, or None when the code is the route mapper's to read."""
    if code == "licence_acceptance_required":
        return _license_owed(source, text)
    if code == "insufficient_credits":
        return _credits(source, text)
    if code in _QUOTA_CODES:
        return _quota(source, text)
    if code == "email_not_verified":
        url = safe_verification_url(source)
        sentence = f"{text} Verify your email at {url}, then retry." if url else text
        return EmailNotVerifiedError(sentence, verification_url=url)
    if code == "account_pending_deletion":
        return AccountPendingDeletionError(text)
    if code == "account_suspended":
        return AccountSuspendedError(text)
    if code == "account_locked":
        return AccountLockedError(text)
    if code in _PERMISSION_CODES:
        return _denied(status, code, source, text)
    if code == "idempotency_in_progress":
        return APIError(409, IN_PROGRESS_TEXT, code=code, request_id=rid)
    if code == "idempotency_mismatch":
        return APIError(409, text, code=code, request_id=rid)
    if code in _TRAINING_STATE_CODES:
        return TrainingStateError(text, reason=code)
    if code in _DEPLOYMENT_STATE_CODES:
        return DeploymentStateError(text, reason=code)
    if code == "price_changed":
        return PriceChangedError(
            text,
            rate_id=_text(source, "rate_id"),
            credits_per_hour=_whole(source, "credits_per_hour"),
            offer=_text(source, "offer"),
            tokens_in=_whole(source, "tokens_in"),
            tokens_out=_whole(source, "tokens_out"),
            wake_fee_credits_max=_whole(source, "wake_fee_credits_max"),
            request_id=rid,
        )
    if code == "roles_changed":
        current = source.get("current")
        return RolesChangedError(
            text, current=current if isinstance(current, dict) else {}, request_id=rid
        )
    if code == "answer_too_large":  # a 413 about the model's answer, not an upload or a plan
        return APIError(status, text, code=code, request_id=rid)
    if code == "teardown_in_progress":
        return TeardownInProgressError(409, text, code=code, request_id=rid)
    if code == "version_in_use":
        why = _text(source, "reason")
        text = f"{text} (reason: {why})" if why else text
        return APIError(409, text, code=code, request_id=rid)
    if code in _UPLOAD_CODES:
        return UploadError(text)
    if code == "architecture_invalid":
        return ArchitectureValidationError(_param_errors(source))
    if code in _CODEGEN_VALIDATION_CODES:
        return CodegenValidationError(text)
    if code == "code_generation_failed":
        return CodegenError(text)
    if code in _COMPUTE_CODES:
        return ComputeNotSelectableError(
            text,
            code=code,
            reason_code=_text(source, "reason_code"),
            needed_bytes=_whole(source, "needed_bytes"),
            have_bytes=_whole(source, "have_bytes"),
            suggestion=_suggestion(source),
            request_id=rid,
        )
    if code == "model_format_unsupported":
        hint = _text(source, "convert_with")
        return UploadError(f"{text} Convert it with: {hint}" if hint else text)
    if code in _INVALID_URL_CODES:
        return InvalidURLError(text)
    return None


def _by_status(
    status: int, code: str | None, source: JsonObject, text: str, rid: str | None, wait: str | None
) -> Exception | None:
    if status == 401:
        return AuthError(_AUTH_TEXT)
    if status == 402:
        return _quota(source, text)
    if status == 413:
        return PayloadTooLargeError(text)
    if status >= 500:
        title = _text(source, "title") or f"HTTP {status}"
        sentence = f"{title} (request {rid})" if rid else title
        return APIError(status, sentence, retry_after_header=wait, code=code, request_id=rid)
    if status == 429:
        return APIError(status, text, retry_after_header=wait, code=code, request_id=rid)
    return None


def raise_problem(
    status: int,
    source: JsonObject | None,
    *,
    retry_after: str | None = None,
    header_request_id: str | None = None,
) -> None:
    """Raise the exception a problem document names, or return when the route's mapper decides.

    ``source`` is the decoded body (``None`` when it was not a JSON object); ``retry_after`` and
    ``header_request_id`` are the response's ``Retry-After`` and ``X-Request-Id`` headers.
    """
    body = source if source is not None else {}
    code = _text(body, "code")
    rid = problem_request_id(source, header_request_id)
    text = problem_message(body) or f"HTTP {status}"
    found = _by_code(status, code, body, text, rid) if code is not None else None
    found = found or _by_status(status, code, body, text, rid, retry_after)
    if found is not None:
        if isinstance(found, APIError) and found.request_id is None:
            found.request_id = rid
        raise found


def decode_problem(text: str) -> JsonObject | None:
    """A problem body as an object, or None for a body that is too long or is not one."""
    if len(text) > MAX_PROBLEM_BODY:
        return None
    try:
        data = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return None
    return data if isinstance(data, dict) else None
