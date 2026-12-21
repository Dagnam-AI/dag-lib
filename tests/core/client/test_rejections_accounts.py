"""Account-state rejections (suspended, locked, blocked, unverified) on every mapper."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from tests.core.client.rejection_stubs import (
    EVERY_MAPPER as _EVERY_MAPPER,
    Resp as _Resp,
    account_body as _account_body,
    email_body as _email_body,
    resp as _resp,
)

from dagnam._core.client import common, rejections
from dagnam._core.exceptions import (
    AccountLockedError,
    AccountSuspendedError,
    APIError,
    AuthError,
    EmailNotVerifiedError,
)


def test_account_suspended_on_training_dispatch_via_generic():
    with pytest.raises(AccountSuspendedError) as ei:
        common.raise_for_generic(
            _resp(
                403,
                text=_account_body("account_suspended", "Account suspended."),
                content_type="application/json",
            )
        )
    assert "Account suspended." in str(ei.value)


def test_account_suspended_on_deployment_dispatch():
    with pytest.raises(AccountSuspendedError):
        common.raise_for_deployment(
            _resp(403, text=_account_body("account_suspended"), content_type="application/json"),
            "dep-1",
        )


def test_account_suspended_on_upload_dispatch():
    with pytest.raises(AccountSuspendedError):
        common.raise_for_upload(
            _resp(403, text=_account_body("account_suspended"), content_type="application/json")
        )


def test_account_locked_on_training_dispatch_via_generic():
    with pytest.raises(AccountLockedError) as ei:
        common.raise_for_generic(
            _resp(
                423,
                text=_account_body("account_locked", "Too many failed attempts."),
                content_type="application/json",
            )
        )
    assert "Too many failed attempts." in str(ei.value)


def test_account_locked_status_is_distinct_from_suspended():
    # A 403 carrying the "account_locked" marker (wrong status for that marker)
    # must NOT raise AccountLockedError — the two are keyed on status AND marker.
    with pytest.raises(APIError) as ei:
        common.raise_for_generic(
            _resp(403, text=_account_body("account_locked"), content_type="application/json")
        )
    assert not isinstance(ei.value, (AccountLockedError, AccountSuspendedError))


def test_blocked_ip_raises_existing_auth_error_not_a_new_type():
    # Deliberate: no dedicated exception class for a blocked IP (see `_check_account_status`).
    with pytest.raises(AuthError) as ei:
        common.raise_for_upload(
            _resp(
                403,
                text=_account_body("blocked_ip", "Request blocked."),
                content_type="application/json",
            )
        )
    assert not isinstance(ei.value, (AccountSuspendedError, AccountLockedError))
    assert "Request blocked." in str(ei.value)


@pytest.mark.parametrize("raiser", _EVERY_MAPPER)
def test_account_suspended_is_typed_on_every_mapper(raiser: Callable[[_Resp], None]) -> None:
    # The suspended-account 403 comes from the shared auth dependency, so it can
    # arrive on ANY route: every mapper must surface the same typed error.
    with pytest.raises(AccountSuspendedError):
        raiser(_resp(403, text=_account_body("account_suspended"), content_type="application/json"))


@pytest.mark.parametrize("raiser", _EVERY_MAPPER)
def test_account_locked_is_typed_on_every_mapper(raiser: Callable[[_Resp], None]) -> None:
    with pytest.raises(AccountLockedError):
        raiser(_resp(423, text=_account_body("account_locked"), content_type="application/json"))


@pytest.mark.parametrize("raiser", _EVERY_MAPPER)
def test_blocked_ip_is_typed_on_every_mapper(raiser: Callable[[_Resp], None]) -> None:
    # The IP blocklist middleware runs on every route, not just dispatch ones.
    with pytest.raises(AuthError):
        raiser(_resp(403, text=_account_body("blocked_ip"), content_type="application/json"))


@pytest.mark.parametrize("raiser", _EVERY_MAPPER)
def test_email_not_verified_is_typed_on_every_mapper(raiser: Callable[[_Resp], None]) -> None:
    with pytest.raises(EmailNotVerifiedError):
        raiser(_resp(403, text=_email_body(), content_type="application/json"))


def test_account_suspended_on_hub_carries_status_code() -> None:
    with pytest.raises(AccountSuspendedError) as ei:
        common.raise_for_hub(
            _resp(
                403,
                text=_account_body("account_suspended", "Account suspended."),
                content_type="application/json",
            ),
            model_id="model-1",
        )
    assert isinstance(ei.value, APIError)
    assert ei.value.status_code == 403


def test_plain_403_without_account_marker_is_unaffected():
    with pytest.raises(APIError) as ei:
        common.raise_for_generic(_resp(403, text="Forbidden"))
    assert not isinstance(ei.value, (AccountSuspendedError, AccountLockedError))


def test_check_account_status_no_op_on_ok_status():
    resp = _resp(200, text=_account_body("account_suspended"), content_type="application/json")
    rejections._check_account_status(resp, rejections._error_detail_source(resp))


# marker-helper branch coverage ------------------------------------------------
