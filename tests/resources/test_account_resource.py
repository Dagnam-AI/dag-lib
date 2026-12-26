"""Unit tests for dagnam.account (entitlements / usage)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from dagnam import account
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import PermissionDeniedError


def test_entitlements_delegates() -> None:
    snap = {"plan": {"code": "pro"}, "limits": []}
    c = MagicMock(spec=DagnamClient, get_entitlements=MagicMock(return_value=snap))
    assert account.entitlements(client=c) == snap
    c.get_entitlements.assert_called_once_with()


def test_storage_quota_delegates() -> None:
    quota = {"used_bytes": 1, "limit_bytes": 100}
    c = MagicMock(spec=DagnamClient, get_storage_quota=MagicMock(return_value=quota))
    assert account.storage_quota(client=c) == quota
    c.get_storage_quota.assert_called_once_with()


def test_api_key_usage_stringifies_id() -> None:
    usage = {"usage_count": 7}
    c = MagicMock(spec=DagnamClient, get_api_key_usage=MagicMock(return_value=usage))
    assert account.api_key_usage("key_1", client=c) == usage
    c.get_api_key_usage.assert_called_once_with("key_1")


@pytest.mark.parametrize("name", ["create_api_key", "list_api_keys", "revoke_api_key"])
def test_key_management_functions_are_gone(name: str) -> None:
    assert not hasattr(account, name)
    assert name not in account.__all__
    assert "api_key_usage" in account.__all__


SESSION_ONLY_FUNCTIONS = [
    "change_password",
    "delete_account",
    "disable_two_factor",
    "download_export",
    "enable_two_factor",
    "export_data",
    "get_profile",
    "get_settings",
    "list_sessions",
    "notification_preferences",
    "reset_settings",
    "revoke_all_sessions",
    "revoke_session",
    "two_factor_enabled",
    "update_notification_preferences",
    "update_profile",
    "update_settings",
    "upload_profile_photo",
    "verify_two_factor",
]


@pytest.mark.parametrize("name", SESSION_ONLY_FUNCTIONS)
def test_session_only_functions_are_gone(name: str) -> None:
    assert not hasattr(account, name)
    assert name not in account.__all__


def test_key_accepting_functions_stay() -> None:
    kept = {"api_key_usage", "entitlements", "get_public_profile", "register", "storage_quota"}
    assert set(account.__all__) == kept | {
        "identity",
        "credits",
        "credit_history",
        "usage",
        "workspaces",
        "plans",
    }


def test_identity_and_usage() -> None:
    c = MagicMock(spec=DagnamClient)
    c.api_key = "dat_example"
    c.get_me.return_value = {"email": "user@example.org"}
    c.get_entitlements.return_value = {"plan": {"display_name": "Example"}}
    c.list_workspaces.return_value = {"items": [{"kind": "personal", "name": "Research"}]}
    assert account.identity(client=c) == {
        "email": "user@example.org",
        "credential": "session",
        "workspace": "Research",
        "plan": "Example",
    }
    assert account.workspaces(client=c) == c.list_workspaces.return_value
    assert account.credits(client=c) == c.get_credits.return_value
    assert account.credit_history(client=c) == c.get_credit_history.return_value
    assert account.usage("a", "b", "meter", client=c) == c.get_usage.return_value
    assert account.plans(client=c) == c.list_plans.return_value


def test_identity_only_tolerates_key_specific_refusal() -> None:
    c = MagicMock(spec=DagnamClient)
    c.api_key = "example"
    c.get_me.side_effect = PermissionDeniedError("Not allowed", reason="api_key_not_allowed")
    c.get_entitlements.return_value = {"plan": {"display_name": "Example"}}
    c.list_workspaces.return_value = {"items": [{"name": "Research"}]}
    assert account.identity(client=c) == {
        "email": None,
        "credential": "key",
        "workspace": "Research",
        "plan": "Example",
    }
    c.get_me.side_effect = PermissionDeniedError("Paused", reason="api_key_paused")
    with pytest.raises(PermissionDeniedError):
        account.identity(client=c)


def test_identity_of_a_narrow_key_prints_what_it_can() -> None:
    c = MagicMock(spec=DagnamClient)
    c.api_key = "sk_example"
    refused = PermissionDeniedError("No.", reason="insufficient_scope")
    c.get_me.side_effect = PermissionDeniedError("No.", reason="api_key_not_allowed")
    c.get_entitlements.side_effect = refused
    c.list_workspaces.return_value = {"items": [{"name": "a"}, {"name": "b"}]}
    assert account.identity(client=c) == {
        "email": None,
        "plan": None,
        "workspace": None,
        "credential": "key",
    }
