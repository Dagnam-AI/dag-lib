"""Account wire contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.client.account import SIGNUP_PLACE_REQUIRED
from dagnam._core.exceptions import APIError, ResponseError

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

API = "https://api.test"

ENTITLEMENTS = f"{API}/v2/entitlements/me"
QUOTA = f"{API}/v2/entitlements/me"
USAGE = f"{API}/v2/users/me/api-keys/key1/usage"
CREDITS = f"{API}/v2/entitlements/credits"


def test_get_entitlements(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ENTITLEMENTS, json={"plan": "pro", "limits": {}})
    assert client.get_entitlements()["plan"] == "pro"
    assert rmock.last_request.headers["Authorization"] == "Bearer k"


def test_get_credit_balance(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(CREDITS, json={"balance": 604})
    assert client.get_credit_balance() == 604
    assert rmock.last_request.headers["Authorization"] == "Bearer k"


@pytest.mark.parametrize("body", [{}, {"balance": "many"}, {"balance": True}])
def test_credit_balance_needs_an_integer(
    client: DagnamClient, rmock: RequestsMocker, body: dict[str, object]
) -> None:
    rmock.get(CREDITS, json=body)
    with pytest.raises(TypeError, match="'balance' integer"):
        client.get_credit_balance()


def test_storage_quota_is_read_from_entitlements(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(
        QUOTA,
        json={
            "plan": "pro",
            "storage": {"datasets": 10},
            "limits": [{"key": "storage.bytes", "limit": 100, "current": 40}],
        },
    )
    assert client.get_storage_quota() == {"used_bytes": 40, "limit_bytes": 100}


def test_get_api_key_usage(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(USAGE, json={"calls": 5})
    assert client.get_api_key_usage("key1") == {"calls": 5}


def test_api_key_usage_quotes_path_segment(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/users/me/api-keys/a%2Fb/usage", json={"calls": 0})
    client.get_api_key_usage("a/b")
    assert rmock.last_request.path.lower().endswith("/api-keys/a%2fb/usage")


def test_account_empty_body_raises_response_error(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(ENTITLEMENTS, status_code=204, text="")
    with pytest.raises(ResponseError, match="malformed response body"):
        client.get_entitlements()


def test_account_non_json_body_raises_response_error(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(ENTITLEMENTS, text="not-json", headers={"Content-Type": "text/plain"})
    with pytest.raises(ResponseError, match="malformed response body"):
        client.get_entitlements()


def test_account_500_raises_apierror(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ENTITLEMENTS, status_code=500, text="boom")
    client._sleep = lambda _s: None  # 500 is transient on a GET → retried; don't sleep
    with pytest.raises(APIError):
        client.get_entitlements()


def test_account_get_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ENTITLEMENTS, [{"status_code": 503}, {"status_code": 200, "json": {"plan": "pro"}}])
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.get_entitlements()["plan"] == "pro"
    assert rmock.call_count == 2


def test_account_get_404_not_retried(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ENTITLEMENTS, status_code=404, text="nope")
    client._sleep = lambda _s: None
    with pytest.raises(APIError):
        client.get_entitlements()
    assert rmock.call_count == 1


def test_account_connectionerror_wrapped(client: DagnamClient, rmock: RequestsMocker) -> None:
    # Transport errors now map centrally in ``_request`` to
    # ``APIError(0, "Request failed: ...")``; the GET path exhausts its retries.
    client._sleep = lambda _s: None
    rmock.get(ENTITLEMENTS, exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.get_entitlements()


def test_account_timeout_wrapped(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(QUOTA, exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.get_storage_quota()


@pytest.mark.parametrize(
    "name",
    ["create_api_key", "rotate_api_key", "list_api_keys", "revoke_api_key", "login_for_bootstrap"],
)
def test_key_management_methods_are_gone(name: str) -> None:
    assert not hasattr(DagnamClient, name)


@pytest.mark.parametrize(
    "name",
    [
        "change_password",
        "delete_account",
        "disable_two_factor",
        "download_export",
        "enable_two_factor",
        "export_data",
        "get_notification_prefs",
        "get_profile",
        "get_settings",
        "list_sessions",
        "reset_settings",
        "revoke_all_sessions",
        "revoke_session",
        "two_factor_enabled",
        "update_notification_prefs",
        "update_profile",
        "update_settings",
        "upload_profile_photo",
        "verify_two_factor",
    ],
)
def test_session_only_methods_are_gone(name: str) -> None:
    assert not hasattr(DagnamClient, name)


@pytest.mark.parametrize("limits", [None, [{"key": "other"}]])
def test_missing_storage_limit(client: DagnamClient, rmock: RequestsMocker, limits: object) -> None:
    rmock.get(ENTITLEMENTS, json={"storage": {"datasets": 5}, "limits": limits})
    with pytest.raises(ValueError, match="Missing storage"):
        client.get_storage_quota()


def test_history_and_usage_reach_the_next_page(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/entitlements/credits/history", json={"items": []})
    rmock.get(f"{API}/v2/entitlements/usage", json={"items": []})
    client.get_credit_history(cursor="c1", limit=100)
    assert rmock.last_request.qs == {"cursor": ["c1"], "limit": ["100"]}
    client.get_usage(cursor="c2")
    assert rmock.last_request.qs == {"cursor": ["c2"]}


def test_standing(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/entitlements/standing", json={"is_publisher": False})
    assert client.get_account_standing() == {"is_publisher": False}


def test_a_renamed_handle_is_followed_once(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/users/old/profile",
        status_code=308,
        headers={"Location": "/v2/users/new/profile"},
    )
    rmock.get(f"{API}/v2/users/new/profile", json={"username": "new"})
    assert client.get_public_profile("old") == {"username": "new"}


@pytest.mark.parametrize(
    "location", ["https://other.test/v2/users/x/profile", "//other.test/v2", ""]
)
def test_a_redirect_off_the_platform_is_refused(
    client: DagnamClient, rmock: RequestsMocker, location: str
) -> None:
    rmock.get(f"{API}/v2/users/old/profile", status_code=308, headers={"Location": location})
    with pytest.raises(APIError, match="unexpected address"):
        client.get_public_profile("old")
    assert rmock.call_count == 1


WEB = "https://web.test"
REGISTER = f"{API}/v2/auth/register"
PROBLEM = {"Content-Type": "application/problem+json"}


def _register(client: DagnamClient) -> object:
    return client.register("a@b.c", "Secret123!", age_16_or_older=True)


def test_register_sends_the_place_the_website_gives(
    client: DagnamClient, rmock: RequestsMocker, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_WEB_URL", WEB)
    rmock.get(f"{WEB}/place", json={"place": "v1.US.CA.1.sig"})
    rmock.post(REGISTER, status_code=201, json={"id": "u1"})
    _register(client)
    assert rmock.request_history[0].url == f"{WEB}/place"
    assert "Authorization" not in rmock.request_history[0].headers
    assert rmock.last_request.json()["place"] == "v1.US.CA.1.sig"


@pytest.mark.parametrize(
    "answer",
    [
        {"status_code": 503, "text": "no key"},
        {"status_code": 200, "text": "<html></html>"},
        {"status_code": 200, "json": {"place": 7}},
        {"status_code": 200, "json": ["v1"]},
        {"exc": requests.ConnectionError("down")},
    ],
)
def test_register_without_a_place_when_the_website_gives_none(
    client: DagnamClient,
    rmock: RequestsMocker,
    monkeypatch: PytestMonkeyPatch,
    answer: dict[str, object],
) -> None:
    monkeypatch.setenv("DAGNAM_WEB_URL", WEB)
    rmock.get(f"{WEB}/place", **answer)
    rmock.post(REGISTER, status_code=201, json={"id": "u1"})
    _register(client)
    assert "place" not in rmock.last_request.json()


def test_register_says_what_to_do_when_the_platform_needs_a_place(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(
        REGISTER,
        status_code=422,
        json={"code": "place_confirmation_required", "detail": "site sentence"},
        headers=PROBLEM,
    )
    with pytest.raises(APIError) as caught:
        _register(client)
    assert caught.value.message == SIGNUP_PLACE_REQUIRED
    assert caught.value.code == "place_confirmation_required"
    assert caught.value.status_code == 422


@pytest.mark.parametrize(
    ("status", "code", "sentence"),
    [
        (403, "signup_place_blocked", "Dagnam is not available where you are."),
        (
            403,
            "signup_place_closed",
            "The platform's sentence for a place that is closed to new accounts.",
        ),
        (
            422,
            "signup_place_unknown",
            "We could not tell which country you are in. Turn off any VPN or proxy and try again.",
        ),
    ],
)
def test_register_says_the_platforms_sentence_for_a_refused_place(
    client: DagnamClient, rmock: RequestsMocker, status: int, code: str, sentence: str
) -> None:
    rmock.post(
        REGISTER, status_code=status, json={"code": code, "detail": sentence}, headers=PROBLEM
    )
    with pytest.raises(APIError) as caught:
        _register(client)
    assert (caught.value.status_code, caught.value.message) == (status, sentence)
    assert caught.value.code == code
