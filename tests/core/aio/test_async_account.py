"""Account wire contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.client.account import SIGNUP_PLACE_REQUIRED
from dagnam._core.exceptions import APIError, AuthError, ResponseError

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, RespxMockRouter

API = "https://api.test"

ENTITLEMENTS = "/v2/entitlements/me"
QUOTA = "/v2/entitlements/me"
USAGE = "/v2/users/me/api-keys/key1/usage"
CREDITS = "/v2/entitlements/credits"

pytestmark = pytest.mark.anyio


async def test_async_account_full_surface(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:

    mock.get(QUOTA).mock(
        return_value=httpx.Response(
            200,
            json={
                "plan": "pro",
                "storage": {"datasets": 10},
                "limits": [{"key": "storage.bytes", "limit": 100, "current": 40}],
            },
        )
    )
    mock.get(USAGE).mock(return_value=httpx.Response(200, json={"calls": 5}))

    assert (await client.get_entitlements())["plan"] == "pro"
    assert await client.get_storage_quota() == {"used_bytes": 40, "limit_bytes": 100}
    assert await client.get_api_key_usage("key1") == {"calls": 5}


async def test_async_get_credit_balance(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(CREDITS).mock(return_value=httpx.Response(200, json={"balance": 604}))
    assert await client.get_credit_balance() == 604


@pytest.mark.parametrize("body", [{}, {"balance": "many"}, {"balance": True}])
async def test_async_credit_balance_needs_an_integer(
    client: AsyncDagnamClient, mock: RespxMockRouter, body: dict[str, object]
) -> None:
    mock.get(CREDITS).mock(return_value=httpx.Response(200, json=body))
    with pytest.raises(TypeError, match="'balance' integer"):
        await client.get_credit_balance()


async def test_async_api_key_usage_quotes_path_segment(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.get("/v2/users/me/api-keys/a%2Fb/usage").mock(
        return_value=httpx.Response(200, json={"calls": 0})
    )
    await client.get_api_key_usage("a/b")
    assert len(route.calls) == 1
    assert "a%2Fb" in str(route.calls[0].request.url)


async def test_async_account_empty_body_raises_type_error(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get(ENTITLEMENTS).mock(return_value=httpx.Response(204))
    with pytest.raises(ResponseError, match="malformed response body"):
        await client.get_entitlements()


async def test_async_account_non_json_body_raises_type_error(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get(ENTITLEMENTS).mock(
        return_value=httpx.Response(200, text="not-json", headers={"Content-Type": "text/plain"})
    )
    with pytest.raises(ResponseError, match="malformed response body"):
        await client.get_entitlements()


async def test_async_account_auth_error(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(QUOTA).mock(return_value=httpx.Response(401))
    with pytest.raises(AuthError):
        await client.get_storage_quota()


async def test_async_account_500_raises_apierror(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get(ENTITLEMENTS).mock(return_value=httpx.Response(500, text="boom"))
    with pytest.raises(APIError):
        await client.get_entitlements()


# --------------------------------------------------------------------------- transient retry


async def test_async_get_entitlements_retries_transient(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: PytestMonkeyPatch
) -> None:
    async def _no_sleep(_d: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", _no_sleep)
    monkeypatch.setattr(client, "_rng", lambda: 1.0)
    mock.get(ENTITLEMENTS).mock(
        side_effect=[
            httpx.Response(503, json={}),
            httpx.Response(200, json={"plan": "pro"}),
        ]
    )
    assert (await client.get_entitlements())["plan"] == "pro"


async def test_async_get_entitlements_401_not_retried(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: PytestMonkeyPatch
) -> None:
    async def _no_sleep(_d: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", _no_sleep)
    route = mock.get(ENTITLEMENTS).mock(return_value=httpx.Response(401, json={}))
    with pytest.raises(AuthError):
        await client.get_entitlements()
    assert route.call_count == 1


@pytest.mark.parametrize("name", ["create_api_key", "list_api_keys", "revoke_api_key"])
async def test_async_key_management_methods_are_gone(name: str) -> None:
    assert not hasattr(AsyncDagnamClient, name)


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
async def test_async_session_only_methods_are_gone(name: str) -> None:
    assert not hasattr(AsyncDagnamClient, name)


async def test_async_pages_standing_and_renamed_handle(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    history = mock.get("/v2/entitlements/credits/history").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    mock.get("/v2/entitlements/standing").mock(return_value=httpx.Response(200, json={}))
    mock.get("/v2/users/old/profile").mock(
        return_value=httpx.Response(308, headers={"Location": "/v2/users/new/profile"})
    )
    mock.get("/v2/users/new/profile").mock(
        return_value=httpx.Response(200, json={"username": "new"})
    )
    await client.get_credit_history(cursor="c1")
    assert dict(history.calls[0].request.url.params) == {"cursor": "c1"}
    assert await client.get_account_standing() == {}
    assert await client.get_public_profile("old") == {"username": "new"}


WEB = "https://web.test"
REGISTER = "/v2/auth/register"
PROBLEM = {"Content-Type": "application/problem+json"}


async def test_async_register_sends_the_place_the_website_gives(
    client: AsyncDagnamClient, mock: RespxMockRouter, monkeypatch: PytestMonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_WEB_URL", WEB)
    place = mock.get(f"{WEB}/place").mock(
        return_value=httpx.Response(200, json={"place": "v1.US.CA.1.sig"})
    )
    route = mock.post(REGISTER).mock(return_value=httpx.Response(201, json={"id": "u1"}))
    await client.register("a@b.c", "Secret123!", age_16_or_older=True)
    assert "authorization" not in place.calls[0].request.headers
    assert b'"place":"v1.US.CA.1.sig"' in route.calls[0].request.read().replace(b" ", b"")


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(503, text="no key"),
        httpx.Response(200, text="<html></html>"),
        httpx.Response(200, json=["v1"]),
        httpx.ConnectError("down"),
    ],
)
async def test_async_register_without_a_place_when_the_website_gives_none(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    monkeypatch: PytestMonkeyPatch,
    answer: httpx.Response | httpx.ConnectError,
) -> None:
    monkeypatch.setenv("DAGNAM_WEB_URL", WEB)
    mock.get(f"{WEB}/place").mock(side_effect=[answer])
    route = mock.post(REGISTER).mock(return_value=httpx.Response(201, json={"id": "u1"}))
    await client.register("a@b.c", "Secret123!", age_16_or_older=True)
    assert b'"place"' not in route.calls[0].request.read()


async def test_async_register_says_what_to_do_when_the_platform_needs_a_place(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.post(REGISTER).mock(
        return_value=httpx.Response(
            422, json={"code": "place_confirmation_required"}, headers=PROBLEM
        )
    )
    with pytest.raises(APIError) as caught:
        await client.register("a@b.c", "Secret123!", age_16_or_older=True)
    assert caught.value.message == SIGNUP_PLACE_REQUIRED


async def test_async_register_says_the_platforms_sentence_for_a_refused_place(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    sentence = "Dagnam is not available where you are."
    mock.post(REGISTER).mock(
        return_value=httpx.Response(
            403, json={"code": "signup_place_blocked", "detail": sentence}, headers=PROBLEM
        )
    )
    with pytest.raises(APIError) as caught:
        await client.register("a@b.c", "Secret123!", age_16_or_older=True)
    assert (caught.value.message, caught.value.code) == (sentence, "signup_place_blocked")
