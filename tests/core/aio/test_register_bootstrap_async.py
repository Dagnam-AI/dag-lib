"""Unauthenticated registration."""

from __future__ import annotations

import json as json_mod
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import APIError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

REGISTER = "/v2/auth/register"


USER = {
    "id": "u1",
    "email": "a@b.c",
    "first_name": None,
    "last_name": None,
    "profile_photo_url": None,
    "created_at": "2026-01-01T00:00:00",
    "role": "user",
}


def _no_auth_header(headers: httpx.Headers) -> bool:
    return "authorization" not in {key.lower() for key in headers}


# ------------------------------------------------------------------ register


async def test_register_sends_json_body_with_no_auth_header(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(REGISTER).mock(return_value=httpx.Response(201, json=USER))
    result = await client.register("a@b.c", "Secret123!", age_16_or_older=True)
    assert result == USER
    request = route.calls[0].request
    assert json_mod.loads(request.read()) == {
        "email": "a@b.c",
        "password": "Secret123!",
        "age_16_or_older": True,
    }
    assert _no_auth_header(request.headers)


async def test_register_400_email_exists_raises_apierror(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.post(REGISTER).mock(
        return_value=httpx.Response(400, json={"detail": "Email already registered"})
    )
    with pytest.raises(APIError) as exc_info:
        await client.register("dup@b.c", "Secret123!", age_16_or_older=True)
    assert exc_info.value.status_code == 400


async def test_register_has_no_default_age_confirmation(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    with pytest.raises(TypeError, match="age_16_or_older"):
        await client.register("a@b.c", "Secret123!")  # pyright: ignore[reportCallIssue]  # the point
