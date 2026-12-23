"""Unauthenticated registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

API = "https://api.test"
REGISTER = f"{API}/v2/auth/register"


USER = {
    "id": "u1",
    "email": "a@b.c",
    "first_name": None,
    "last_name": None,
    "profile_photo_url": None,
    "created_at": "2026-01-01T00:00:00",
    "role": "user",
}

# ------------------------------------------------------------------ register


def test_register_sends_json_body_with_no_auth_header(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(REGISTER, status_code=201, json=USER)
    result = client.register("a@b.c", "Secret123!", age_16_or_older=True)
    assert result == USER
    assert rmock.last_request.json() == {
        "email": "a@b.c",
        "password": "Secret123!",
        "age_16_or_older": True,
    }
    assert "Authorization" not in rmock.last_request.headers


def test_register_400_email_exists_raises_apierror(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(REGISTER, status_code=400, json={"detail": "Email already registered"})
    with pytest.raises(APIError) as exc_info:
        client.register("dup@b.c", "Secret123!", age_16_or_older=True)
    assert exc_info.value.status_code == 400


def test_register_connectionerror_wrapped(
    client: DagnamClient, monkeypatch: PytestMonkeyPatch
) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.ConnectionError("nope")

    monkeypatch.setattr(requests, "request", _boom)
    with pytest.raises(APIError, match="Connection failed"):
        client.register("a@b.c", "Secret123!", age_16_or_older=True)


def test_register_timeout_wrapped(client: DagnamClient, monkeypatch: PytestMonkeyPatch) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "request", _boom)
    with pytest.raises(APIError, match="Request timed out"):
        client.register("a@b.c", "Secret123!", age_16_or_older=True)


def test_register_has_no_default_age_confirmation(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    with pytest.raises(TypeError, match="age_16_or_older"):
        client.register("a@b.c", "Secret123!")  # pyright: ignore[reportCallIssue]  # the point
