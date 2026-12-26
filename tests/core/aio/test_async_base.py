"""Async client base helpers."""

from __future__ import annotations

import threading
import time

import httpx
import pytest
import respx

from dagnam._core import auth, credential_store as store, dpop, signin
from dagnam._core.aio.base import (
    BaseAsyncDagnamClient,
    _sanitize_filename,
    content_disposition_safe_name,
    parse_content_disposition_filename,
)
from dagnam._core.client.common import raise_for_generic, raise_for_training_job
from dagnam._core.exceptions import (
    APIError,
    AuthError,
    TrainingJobNotFoundError,
)

API = "https://api.test"

pytestmark = pytest.mark.anyio


# ---------------------------------------------------------------- base helpers


def testparse_content_disposition_filename_quoted() -> None:
    assert parse_content_disposition_filename('attachment; filename="x.csv"') == "x.csv"


def testparse_content_disposition_filename_unquoted() -> None:
    assert parse_content_disposition_filename("attachment; filename=x.csv") == "x.csv"


def testparse_content_disposition_filename_default() -> None:
    assert parse_content_disposition_filename(None) == "data"
    assert parse_content_disposition_filename("inline") == "data"


def test_sanitize_filename_rejects_unsafe() -> None:
    for bad in ("../x", "C:foo", "", ".", "..", "CON.txt"):
        with pytest.raises(ValueError):
            _sanitize_filename(bad)


# ------------------------------------------------------ content_disposition_safe_name


def test_content_disposition_safe_name_quoted() -> None:
    header = 'attachment; filename="dagnam_export_u1.zip"'
    assert content_disposition_safe_name(header, default="export.zip") == "dagnam_export_u1.zip"


def test_content_disposition_safe_name_unquoted() -> None:
    header = "attachment; filename=dagnam_export_u1.zip"
    assert content_disposition_safe_name(header, default="export.zip") == "dagnam_export_u1.zip"


def test_content_disposition_safe_name_absent_header_uses_default() -> None:
    assert content_disposition_safe_name(None, default="export.zip") == "export.zip"


def test_content_disposition_safe_name_no_filename_param_uses_default() -> None:
    assert content_disposition_safe_name("inline", default="export.zip") == "export.zip"


def test_content_disposition_safe_name_strips_traversal_to_basename() -> None:
    header = 'attachment; filename="../../etc/passwd"'
    assert content_disposition_safe_name(header, default="export.zip") == "passwd"


def test_content_disposition_safe_name_strips_windows_separators() -> None:
    header = r'attachment; filename="..\..\windows\system32\evil.dll"'
    assert content_disposition_safe_name(header, default="export.zip") == "evil.dll"


def test_content_disposition_safe_name_empty_quoted_uses_default() -> None:
    header = 'attachment; filename=""'
    assert content_disposition_safe_name(header, default="export.zip") == "export.zip"


def test_content_disposition_safe_name_dot_uses_default() -> None:
    header = 'attachment; filename="."'
    assert content_disposition_safe_name(header, default="export.zip") == "export.zip"


def test_content_disposition_safe_name_dotdot_uses_default() -> None:
    header = 'attachment; filename=".."'
    assert content_disposition_safe_name(header, default="export.zip") == "export.zip"


def test_content_disposition_safe_name_strips_drive_letter() -> None:
    # Critical regression: a bare drive-letter prefix has no "/" or "\\" for
    # PurePosixPath(...).name to strip, so it must be stripped separately.
    header = 'attachment; filename="D:evil.dll"'
    result = content_disposition_safe_name(header, default="export.zip")
    assert result == "evil.dll"
    assert not any(sep in result for sep in (":", "/", "\\"))


def test_content_disposition_safe_name_strips_multi_colon() -> None:
    header = 'attachment; filename="a:b:c.txt"'
    result = content_disposition_safe_name(header, default="export.zip")
    assert result == "c.txt"
    assert not any(sep in result for sep in (":", "/", "\\"))


def test_content_disposition_safe_name_strips_non_drive_colon_prefix() -> None:
    header = 'attachment; filename="my:file.txt"'
    result = content_disposition_safe_name(header, default="export.zip")
    assert result == "file.txt"
    assert not any(sep in result for sep in (":", "/", "\\"))


def test_content_disposition_safe_name_strips_drive_and_backslashes() -> None:
    header = 'attachment; filename="C:\\Windows\\system32\\evil.dll"'
    result = content_disposition_safe_name(header, default="export.zip")
    assert result == "evil.dll"
    assert not any(sep in result for sep in (":", "/", "\\"))


def test_content_disposition_safe_name_reserved_device_stem_uses_default() -> None:
    header = 'attachment; filename="con.txt"'
    assert content_disposition_safe_name(header, default="export.zip") == "export.zip"


def test_content_disposition_safe_name_bare_reserved_device_name_uses_default() -> None:
    header = 'attachment; filename="NUL"'
    assert content_disposition_safe_name(header, default="export.zip") == "export.zip"


def test_content_disposition_safe_name_bare_drive_letter_uses_default() -> None:
    header = 'attachment; filename="D:"'
    assert content_disposition_safe_name(header, default="export.zip") == "export.zip"


async def test_async_base_has_no_inference_headers_method() -> None:
    c = BaseAsyncDagnamClient("https://x", "sk_key")
    try:
        assert not hasattr(c, "_inference_headers")
        assert c._headers() == {"Authorization": "Bearer sk_key"}
    finally:
        await c._client.aclose()


def testraise_for_training_job_2xx_returns() -> None:
    r = httpx.Response(200)
    raise_for_training_job(r, "job1")


def testraise_for_training_job_401() -> None:
    with pytest.raises(AuthError):
        raise_for_training_job(httpx.Response(401), "job1")


def testraise_for_training_job_404() -> None:
    with pytest.raises(TrainingJobNotFoundError):
        raise_for_training_job(httpx.Response(404), "job1")


def testraise_for_training_job_500() -> None:
    with pytest.raises(APIError):
        raise_for_training_job(httpx.Response(500, text="boom"), "job1")


async def test_base_request_connectionerror_wraps() -> None:
    base = BaseAsyncDagnamClient(API, "k")
    try:
        with respx.mock(base_url=API) as r:
            r.get("/x").mock(side_effect=httpx.ConnectError("nope"))
            with pytest.raises(APIError, match="Connection failed"):
                await base._request("GET", "/x")
    finally:
        await base._client.aclose()


async def test_base_request_timeout_wraps() -> None:
    base = BaseAsyncDagnamClient(API, "k")
    try:
        with respx.mock(base_url=API) as r:
            r.get("/x").mock(side_effect=httpx.ReadTimeout("slow"))
            with pytest.raises(APIError, match="Request timed out"):
                await base._request("GET", "/x")
    finally:
        await base._client.aclose()


async def test_async_refreshes_once(requests_mock) -> None:
    store.save(
        "session",
        signin.Session("dat_old", "drt_old", time.time() + 900, dpop.new_key(), API).dump(),
    )
    requests_mock.post(
        API + "/v2/oauth/token",
        json={"access_token": "dat_new", "refresh_token": "drt_new", "expires_in": 900},
    )
    with respx.mock as router:
        route = router.get(API + "/v2/auth/me").mock(
            side_effect=[httpx.Response(401), httpx.Response(200)]
        )
        async with BaseAsyncDagnamClient(API, auth.get_api_key()) as client:
            response = await client._request("GET", "/v2/auth/me", raise_for=raise_for_generic)
        assert response.status_code == 200
        assert route.calls[-1].request.headers["Authorization"] == "Bearer dat_new"
    assert requests_mock.call_count == 1


async def test_an_expiring_session_is_rotated_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread = threading.get_ident()
    seen: list[int] = []

    def rotate(_token: str) -> str:
        seen.append(threading.get_ident())
        return "fresh"

    monkeypatch.setattr(signin, "expiring", lambda token: token != "fresh")
    monkeypatch.setattr(signin, "current", rotate)
    client = BaseAsyncDagnamClient(API, "stale")
    try:
        assert await client._auth_headers() == {"Authorization": "Bearer fresh"}
        assert await client._auth_headers() == {"Authorization": "Bearer fresh"}
    finally:
        await client._client.aclose()
    assert len(seen) == 1
    assert seen[0] != loop_thread
