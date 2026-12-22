from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket
import time
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
import requests
from tests.typing_helpers import RequestsMocker

from dagnam._core import credential_store as store, dpop, signin
from dagnam._core.exceptions import APIError, AuthError

API = "https://api.test"
TOKEN = API + "/v2/oauth/token"
ANSWER = {"access_token": "dat_new", "refresh_token": "drt_new", "expires_in": 900}


def begin() -> signin.Pending:
    return signin.begin(API, "https://web.test", device_name="Terminal")


def test_the_listener_binds_loopback_only_before_the_url_is_built() -> None:
    pending = begin()
    with pending.listener:
        query = parse_qs(urlsplit(pending.authorize_url).query)
        host, port = pending.listener.getsockname()
        assert host == "127.0.0.1"
        assert query["redirect_uri"] == [f"http://127.0.0.1:{port}/callback"]
        assert query["code_challenge"] == [
            dpop.b64(hashlib.sha256(pending.verifier.encode()).digest())
        ]
        assert query["dpop_jkt"] == [dpop.thumbprint(pending.key)]
        assert query["client_id"] == ["dagnam-lib"]
        assert query["device_name"] == ["Terminal"]
        assert query["platform"][0] in ("macos", "windows", "linux")
        assert pending.verifier not in pending.authorize_url


def get(pending: signin.Pending, target: str) -> bytes:
    with socket.create_connection(pending.listener.getsockname(), timeout=2) as conn:
        conn.sendall(f"GET {target} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
        return conn.recv(4096)


def callback(pending: signin.Pending, **changes: str) -> bytes:
    fields = {"code": "private-code", "iss": API, "state": pending.state, **changes}
    return get(pending, f"/callback?{urlencode(fields)}")


def finish(pending: signin.Pending, **changes: str) -> signin.Session:
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(callback, pending, **changes)
        try:
            return signin.finish(pending, timeout=2)
        finally:
            future.result(timeout=3)


def test_a_wrong_state_spends_nothing(requests_mock: RequestsMocker) -> None:
    pending = begin()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(callback, pending, state="wrong")
        with pytest.raises(AuthError, match="missing"):
            signin.finish(pending, timeout=1)
        assert b"400" in future.result(timeout=3)
    assert requests_mock.call_count == 0


def test_a_stray_and_a_silent_connection_do_not_end_the_attempt(
    requests_mock: RequestsMocker,
) -> None:
    requests_mock.post(TOKEN, json=ANSWER)
    pending = begin()

    def visit() -> list[bytes]:
        answers = [get(pending, "/favicon.ico"), get(pending, "/callback?state=%C3%A9")]
        answers.append(callback(pending))
        return answers

    with (
        patch.object(signin, "_CONNECTION_SECONDS", 0.05),
        socket.create_connection(pending.listener.getsockname(), timeout=2),
        ThreadPoolExecutor(1) as pool,
    ):
        future = pool.submit(visit)
        assert signin.finish(pending, timeout=2).access_token == "dat_new"
        assert [b"200" in a for a in future.result(timeout=3)] == [False, False, True]


def test_cancel_is_answered_and_ends_the_attempt(requests_mock: RequestsMocker) -> None:
    pending = begin()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(get, pending, f"/callback?error=access_denied&state={pending.state}")
        with pytest.raises(AuthError, match="cancelled"):
            signin.finish(pending, timeout=2)
        assert b"200" in future.result(timeout=3)
    assert requests_mock.call_count == 0


@pytest.mark.parametrize(
    "changes",
    [{"iss": "https://other.test"}, {"code": ""}, {"error": "server_error"}],
    ids=["issuer", "no code", "error"],
)
def test_a_bad_answer_with_the_right_state_spends_nothing(
    requests_mock: RequestsMocker, changes: dict[str, str]
) -> None:
    with pytest.raises(AuthError, match="rejected"):
        finish(begin(), **changes)
    assert requests_mock.call_count == 0


def test_a_second_callback_is_refused(requests_mock: RequestsMocker) -> None:
    pending = begin()
    requests_mock.post(TOKEN, json=ANSWER)
    finish(pending)
    assert pending.listener.fileno() == -1
    with pytest.raises(AuthError):
        signin.finish(pending, timeout=1)
    assert requests_mock.call_count == 1


def test_the_token_request_is_a_form_with_one_proof_and_no_bearer(
    requests_mock: RequestsMocker,
) -> None:
    requests_mock.post(TOKEN, json=ANSWER)
    p = begin()
    session = finish(p)
    req = requests_mock.last_request
    assert req.headers["Content-Type"] == "application/x-www-form-urlencoded"
    assert "Authorization" not in req.headers
    assert len(req.headers["DPoP"].split(".")) == 3
    assert parse_qs(req.text or "") == {
        "grant_type": ["authorization_code"],
        "client_id": ["dagnam-lib"],
        "redirect_uri": [p.redirect_uri],
        "code": ["private-code"],
        "code_verifier": [p.verifier],
    }
    assert session.expires_at > time.time()
    assert "dat_new" not in repr(session)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"error": "invalid_grant", "error_description": "private-code"}),
        (200, {}),
        (200, {"access_token": 1, "expires_in": 0, "refresh_token": ""}),
    ],
)
def test_an_oauth_error_answer_is_an_auth_error_without_the_code(
    requests_mock: RequestsMocker, status: int, body: object
) -> None:
    requests_mock.post(TOKEN, json=body, status_code=status)
    with pytest.raises(AuthError) as exc:
        finish(begin())
    assert "private-code" not in str(exc.value)


def test_no_token_or_key_reaches_a_log_or_an_exception(
    requests_mock: RequestsMocker, caplog: pytest.LogCaptureFixture
) -> None:
    requests_mock.post(TOKEN, exc=requests.ConnectionError("private-code"))
    with pytest.raises(APIError) as exc:
        finish(begin())
    assert "private-code" not in str(exc.value) + caplog.text


def test_an_unsupported_system_is_told_to_use_a_key() -> None:
    with (
        patch("platform.system", return_value="Unknown"),
        pytest.raises(AuthError, match="use an API key"),
    ):
        begin()


def test_callback_timeout() -> None:
    with pytest.raises(AuthError):
        signin.finish(begin(), timeout=0.01)


def session() -> signin.Session:
    return signin.Session("dat_old", "drt_old", 0, dpop.new_key(), API)


def test_refresh_rotates_and_stores_both_tokens(requests_mock: RequestsMocker) -> None:
    old = session()
    store.save("session", old.dump())
    requests_mock.post(TOKEN, json=ANSWER)
    new = signin.refresh(old, store)
    assert new.access_token == "dat_new"
    assert new.refresh_token == "drt_new"
    assert store.load() == ("session", new.dump())
    assert parse_qs(requests_mock.last_request.text or "") == {
        "grant_type": ["refresh_token"],
        "refresh_token": ["drt_old"],
    }


def test_two_refreshes_at_once_make_one_token_request(requests_mock: RequestsMocker) -> None:
    old = session()
    store.save("session", old.dump())
    requests_mock.post(TOKEN, json=ANSWER)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(signin.refresh, old, store) for _ in range(2)]
        assert [job.result(timeout=5).access_token for job in jobs] == ["dat_new"] * 2
    assert requests_mock.call_count == 1


def test_refresh_never_switches_account() -> None:
    old = session()
    with pytest.raises(AuthError):
        signin.refresh(old, store)
    store.save("session", session().dump())
    with pytest.raises(AuthError):
        signin.refresh(old, store)
    with pytest.raises(AuthError):
        signin.Session.load(json.dumps({}))


def test_failed_url_construction_closes_listener() -> None:
    with (
        patch("socket.create_server") as create,
        patch.object(signin, "urlencode", side_effect=ValueError),
        pytest.raises(ValueError),
    ):
        begin()
    create.return_value.close.assert_called_once()


def test_closed_connection_spends_nothing(requests_mock: RequestsMocker) -> None:
    pending = begin()
    with socket.create_connection(pending.listener.getsockname(), timeout=2) as conn:
        conn.shutdown(socket.SHUT_WR)
        with pytest.raises(AuthError):
            signin.finish(pending, timeout=0.5)
    assert requests_mock.call_count == 0


def test_malformed_token_response_is_private(requests_mock: RequestsMocker) -> None:
    requests_mock.post(TOKEN, text="private-code")
    with pytest.raises(AuthError) as exc:
        finish(begin())
    assert "private-code" not in str(exc.value)
    with pytest.raises(AuthError):
        signin.Session.load("bad")


def test_session_token_repr_and_rollover(requests_mock: RequestsMocker) -> None:
    old = session()
    token = signin.AccessToken.of(old)
    assert "dat_old" not in repr(token)
    fresh = signin.Session("dat_fresh", "drt_fresh", time.time() + 900, old.key, API)
    store.save("session", fresh.dump())
    assert signin.refresh(token).access_token == "dat_fresh"
    assert requests_mock.call_count == 0


def test_a_stored_but_expired_token_is_rotated_never_returned(
    requests_mock: RequestsMocker,
) -> None:
    old = session()
    store.save("session", signin.Session("dat_dead", "drt_next", 1, old.key, API).dump())
    requests_mock.post(TOKEN, json=ANSWER)
    assert signin.refresh(signin.AccessToken.of(old)).access_token == "dat_new"
    assert parse_qs(requests_mock.last_request.text or "")["refresh_token"] == ["drt_next"]


def test_access_token_survives_copy_and_pickling_protocols() -> None:
    token = signin.AccessToken.of(session())
    for clone in (copy.copy(token), copy.deepcopy(token)):
        assert clone == token
        assert clone.thumbprint == token.thumbprint
        assert clone.issuer == API


def test_current_rotates_only_an_expiring_session(requests_mock: RequestsMocker) -> None:
    assert signin.current("sk_example") == "sk_example"
    fresh = signin.AccessToken("dat_fresh", API, "thumb", time.time() + 900)
    assert signin.current(fresh) is fresh
    old = session()
    store.save("session", old.dump())
    requests_mock.post(TOKEN, json=ANSWER)
    assert signin.current(signin.AccessToken.of(old)) == "dat_new"
    assert requests_mock.call_count == 1


@pytest.mark.parametrize("status", [429, 503])
def test_an_unavailable_service_does_not_ask_for_a_new_login(
    requests_mock: RequestsMocker, status: int
) -> None:
    requests_mock.post(TOKEN, status_code=status)
    with pytest.raises(APIError, match="Try again"):
        finish(begin())


def test_a_refused_proof_says_to_check_the_clock(requests_mock: RequestsMocker) -> None:
    requests_mock.post(TOKEN, status_code=400, json={"error": "invalid_dpop_proof"})
    with pytest.raises(AuthError, match="clock"):
        finish(begin())


def test_netrc_adds_no_authorization_header(
    requests_mock: RequestsMocker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    netrc = tmp_path / "netrc"
    netrc.write_text("machine api.test login user password secret\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    requests_mock.post(TOKEN, json=ANSWER)
    finish(begin())
    assert "Authorization" not in requests_mock.last_request.headers


@pytest.mark.parametrize("left", [30, -1], ids=["still-valid", "expired"])
def test_an_outage_keeps_only_an_unexpired_token(requests_mock: RequestsMocker, left: int) -> None:
    old = session()
    store.save("session", signin.Session("dat_old", "drt_old", 1, old.key, API).dump())
    requests_mock.post(TOKEN, status_code=503)
    token = signin.AccessToken("dat_old", API, dpop.thumbprint(old.key), time.time() + left)
    if left > 0:
        assert signin.current(token) is token
    else:
        with pytest.raises(APIError):
            signin.current(token)


def test_a_failed_accept_does_not_end_the_attempt() -> None:
    pending = begin()
    listener = MagicMock()
    listener.__enter__.return_value = listener
    listener.accept.side_effect = ConnectionAbortedError
    with pytest.raises(AuthError):
        signin.finish(replace(pending, listener=listener), timeout=0.2)
    pending.listener.close()
    assert listener.accept.call_count > 1
