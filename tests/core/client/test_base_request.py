"""Transport-level tests for the centralized retrying ``BaseDagnamClient._request``."""

from __future__ import annotations

import time
from unittest import mock

import pytest
import requests

from dagnam._core import auth, credential_store as store, dpop, signin, update_notice
from dagnam._core.client.base import BaseDagnamClient
from dagnam._core.client.common import raise_for_generic
from dagnam._core.exceptions import APIError, AuthError, DatasetNotFoundError
from dagnam._core.update_notice import HEADER
from dagnam._core.wire import USER_AGENT

_IN_PROGRESS = {"detail": "A request with this Idempotency-Key is in progress"}


def _client() -> BaseDagnamClient:
    c = BaseDagnamClient("https://api.test", "sk_key")
    c._sleep = lambda _s: None  # no real sleeping in tests
    c._rng = lambda: 1.0
    return c


def test_request_success_sends_auth_header(requests_mock):
    requests_mock.get("https://api.test/api/v1/ping", json={"ok": True})
    c = _client()
    resp = c._request("GET", "/api/v1/ping", raise_for=lambda r: raise_for_generic(r))
    assert resp.json() == {"ok": True}
    assert requests_mock.last_request.headers["Authorization"] == "Bearer sk_key"


def test_request_retries_transient_then_succeeds(requests_mock):
    requests_mock.get(
        "https://api.test/api/v1/ping",
        [
            {"status_code": 503},
            {"status_code": 503},
            {"status_code": 200, "json": {"ok": True}},
        ],
    )
    c = _client()
    resp = c._request("GET", "/api/v1/ping", raise_for=lambda r: raise_for_generic(r))
    assert resp.json() == {"ok": True}
    assert requests_mock.call_count == 3


def test_request_does_not_retry_404_domain_error(requests_mock):
    requests_mock.get("https://api.test/api/v1/datasets/ds1", status_code=404)
    c = _client()

    def raise_for(r: requests.Response) -> None:
        from dagnam._core.client.common import raise_for_dataset

        raise_for_dataset(r, "ds1")

    with pytest.raises(DatasetNotFoundError):
        c._request("GET", "/api/v1/datasets/ds1", raise_for=raise_for)
    assert requests_mock.call_count == 1  # no retry on a domain 404


def test_request_maps_transport_error_to_api_error(requests_mock):
    requests_mock.get("https://api.test/api/v1/ping", exc=requests.ConnectionError("down"))
    c = _client()
    with pytest.raises(APIError) as ei:
        c._request("GET", "/api/v1/ping", raise_for=lambda r: raise_for_generic(r))
    # status 0 sentinel; retried up to the cap since GET is retryable then surfaced
    assert ei.value.status_code == 0


def test_post_without_idempotency_is_not_retried(requests_mock):
    requests_mock.post("https://api.test/api/v1/jobs", status_code=503)
    c = _client()
    with pytest.raises(APIError):
        c._request("POST", "/api/v1/jobs", raise_for=lambda r: raise_for_generic(r), json={})
    assert requests_mock.call_count == 1


def test_post_with_idempotent_sends_key_and_retries(requests_mock):
    requests_mock.post(
        "https://api.test/api/v1/jobs",
        [{"status_code": 503}, {"status_code": 201, "json": {"id": "j1"}}],
    )
    c = _client()
    resp = c._request(
        "POST",
        "/api/v1/jobs",
        raise_for=lambda r: raise_for_generic(r),
        json={},
        idempotent=True,
    )
    assert resp.json() == {"id": "j1"}
    assert requests_mock.call_count == 2
    keys = {req.headers.get("Idempotency-Key") for req in requests_mock.request_history}
    assert len(keys) == 1  # same key on both attempts
    assert next(iter(keys))  # and it is non-empty


def test_absolute_url_used_verbatim(requests_mock):
    requests_mock.get("https://cdn.test/blob", json={"ok": True})
    c = _client()
    resp = c._request("GET", "https://cdn.test/blob", raise_for=lambda r: raise_for_generic(r))
    assert resp.json() == {"ok": True}


def test_extra_headers_are_merged_over_auth(requests_mock):
    requests_mock.get("https://api.test/api/v1/ping", json={"ok": True})
    c = _client()
    c._request(
        "GET",
        "/api/v1/ping",
        raise_for=lambda r: raise_for_generic(r),
        headers={"X-Trace": "abc"},
    )
    sent = requests_mock.last_request.headers
    assert sent["X-Trace"] == "abc"
    assert sent["Authorization"] == "Bearer sk_key"  # base auth header preserved


def test_post_409_with_idempotency_key_retries_into_replay(requests_mock):
    """A 409 from the server-side idempotency middleware means a copy is in
    flight — the scoped conflict-retry resolves it into the replayed 201."""
    requests_mock.post(
        "https://api.test/api/v1/jobs",
        [{"status_code": 409, "json": _IN_PROGRESS}, {"status_code": 201, "json": {"id": "j1"}}],
    )
    c = _client()
    resp = c._request(
        "POST",
        "/api/v1/jobs",
        raise_for=lambda r: raise_for_generic(r),
        json={},
        idempotent=True,
    )
    assert resp.json() == {"id": "j1"}
    assert requests_mock.call_count == 2
    # Both attempts carried the SAME minted key so the server dedupes.
    keys = {req.headers.get("Idempotency-Key") for req in requests_mock.request_history}
    assert len(keys) == 1
    assert next(iter(keys))


UNAVAILABLE = {
    "detail": "Idempotent creates are temporarily unavailable; retry later with the same key.",
    "error": "idempotency_unavailable",
}


def test_a_503_saying_idempotent_creates_are_unavailable_waits_as_long_as_it_asks(requests_mock):
    """Nothing ran, so the same key is asked again after the platform's own pause (up to a cap)."""
    requests_mock.post(
        "https://api.test/api/v1/jobs",
        [
            {"status_code": 503, "json": UNAVAILABLE, "headers": {"Retry-After": "30"}},
            {"status_code": 503, "json": UNAVAILABLE, "headers": {"Retry-After": "3600"}},
            {"status_code": 201, "json": {"id": "j1"}},
        ],
    )
    c = _client()
    slept: list[float] = []
    c._sleep = slept.append

    resp = c._request("POST", "/api/v1/jobs", raise_for=raise_for_generic, json={}, idempotent=True)

    assert resp.json() == {"id": "j1"}
    assert slept == [30.0, 60.0]  # the asked 30 s, then the 3600 s ask held to the 60 s cap


def test_the_same_503_without_the_marker_keeps_the_ordinary_backoff_cap(requests_mock):
    requests_mock.post(
        "https://api.test/api/v1/jobs",
        [
            {"status_code": 503, "json": {"detail": "busy"}, "headers": {"Retry-After": "30"}},
            {"status_code": 201, "json": {"id": "j1"}},
        ],
    )
    c = _client()
    slept: list[float] = []
    c._sleep = slept.append

    c._request("POST", "/api/v1/jobs", raise_for=raise_for_generic, json={}, idempotent=True)

    assert slept == [10.0]


def test_the_unavailable_503_still_gives_up_after_the_three_retries(requests_mock):
    requests_mock.post(
        "https://api.test/api/v1/jobs",
        status_code=503,
        json=UNAVAILABLE,
        headers={"Retry-After": "30"},
    )
    c = _client()
    slept: list[float] = []
    c._sleep = slept.append

    with pytest.raises(APIError) as ei:
        c._request("POST", "/api/v1/jobs", raise_for=raise_for_generic, json={}, idempotent=True)

    assert ei.value.status_code == 503
    assert slept == [30.0, 30.0, 30.0]
    assert requests_mock.call_count == 4


@pytest.mark.parametrize("value", ["nan", "-5", "inf"])
def test_an_odd_retry_after_never_reaches_sleep_as_a_bad_value(requests_mock, value):
    requests_mock.get(
        "https://api.test/api/v1/ping",
        [{"status_code": 503, "headers": {"Retry-After": value}}, {"status_code": 200, "json": {}}],
    )
    c = _client()
    slept: list[float] = []
    c._sleep = slept.append

    c._request("GET", "/api/v1/ping", raise_for=raise_for_generic)

    assert len(slept) == 1
    assert 0 <= slept[0] <= 10.0  # a finite wait: backoff, or the capped value


def test_post_409_that_is_not_the_idempotency_conflict_is_not_retried(requests_mock):
    """Only the in-progress body means "a copy is in flight". Any other 409 is
    a real conflict and answers the same way on every attempt."""
    requests_mock.post(
        "https://api.test/api/v1/jobs",
        status_code=409,
        json={"detail": {"error": "conflict", "message": "Already running"}},
    )
    c = _client()
    with pytest.raises(APIError) as ei:
        c._request(
            "POST",
            "/api/v1/jobs",
            raise_for=lambda r: raise_for_generic(r),
            json={},
            idempotent=True,
        )
    assert ei.value.status_code == 409
    assert requests_mock.call_count == 1


def test_503_credential_check_unavailable_waits_for_retry_after(requests_mock):
    """A 503 means the server could not check the credential right now. It is
    retried after the server's ``Retry-After``, never reported as a bad key."""
    requests_mock.get(
        "https://api.test/api/v1/ping",
        [
            {"status_code": 503, "headers": {"Retry-After": "2"}, "json": {"detail": "x"}},
            {"status_code": 200, "json": {"ok": True}},
        ],
    )
    c = _client()
    slept: list[float] = []
    c._sleep = slept.append
    resp = c._request("GET", "/api/v1/ping", raise_for=lambda r: raise_for_generic(r))
    assert resp.json() == {"ok": True}
    assert slept == [2.0]


def test_post_409_with_the_idempotency_marker_retries_into_replay(requests_mock):
    """Newer servers add ``error: idempotency_in_progress`` to the conflict;
    the marker alone is enough, whatever the text says."""
    requests_mock.post(
        "https://api.test/api/v1/jobs",
        [
            {
                "status_code": 409,
                "json": {"detail": {"error": "idempotency_in_progress", "message": "Busy."}},
            },
            {"status_code": 201, "json": {"id": "j1"}},
        ],
    )
    c = _client()
    resp = c._request(
        "POST",
        "/api/v1/jobs",
        raise_for=lambda r: raise_for_generic(r),
        json={},
        idempotent=True,
    )
    assert resp.json() == {"id": "j1"}
    assert requests_mock.call_count == 2


def test_every_request_sends_the_client_name(requests_mock):
    requests_mock.get("https://api.test/v2/ping", json={})
    c = _client()
    c._request("GET", "/v2/ping", raise_for=lambda r: raise_for_generic(r))
    assert requests_mock.called
    assert requests_mock.last_request.headers["User-Agent"] == USER_AGENT
    assert USER_AGENT.startswith("dagnam/")
    assert c._headers()["User-Agent"] == USER_AGENT


def test_a_401_refreshes_once_then_raises(requests_mock) -> None:
    url = "https://api.test"
    old = signin.Session("dat_old", "drt_old", time.time() + 900, dpop.new_key(), url)
    store.save("session", old.dump())
    client = BaseDagnamClient(url, auth.get_api_key())
    identity = client.identity
    requests_mock.get(url + "/v2/auth/me", status_code=401)
    requests_mock.post(
        url + "/v2/oauth/token",
        json={"access_token": "dat_new", "refresh_token": "drt_new", "expires_in": 900},
    )
    with pytest.raises(AuthError):
        client._request("GET", "/v2/auth/me", raise_for=raise_for_generic)
    assert requests_mock.call_count == 3
    assert requests_mock.last_request.headers["Authorization"] == "Bearer dat_new"
    assert client.identity == identity


def test_an_api_key_never_refreshes(requests_mock) -> None:
    client = BaseDagnamClient("https://api.test", "sk_example")
    requests_mock.get("https://api.test/v2/auth/me", status_code=401)
    with pytest.raises(AuthError):
        client._request("GET", "/v2/auth/me", raise_for=raise_for_generic)
    assert requests_mock.call_count == 1


def test_session_bound_to_issuer() -> None:
    store.save("session", signin.Session("dat_old", "drt_old", 0, dpop.new_key()).dump())
    with pytest.raises(AuthError):
        BaseDagnamClient("https://wrong.test", auth.get_api_key())


def test_transport_error_does_not_echo_credential(
    requests_mock, caplog: pytest.LogCaptureFixture
) -> None:
    client = BaseDagnamClient("https://api.test", "sk_private")
    requests_mock.get(
        "https://api.test/v2/auth/me", exc=requests.ConnectionError("Bearer sk_private")
    )
    with pytest.raises(APIError) as exc:
        client._request("GET", "/v2/auth/me", raise_for=raise_for_generic, retry=False)
    assert "sk_private" not in str(exc.value) + caplog.text


def test_later_sends_of_one_call_use_the_refreshed_bearer(requests_mock) -> None:
    """A second send of the same call (here the next idempotency key) carries the new token."""
    url = "https://api.test"
    old = signin.Session("dat_old", "drt_old", time.time() + 900, dpop.new_key(), url)
    store.save("session", old.dump())
    client = BaseDagnamClient(url, auth.get_api_key())
    client.resume_creates = True
    client._sleep = lambda _s: None
    requests_mock.post(
        url + "/v2/x",
        [
            {"status_code": 401},
            {"status_code": 201, "headers": {"Idempotency-Replayed": "true"}},
            {"status_code": 201},
        ],
    )
    requests_mock.post(
        url + "/v2/oauth/token",
        json={"access_token": "dat_new", "refresh_token": "drt_new", "expires_in": 900},
    )
    client._request(
        "POST",
        "/v2/x",
        json={"a": 1},
        raise_for=raise_for_generic,
        resumable=True,
        confirm=lambda r: r.headers.get("Idempotency-Replayed") != "true",
    )
    assert requests_mock.last_request.headers["Authorization"] == "Bearer dat_new"


@pytest.mark.parametrize(
    ("first", "after"),
    [
        ({"status_code": 503}, True),
        ({"exc": requests.ConnectionError("reset")}, True),
        ({"status_code": 429}, False),  # a refusal: nothing was made by it
    ],
)
def test_an_error_says_whether_an_earlier_send_had_no_answer(requests_mock, first, after):
    requests_mock.post("https://api.test/api/v1/things", [first, {"status_code": 404}])
    c = _client()

    def raise_for(r: requests.Response) -> None:
        from dagnam._core.client.common import raise_for_dataset

        raise_for_dataset(r, "ds1")

    with pytest.raises(DatasetNotFoundError) as exc:
        c._request("POST", "/api/v1/things", raise_for=raise_for, idempotent=True)

    assert exc.value.after_unanswered is after


def test_the_only_send_of_a_call_has_no_earlier_one(requests_mock):
    requests_mock.post("https://api.test/api/v1/things", status_code=503)
    c = _client()

    with pytest.raises(APIError) as exc:
        c._request("POST", "/api/v1/things", raise_for=lambda r: raise_for_generic(r))

    assert exc.value.after_unanswered is False


def test_every_answer_is_checked_for_the_latest_version(requests_mock):
    requests_mock.get("https://api.test/api/v1/ping", json={}, headers={HEADER: "1.3.0"})
    with mock.patch.object(update_notice, "_latest", None):
        _client()._request("GET", "/api/v1/ping", raise_for=raise_for_generic)
        assert update_notice.line("1.2.0") is not None


@pytest.mark.parametrize("path", ["/api/v1/moved", "https://other.test/x"])
def test_another_host_never_names_the_latest_version(requests_mock, path):
    requests_mock.get(
        "https://api.test/api/v1/moved",
        status_code=302,
        headers={"Location": "https://other.test/x"},
    )
    requests_mock.get("https://other.test/x", json={}, headers={HEADER: "9.0.0"})
    with mock.patch.object(update_notice, "_latest", None):
        _client()._request("GET", path, raise_for=raise_for_generic)
        assert update_notice.line("1.2.0") is None
