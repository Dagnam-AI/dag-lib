import base64
import json
from unittest.mock import patch
from urllib.parse import parse_qs

import pytest
import requests
from tests.typing_helpers import RequestsMocker

from dagnam._core import device_signin, dpop
from dagnam._core.exceptions import APIError, AuthError

API = "https://api.test"
WEB = "https://web.test"
DEVICE = API + "/v2/oauth/device"
TOKEN = API + "/v2/oauth/token"
STARTED = {
    "device_code": "dac_secret",
    "user_code": "BCDF-GHJK",
    "verification_uri": "https://web.test/device",
    "expires_in": 600,
    "interval": 5,
}
ANSWER = {"access_token": "dat_new", "refresh_token": "drt_new", "expires_in": 900}


class Clock:
    """A clock that only moves when the poll sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


def refusal(code: str) -> dict[str, object]:
    return {"status_code": 400, "json": {"error": code, "error_description": "server-text"}}


def start(requests_mock: RequestsMocker) -> device_signin.Pending:
    requests_mock.post(DEVICE, json=STARTED)
    return device_signin.begin(API + "/", WEB, device_name="Terminal")


def claims(part: str) -> dict[str, object]:
    return json.loads(base64.urlsafe_b64decode(part + "=="))


def test_the_start_names_the_library_and_a_new_key(requests_mock: RequestsMocker) -> None:
    pending = start(requests_mock)
    request = requests_mock.last_request
    form = parse_qs(request.text or "")
    assert form == {
        "client_id": ["dagnam-lib"],
        "dpop_jkt": [dpop.thumbprint(pending.key)],
        "device_name": ["Terminal"],
        "platform": form["platform"],
    }
    assert form["platform"][0] in ("macos", "windows", "linux")
    assert "Authorization" not in request.headers
    assert (pending.api_url, pending.user_code, pending.interval) == (API, "BCDF-GHJK", 5)
    assert "dac_secret" not in repr(pending)


@pytest.mark.parametrize(
    "answer",
    [
        {"text": "not json"},
        {"json": {}},
        {"json": {**STARTED, "device_code": ""}},
        {"json": {**STARTED, "user_code": ""}},
        {"json": {**STARTED, "user_code": "\x1b[2J"}},
        {"json": {**STARTED, "user_code": "BCDF-GHJK and sign in at evil.example"}},
        {"json": {**STARTED, "user_code": "BCDFGHJK-BCDF"}},
        {"json": {**STARTED, "verification_uri": "javascript:alert(1)"}},
        {"json": {**STARTED, "verification_uri": "https://web.test/\x1b]8;;"}},
        {"json": {**STARTED, "verification_uri": "https://evil.example/device"}},
        {"json": {**STARTED, "verification_uri": "https://web.test.evil.example/device"}},
        {"json": {**STARTED, "verification_uri": "https://web.test@evil.example/device"}},
        {"json": {**STARTED, "verification_uri": "https://someone@web.test/device"}},
        {"json": {**STARTED, "verification_uri": "https://web.test/device or evil.example"}},
        {"json": {**STARTED, "verification_uri": "http://web.test/device"}},
        {"json": {**STARTED, "verification_uri": "https://web.test:8443/device"}},
        {"json": {**STARTED, "verification_uri": "https://[web.test/device"}},
        {"json": {**STARTED, "expires_in": 0}},
        {"json": {**STARTED, "interval": 0}},
    ],
    ids=[
        "not json",
        "empty",
        "no device code",
        "no user code",
        "escape in the code",
        "sentence as the code",
        "code of another shape",
        "not a web address",
        "escape in the address",
        "another host",
        "longer host",
        "user info before another host",
        "user info",
        "a space",
        "another scheme",
        "another port",
        "unreadable address",
        "no life",
        "no interval",
    ],
)
def test_a_bad_start_answer_is_refused(
    requests_mock: RequestsMocker, answer: dict[str, object]
) -> None:
    requests_mock.post(DEVICE, **answer)
    with pytest.raises(AuthError, match="Invalid device sign-in response"):
        device_signin.begin(API, WEB, device_name="Terminal")


def test_each_poll_proves_the_key_with_a_new_proof(requests_mock: RequestsMocker) -> None:
    pending = start(requests_mock)
    requests_mock.post(TOKEN, [refusal("authorization_pending"), {"json": ANSWER}])
    with patch.object(device_signin, "time", Clock()):
        session = device_signin.finish(pending)
    polls = requests_mock.request_history[1:]
    proofs = [poll.headers["DPoP"].split(".") for poll in polls]
    assert [parse_qs(poll.text or "") for poll in polls] == [
        {
            "grant_type": ["urn:ietf:params:oauth:grant-type:device_code"],
            "device_code": ["dac_secret"],
            "client_id": ["dagnam-lib"],
        }
    ] * 2
    assert [claims(body)["htu"] for _, body, _ in proofs] == [TOKEN] * 2
    assert len({claims(body)["jti"] for _, body, _ in proofs}) == 2
    assert claims(proofs[0][0])["jwk"] == dpop.jwk(pending.key.public_key())
    assert (session.access_token, session.refresh_token) == ("dat_new", "drt_new")
    assert (session.api_url, session.key) == (API, pending.key)


@pytest.mark.parametrize(
    "trouble",
    [
        {"status_code": 429, "json": {"code": "rate_limited"}},
        {"status_code": 503, "text": "down"},
        {"exc": requests.ConnectionError("private")},
    ],
    ids=["rate limited", "unavailable", "unreachable"],
)
def test_trouble_reaching_the_service_waits_longer_and_keeps_the_code(
    requests_mock: RequestsMocker, trouble: dict[str, object]
) -> None:
    pending = start(requests_mock)
    requests_mock.post(TOKEN, [trouble, {"json": ANSWER}])
    clock = Clock()
    with patch.object(device_signin, "time", clock):
        assert device_signin.finish(pending).access_token == "dat_new"
    assert clock.waits == [5, 10]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (refusal("invalid_dpop_proof"), "clock"),
        (refusal("invalid_grant"), "Authorization refused. Run dagnam login --device"),
        ({"status_code": 400, "text": "server-text"}, "Authorization refused"),
        ({"status_code": 400, "json": {"detail": "server-text"}}, "Authorization refused"),
        ({"status_code": 302, "headers": {"Location": TOKEN}}, "Authorization refused"),
    ],
    ids=["clock", "spent", "not json", "no code", "redirect"],
)
def test_another_refusal_stops_without_the_server_text(
    requests_mock: RequestsMocker, answer: dict[str, object], message: str
) -> None:
    pending = start(requests_mock)
    requests_mock.post(TOKEN, **answer)
    with (
        patch.object(device_signin, "time", Clock()),
        pytest.raises(AuthError, match=message) as stopped,
    ):
        device_signin.finish(pending)
    assert "server-text" not in str(stopped.value)
    assert requests_mock.call_count == 2


def test_the_wait_never_runs_past_the_life_of_the_code(requests_mock: RequestsMocker) -> None:
    requests_mock.post(DEVICE, json={**STARTED, "expires_in": 12})
    pending = device_signin.begin(API, WEB, device_name="Terminal")
    requests_mock.post(TOKEN, **refusal("authorization_pending"))
    clock = Clock()
    with patch.object(device_signin, "time", clock), pytest.raises(AuthError, match="expired"):
        device_signin.finish(pending)
    assert clock.waits == [5, 5]


def test_an_unreachable_start_keeps_the_private_text_out(requests_mock: RequestsMocker) -> None:
    requests_mock.post(DEVICE, exc=requests.ConnectionError("private"))
    with pytest.raises(APIError) as stopped:
        device_signin.begin(API, WEB, device_name="Terminal")
    assert "private" not in str(stopped.value)


def test_a_refused_start_names_the_device_flag(requests_mock: RequestsMocker) -> None:
    requests_mock.post(DEVICE, status_code=400, json={"error": "invalid_request"})
    with pytest.raises(AuthError, match="dagnam login --device"):
        device_signin.begin(API, WEB, device_name="Terminal")


@pytest.mark.parametrize(
    "lost",
    [{"exc": requests.ConnectionError("private")}, {"status_code": 502, "text": "bad gateway"}],
    ids=["no answer", "gateway"],
)
@pytest.mark.parametrize("code", ["expired_token", "invalid_grant"])
def test_a_lost_answer_may_have_been_the_approval(
    requests_mock: RequestsMocker, lost: dict[str, object], code: str
) -> None:
    pending = start(requests_mock)
    requests_mock.post(TOKEN, [lost, refusal(code)])
    with (
        patch.object(device_signin, "time", Clock()),
        pytest.raises(AuthError, match="may have been approved"),
    ):
        device_signin.finish(pending)


def test_time_running_out_after_a_lost_answer_says_it_may_be_approved(
    requests_mock: RequestsMocker,
) -> None:
    requests_mock.post(DEVICE, json={**STARTED, "expires_in": 12})
    pending = device_signin.begin(API, WEB, device_name="Terminal")
    requests_mock.post(TOKEN, status_code=503, text="down")
    with (
        patch.object(device_signin, "time", Clock()),
        pytest.raises(AuthError, match="may have been approved"),
    ):
        device_signin.finish(pending)


@pytest.mark.parametrize(
    "still_there",
    [refusal("authorization_pending"), refusal("slow_down")],
    ids=["pending", "slow down"],
)
def test_a_later_answer_shows_the_lost_one_approved_nothing(
    requests_mock: RequestsMocker, still_there: dict[str, object]
) -> None:
    pending = start(requests_mock)
    requests_mock.post(
        TOKEN, [{"status_code": 503, "text": "down"}, still_there, refusal("expired_token")]
    )
    with (
        patch.object(device_signin, "time", Clock()),
        pytest.raises(AuthError, match="code expired before it was approved"),
    ):
        device_signin.finish(pending)
