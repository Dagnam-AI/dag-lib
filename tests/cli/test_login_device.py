import time
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
from tests.typing_helpers import CliRunner, RequestsMocker, StrCapture

from dagnam._core import credential_store as store, device_signin, dpop, signin

API = "https://api.test"
TOKEN = API + "/v2/oauth/token"
ANSWER = {"access_token": "dat_secret", "refresh_token": "drt_secret", "expires_in": 900}
LOGIN = ["login", "--device", "--api-url", API]


@pytest.fixture(autouse=True, name="website")
def website_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAGNAM_WEB_URL", "https://web.test")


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


@pytest.fixture(name="clock")
def clock_fixture(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(device_signin, "time", clock)
    return clock


def serve(requests_mock: RequestsMocker, *polls: dict[str, object]) -> None:
    requests_mock.post(
        API + "/v2/oauth/device",
        json={
            "device_code": "dac_secret",
            "user_code": "BCDF-GHJK",
            "verification_uri": "https://web.test/device",
            "expires_in": 600,
            "interval": 5,
        },
    )
    requests_mock.post(TOKEN, list(polls))
    requests_mock.get(API + "/v2/auth/me", json={"email": "user@example.org"})


def refusal(code: str) -> dict[str, object]:
    return {"status_code": 400, "json": {"error": code}}


def test_pending_then_tokens_saves_a_session(
    run_cli: CliRunner, requests_mock: RequestsMocker, clock: Clock, capsys: StrCapture
) -> None:
    serve(requests_mock, refusal("authorization_pending"), {"json": ANSWER})
    with patch("webbrowser.open") as browser:
        assert run_cli(LOGIN) == 0
    browser.assert_not_called()
    assert clock.waits == [5, 5]
    saved = store.load()
    assert saved is not None
    assert saved[0] == "session"
    session = signin.Session.load(saved[1])
    assert (session.access_token, session.refresh_token) == ("dat_secret", "drt_secret")
    printed = capsys.readouterr()
    assert "https://web.test/device" in printed.out
    assert "BCDF-GHJK" in printed.out
    assert "Signed in as user@example.org." in printed.out
    for secret in ("dac_secret", "dat_secret", "drt_secret", "PRIVATE KEY"):
        assert secret not in printed.out + printed.err


def test_slow_down_lengthens_the_wait(
    run_cli: CliRunner, requests_mock: RequestsMocker, clock: Clock
) -> None:
    serve(
        requests_mock,
        refusal("slow_down"),
        refusal("authorization_pending"),
        {"json": ANSWER},
    )
    assert run_cli(LOGIN) == 0
    assert clock.waits == [5, 10, 10]


def stopped_with(
    run_cli: CliRunner, requests_mock: RequestsMocker, capsys: StrCapture, code: str
) -> str:
    """Fail a device sign-in over a previous login, which must stay saved and unrevoked."""
    previous = signin.Session("dat_old", "drt_old", 0, dpop.new_key(), API).dump()
    store.save("session", previous)
    serve(requests_mock, refusal(code), {"json": ANSWER})
    assert run_cli(LOGIN) != 0
    assert requests_mock.call_count == 2  # the start and one poll: nothing was revoked
    assert store.load() == ("session", previous)
    return capsys.readouterr().err


def test_denied_stops_without_saving(
    run_cli: CliRunner, requests_mock: RequestsMocker, clock: Clock, capsys: StrCapture
) -> None:
    assert "refused in the browser" in stopped_with(run_cli, requests_mock, capsys, "access_denied")


def test_an_expired_code_stops(
    run_cli: CliRunner, requests_mock: RequestsMocker, clock: Clock, capsys: StrCapture
) -> None:
    assert "code expired" in stopped_with(run_cli, requests_mock, capsys, "expired_token")


@pytest.mark.parametrize("other", ["--key", "--no-browser"])
def test_device_is_its_own_way_to_sign_in(run_cli: CliRunner, other: str) -> None:
    with pytest.raises(SystemExit) as stopped:
        run_cli([*LOGIN, other])
    assert stopped.value.code == 2


@pytest.mark.parametrize(
    ("flags", "named"), [([], True), (["--no-browser"], False)], ids=["failed", "not asked"]
)
def test_a_browser_that_cannot_open_names_the_device_flag(
    run_cli: CliRunner,
    requests_mock: RequestsMocker,
    capsys: StrCapture,
    flags: list[str],
    named: bool,
) -> None:
    requests_mock.get(API + "/v2/auth/me", json={})
    session = signin.Session("dat_x", "drt_x", time.time() + 900, dpop.new_key(), API)
    with (
        patch("webbrowser.open", return_value=False),
        patch.object(signin, "finish", return_value=session),
    ):
        assert run_cli(["login", "--api-url", API, *flags]) == 0
    printed = capsys.readouterr()
    assert "oauth/authorize" in printed.out
    assert ("dagnam login --device" in printed.err) is named


def test_an_api_with_no_known_website_is_refused_before_any_request(
    run_cli: CliRunner,
    requests_mock: RequestsMocker,
    monkeypatch: pytest.MonkeyPatch,
    capsys: StrCapture,
) -> None:
    monkeypatch.delenv("DAGNAM_WEB_URL")
    with pytest.raises(SystemExit):
        run_cli(LOGIN)
    assert requests_mock.call_count == 0
    assert "No website is known" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("address", "accepted"),
    [("https://dagnam.ai/device", True), ("https://dagnam-login.example/device", False)],
    ids=["the website", "elsewhere"],
)
def test_the_hosted_platform_prints_only_its_own_website(
    run_cli: CliRunner,
    requests_mock: RequestsMocker,
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    capsys: StrCapture,
    address: str,
    accepted: bool,
) -> None:
    monkeypatch.delenv("DAGNAM_WEB_URL")
    hosted = "https://api.dagnam.ai"
    requests_mock.post(
        hosted + "/v2/oauth/device",
        json={
            "device_code": "dac_secret",
            "user_code": "BCDF-GHJK",
            "verification_uri": address,
            "expires_in": 600,
            "interval": 5,
        },
    )
    requests_mock.post(hosted + "/v2/oauth/token", json=ANSWER)
    requests_mock.get(hosted + "/v2/auth/me", json={})
    assert (run_cli(["login", "--device"]) == 0) is accepted
    assert (address in capsys.readouterr().out) is accepted


@pytest.mark.parametrize(
    ("host", "sent"),
    [
        ("example-box", "example-box"),
        ("  exam\x00ple\u202e-box\u2028\n", "example-box"),
        ("a" * 63 + " tail", "a" * 63),
        ("", "Dagnam CLI"),
        (" \t\u200f ", "Dagnam CLI"),
    ],
    ids=["as is", "cleaned", "cut", "none", "nothing left"],
)
@pytest.mark.parametrize("flags", [["--device"], ["--no-browser"]], ids=["device", "browser"])
def test_the_computers_name_is_sent_as_the_device_name(
    run_cli: CliRunner,
    requests_mock: RequestsMocker,
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    capsys: StrCapture,
    flags: list[str],
    host: str,
    sent: str,
) -> None:
    monkeypatch.setattr("platform.node", lambda: host)
    serve(requests_mock, {"json": ANSWER})
    session = signin.Session("dat_x", "drt_x", time.time() + 900, dpop.new_key(), API)
    with patch.object(signin, "finish", return_value=session):
        assert run_cli(["login", "--api-url", API, *flags]) == 0
    if flags == ["--device"]:
        form = parse_qs(requests_mock.request_history[0].text)
    else:
        url = next(
            line for line in capsys.readouterr().out.splitlines() if "/oauth/authorize?" in line
        )
        form = parse_qs(urlsplit(url).query)
    assert form["device_name"] == [sent]
