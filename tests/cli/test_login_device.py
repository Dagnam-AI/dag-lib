import time
from unittest.mock import patch

import pytest
from tests.typing_helpers import CliRunner, RequestsMocker, StrCapture

from dagnam._core import credential_store as store, device_signin, dpop, signin

API = "https://api.test"
TOKEN = API + "/v2/oauth/token"
ANSWER = {"access_token": "dat_secret", "refresh_token": "drt_secret", "expires_in": 900}
LOGIN = ["login", "--device", "--api-url", API]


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
    serve(requests_mock, refusal(code), {"json": ANSWER})
    assert run_cli(LOGIN) != 0
    assert requests_mock.call_count == 2
    assert store.load() is None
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
    monkeypatch: pytest.MonkeyPatch,
    capsys: StrCapture,
    flags: list[str],
    named: bool,
) -> None:
    monkeypatch.setenv("DAGNAM_WEB_URL", "https://web.test")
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
