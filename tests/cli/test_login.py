import time
from unittest.mock import Mock, patch
from urllib.parse import parse_qs

import pytest
from tests.typing_helpers import CliRunner, RequestsMocker, StrCapture

from dagnam._core import config, credential_store as store, dpop, signin

API = "https://api.test"


STANDING = API + "/v2/entitlements/standing"


@pytest.fixture(autouse=True, name="website")
def website_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAGNAM_WEB_URL", "https://web.test")


def live_session(name: str = "example") -> signin.Session:
    return signin.Session(f"dat_{name}", f"drt_{name}", time.time() + 900, dpop.new_key(), API)


def test_login_key_of_any_scope_is_verified_and_stored(
    run_cli: CliRunner, requests_mock: RequestsMocker
) -> None:
    config.save_config({"api_key": "legacy", "training_metrics_path": "custom"})
    requests_mock.get(STANDING, json={})
    with patch("getpass.getpass", return_value="sk_example"):
        assert run_cli(["login", "--key", "--api-url", API]) == 0
    assert requests_mock.call_count == 1
    assert store.load() == ("key", signin.BoundKey("sk_example", API).dump())
    assert config.load_config() == {"api_url": API, "training_metrics_path": "custom"}


@pytest.mark.parametrize("key", ["", "sk_invalid"])
def test_invalid_key_never_saved(
    run_cli: CliRunner, requests_mock: RequestsMocker, key: str, capsys: StrCapture
) -> None:
    requests_mock.get(STANDING, status_code=403, json={"code": "api_key_paused"})
    with patch("getpass.getpass", return_value=key):
        try:
            code: object = run_cli(["login", "--key", "--api-url", API])
        except SystemExit as stopped:  # an empty key stops at the prompt
            code = stopped.code
        assert code == 1
    assert store.load() is None
    assert "sk_invalid" not in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--no-browser"]])
def test_browser_login(
    run_cli: CliRunner, requests_mock: RequestsMocker, flags: list[str], capsys: StrCapture
) -> None:
    current = live_session()
    requests_mock.get(API + "/v2/auth/me", json={"email": "user@example.org"})
    with (
        patch("webbrowser.open", return_value=True) as browser,
        patch.object(signin, "finish", return_value=current),
    ):
        assert (
            run_cli(["login", "--api-url", API, "--training-metrics-path", "somewhere", *flags])
            == 0
        )
    assert browser.called == bool(not flags)
    out = capsys.readouterr().out
    assert ("oauth/authorize" in out) == bool(flags)
    assert "Signed in as user@example.org." in out
    assert store.load() == ("session", current.dump())
    assert config.load_config()["training_metrics_path"] == "somewhere"


def test_a_second_login_revokes_the_session_it_replaces(
    run_cli: CliRunner, requests_mock: RequestsMocker, capsys: StrCapture
) -> None:
    store.save("session", live_session("old").dump())
    requests_mock.post(API + "/v2/oauth/revoke", status_code=503)
    requests_mock.get(STANDING, json={})
    with patch("getpass.getpass", return_value="sk_example"):
        assert run_cli(["login", "--key", "--api-url", API]) == 0
    assert parse_qs(requests_mock.last_request.text or "") == {"token": ["drt_old"]}
    assert store.load() == ("key", signin.BoundKey("sk_example", API).dump())
    assert "Settings" in capsys.readouterr().err


def test_a_session_that_could_not_be_saved_is_revoked(
    run_cli: CliRunner, requests_mock: RequestsMocker
) -> None:
    requests_mock.post(API + "/v2/oauth/revoke", status_code=200)
    with (
        patch.object(signin, "finish", return_value=live_session()),
        patch.object(store, "save", side_effect=OSError("disk full")),
    ):
        assert run_cli(["login", "--no-browser", "--api-url", API]) != 0
    assert parse_qs(requests_mock.last_request.text or "") == {"token": ["drt_example"]}


def test_an_interrupted_prompt_starts_no_sign_in(run_cli: CliRunner) -> None:
    with (
        patch("sys.stdin.isatty", return_value=True),
        patch("builtins.input", side_effect=KeyboardInterrupt),
        patch.object(signin, "begin") as begin,
    ):
        run_cli(["login", "--api-url", API])
    begin.assert_not_called()


def test_a_platform_with_no_known_website_is_refused_before_the_browser(
    run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DAGNAM_WEB_URL")
    with patch("webbrowser.open") as browser, pytest.raises(SystemExit):
        run_cli(["login", "--api-url", API])
    browser.assert_not_called()


def test_local_logout_clears_without_revoking(
    run_cli: CliRunner, requests_mock: RequestsMocker, capsys: StrCapture
) -> None:
    store.save("session", live_session().dump())
    assert run_cli(["logout", "--local"]) == 0
    assert requests_mock.call_count == 0
    assert store.load() is None
    assert "stays live" in capsys.readouterr().err


def test_logout_revokes_then_clears(run_cli: CliRunner, requests_mock: RequestsMocker) -> None:
    current = signin.Session("dat_example", "drt_example", 42, dpop.new_key(), API)
    store.save("session", current.dump())
    requests_mock.post(API + "/v2/oauth/revoke", status_code=200)
    assert run_cli(["logout"]) == 0
    assert parse_qs(requests_mock.last_request.text or "") == {"token": ["drt_example"]}
    assert "DPoP" not in requests_mock.last_request.headers
    assert store.load() is None


def test_login_key_can_move_a_legacy_key(run_cli: CliRunner, requests_mock: RequestsMocker) -> None:
    config.save_config({"api_key": "legacy", "api_url": API + "/"})
    requests_mock.get(STANDING, json={})
    with (
        patch("getpass.getpass", return_value=""),
        patch("sys.stdin.isatty", return_value=True),
        patch("builtins.input", return_value="new-path"),
    ):
        assert run_cli(["login", "--key"]) == 0
    assert store.load() == ("key", signin.BoundKey("legacy", API).dump())
    assert config.load_config() == {"api_url": API, "training_metrics_path": "new-path"}


def test_failed_revoke_keeps_session_for_retry(
    run_cli: CliRunner, requests_mock: RequestsMocker
) -> None:
    current = signin.Session("dat_example", "drt_example", 42, dpop.new_key(), API)
    store.save("session", current.dump())
    requests_mock.post(API + "/v2/oauth/revoke", status_code=503)
    assert run_cli(["logout"]) == 1
    assert store.load() == ("session", current.dump())


def test_logout_clears_an_unreadable_login(run_cli: CliRunner, capsys: StrCapture) -> None:
    store.save("session", "not a session")
    assert run_cli(["logout"]) == 0
    assert store.load() is None
    assert "Settings" in capsys.readouterr().err


def test_a_login_says_when_the_previous_one_could_not_be_read(
    run_cli: CliRunner, requests_mock: RequestsMocker, capsys: StrCapture
) -> None:
    requests_mock.get(STANDING, json={})
    ring = Mock()
    ring.get_password.side_effect = RuntimeError("locked")
    ring.set_password.side_effect = RuntimeError("locked")
    with (
        patch.object(store, "backend", return_value=ring),
        patch("getpass.getpass", return_value="sk_example"),
    ):
        assert run_cli(["login", "--key", "--api-url", API]) == 0
    assert "previous login could not be read" in capsys.readouterr().err


def test_an_interrupted_revoke_leaves_the_new_login_set_up(
    run_cli: CliRunner, requests_mock: RequestsMocker
) -> None:
    config.save_config({"api_url": "https://old.test"})
    store.save("session", live_session("old").dump())
    requests_mock.post(API + "/v2/oauth/revoke", exc=KeyboardInterrupt)
    requests_mock.get(STANDING, json={})
    with patch("getpass.getpass", return_value="sk_example"):
        assert run_cli(["login", "--key", "--api-url", API]) == 130
    assert store.load() == ("key", signin.BoundKey("sk_example", API).dump())
    assert config.load_config()["api_url"] == API
