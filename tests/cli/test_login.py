from unittest.mock import patch
from urllib.parse import parse_qs

import pytest
from tests.typing_helpers import CliRunner, RequestsMocker, StrCapture

from dagnam._core import config, credential_store as store, dpop, signin

API = "https://api.test"


@pytest.mark.parametrize("allowed", [True, False])
def test_login_key_verifies_against_auth_me(
    run_cli: CliRunner, requests_mock: RequestsMocker, allowed: bool
) -> None:
    config.save_config({"api_key": "legacy", "training_metrics_path": "custom"})
    requests_mock.get(
        API + "/v2/auth/me",
        status_code=200 if allowed else 403,
        json={"code": "api_key_not_allowed", "detail": "Browser only"},
    )
    requests_mock.get(API + "/v2/entitlements/me", json={})
    with patch("getpass.getpass", return_value="sk_example"):
        assert run_cli(["login", "--key", "--api-url", API]) == 0
    assert requests_mock.call_count == (1 if allowed else 2)
    assert store.load() == ("key", "sk_example")
    assert config.load_config() == {"api_url": API, "training_metrics_path": "custom"}


@pytest.mark.parametrize("key", ["", "sk_invalid"])
def test_invalid_key_never_saved(
    run_cli: CliRunner, requests_mock: RequestsMocker, key: str, capsys: StrCapture
) -> None:
    requests_mock.get(
        API + "/v2/auth/me", status_code=403, json={"code": "api_key_paused", "detail": "Paused"}
    )
    with patch("getpass.getpass", return_value=key):
        assert run_cli(["login", "--key", "--api-url", API]) == 1
    assert store.load() is None
    assert "sk_invalid" not in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--no-browser"]])
def test_browser_login(run_cli: CliRunner, flags: list[str], capsys: StrCapture) -> None:
    current = signin.Session("dat_example", "drt_example", 42, dpop.new_key(), API)
    with (
        patch("webbrowser.open", return_value=True) as browser,
        patch.object(signin, "finish", return_value=current),
    ):
        assert (
            run_cli(["login", "--api-url", API, "--training-metrics-path", "somewhere", *flags])
            == 0
        )
    assert browser.called == bool(not flags)
    assert ("oauth/authorize" in capsys.readouterr().out) == bool(flags)
    assert store.load() == ("session", current.dump())
    assert config.load_config()["training_metrics_path"] == "somewhere"


def test_logout_revokes_then_clears(run_cli: CliRunner, requests_mock: RequestsMocker) -> None:
    current = signin.Session("dat_example", "drt_example", 42, dpop.new_key(), API)
    store.save("session", current.dump())
    requests_mock.post(API + "/v2/oauth/revoke", status_code=200)
    assert run_cli(["logout"]) == 0
    assert parse_qs(requests_mock.last_request.text or "") == {"token": ["drt_example"]}
    assert "DPoP" not in requests_mock.last_request.headers
    assert store.load() is None


def test_login_key_can_move_a_legacy_key(run_cli: CliRunner, requests_mock: RequestsMocker) -> None:
    config.save_config({"api_key": "legacy", "api_url": API})
    requests_mock.get(API + "/v2/auth/me", json={"email": "user@example.org"})
    with (
        patch("getpass.getpass", return_value=""),
        patch("sys.stdin.isatty", return_value=True),
        patch("builtins.input", return_value="new-path"),
    ):
        assert run_cli(["login", "--key"]) == 0
    assert store.load() == ("key", "legacy")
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
