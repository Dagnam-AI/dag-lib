"""Which run an online training script uploads to: the job it runs in, or a new local run."""

from __future__ import annotations

from importlib import metadata
import sys
from typing import Any, ClassVar

import pytest

from dagnam._core.run_registration import sdk_version, upload_target


class _Client:
    """Records the calls; every minted token is numbered."""

    calls: ClassVar[list[tuple[str, Any]]]

    def __init__(self, api_url: str, token: str) -> None:
        self.api_url = api_url
        self.token = token

    def bind_run_token(self, run_id: str, token: str) -> None:
        self.bound = (run_id, token)

    def register_local_run(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(("register", kwargs))
        return {"id": "run-1"}

    def mint_run_token(self, run_id: str) -> dict[str, str]:
        self.calls.append(("mint", run_id))
        return {"token": f"token-{sum(1 for kind, _ in self.calls if kind == 'mint')}"}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> type[_Client]:
    for name in ("DAGNAM_JOB_ID", "DAGNAM_TOTAL_EPOCHS", "DAGNAM_DATASET_ID"):
        monkeypatch.delenv(name, raising=False)

    class Recording(_Client):
        calls: ClassVar[list[tuple[str, Any]]] = []

    return Recording


def _target(client_class: type[_Client]) -> Any:
    return upload_target(
        client_class,
        "http://api",
        "key",
        project_id="p1",
        framework="pytorch",
        name="happy-otter",
    )


def test_a_platform_job_is_attached_to_with_its_own_key(
    client: type[_Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-9")
    target = _target(client)
    assert target == ("job-9", "key", "local_attach", None)
    assert client.calls == []


def test_a_local_run_is_registered_and_can_refresh_its_token(
    client: type[_Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAGNAM_TOTAL_EPOCHS", "3")
    target = _target(client)
    assert (target.run_id, target.token, target.source_kind) == ("run-1", "token-1", "local_stream")
    registered = client.calls[0][1]
    assert (registered["project_id"], registered["framework"]) == ("p1", "pytorch")
    assert registered["config"] == {"epochs": 3, "run_name": "happy-otter"}
    assert target.refresh_client is not None
    refreshed = target.refresh_client()
    assert (refreshed.api_url, refreshed.token) == ("http://api", "token-2")
    assert refreshed.bound == ("run-1", "token-2")


def test_a_failed_registration_gives_no_target_and_says_why(
    client: type[_Client], capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(self: _Client, **_kwargs: Any) -> dict[str, str]:
        raise RuntimeError("project not found")

    client.register_local_run = refuse  # type: ignore[method-assign]
    assert _target(client) is None
    assert "could not register local run (project not found)" in capsys.readouterr().err


def test_sdk_version_returns_string() -> None:
    assert isinstance(sdk_version(), str)


def test_sdk_version_unknown_when_package_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(_name: str) -> str:
        raise metadata.PackageNotFoundError("dagnam")

    monkeypatch.setattr(metadata, "version", _missing)
    assert sdk_version() == "0+unknown"


def test_sdk_version_unknown_on_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # A poisoned module makes the import inside the function raise.
    monkeypatch.setitem(sys.modules, "importlib.metadata", None)
    assert sdk_version() == "0+unknown"
