"""CLI ``audit delete`` of weights that are in use: what it says, and how it is told to finish."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import TYPE_CHECKING
from unittest import mock

import pytest
from tests.audit import _receipts as r
from tests.audit._cleanup import FakeCleanup
from tests.cli._audit_dirs import platform_with_everything, published_dir

from dagnam._core.exceptions import VersionKeptError
from dagnam.audit.state import DELETE_WAITING_STATE, DELETED_STATE, load_state, save_state

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, PytestMonkeyPatch, StrCapture


@pytest.fixture(autouse=True)
def no_real_keyring(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)


@pytest.fixture
def published(tmp_path: Path) -> Path:
    return published_dir(tmp_path)


def _in_use(monkeypatch: PytestMonkeyPatch) -> FakeCleanup:
    fake = platform_with_everything(
        receipt=r.designed(r.row("model_version", "mv-2", "kept", "weights_served"))
    )
    fake.purge_errors = {"mv-2": VersionKeptError({"status": "kept", "code": "weights_served"})}
    monkeypatch.setattr("dagnam.cli.audit_cleanup.client_from_env", lambda: fake)
    return fake


def test_weights_in_use_say_how_to_get_them_removed_and_how_to_finish(
    run_cli: CliRunner, published: Path, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    _in_use(monkeypatch)

    assert run_cli(["audit", "delete", str(published), "--yes"]) == 0

    err = " ".join(capsys.readouterr().err.split())
    assert "except 1 item kept while a run or an endpoint uses it" in err
    assert "--keep-served-weights" in err
    assert "yourself if you no longer need" not in err
    assert load_state(published).halted == DELETE_WAITING_STATE

    assert run_cli(["audit", "delete", str(published), "--yes", "--keep-served-weights"]) == 0

    err = " ".join(capsys.readouterr().err.split())
    assert "except 1 model version still in use, left in your account as you asked" in err
    assert load_state(published).halted == DELETED_STATE


def test_a_kept_model_entry_says_how_it_is_removed(
    run_cli: CliRunner, published: Path, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    fake = platform_with_everything(
        receipt=r.designed(r.ENTRY_SHARED_ROW, r.row("training_job", "job-1", "deleted"))
    )
    monkeypatch.setattr("dagnam.cli.audit_cleanup.client_from_env", lambda: fake)

    assert run_cli(["audit", "delete", str(published), "--yes"]) == 0

    err = " ".join(capsys.readouterr().err.split())
    assert (
        "except 1 item kept on purpose (see the rows above): remove it yourself if you no longer"
        " need it." in err
    )
    assert "`DagnamClient.delete_model_entry`" in err


def test_a_waiting_audit_an_older_dagnam_published_is_not_offered_the_claim(
    run_cli: CliRunner, published: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    fake = _in_use(monkeypatch)
    state = load_state(published)
    state.tagged, state.halted = False, dict(DELETE_WAITING_STATE)
    save_state(published, state)

    with mock.patch("builtins.input", side_effect=["yes"]):
        assert run_cli(["audit", "delete", str(published)]) == 0

    assert fake.claims == []


def test_keeping_served_weights_is_said_beside_what_still_waits(
    run_cli: CliRunner, published: Path, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    fake = _in_use(monkeypatch)
    fake.server_receipt = r.designed(
        r.row("model_version", "mv-2", "kept", "weights_served"),
        r.row("dataset", "ds-1", "kept", "read_by_other_run"),
    )

    assert run_cli(["audit", "delete", str(published), "--yes", "--keep-served-weights"]) == 0

    err = " ".join(capsys.readouterr().err.split())
    assert "Also 1 model version still in use, left in your account as you asked." in err
