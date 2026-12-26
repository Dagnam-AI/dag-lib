"""CLI ``audit cancel`` under a live run, over a training run whose create is still in flight."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import TYPE_CHECKING

import pytest
from tests.audit import _receipts as r
from tests.cli._audit_dirs import HEAD, platform_with_everything, published_dir

from dagnam.audit.state import load_state, lock_audit, save_state

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, PytestMonkeyPatch, StrCapture


@pytest.fixture(autouse=True)
def no_real_keyring(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)


def test_a_cancel_under_a_live_run_names_a_run_whose_create_is_in_flight(
    run_cli: CliRunner, tmp_path: Path, capsys: StrCapture, monkeypatch: PytestMonkeyPatch
) -> None:
    root = published_dir(tmp_path)
    state = load_state(root)
    step = state.workloads["w1"][HEAD]
    step.run_id, step.training_job_id, step.run_status = None, None, "requested"
    save_state(root, state)
    fake = platform_with_everything(receipt=r.receipt(schema=r.SCHEMA_CANCELLED))
    monkeypatch.setattr("dagnam.cli.audit_cleanup.client_from_env", lambda: fake)

    with lock_audit(root), pytest.raises(SystemExit) as exc:
        run_cli(["audit", "cancel", str(root)])

    assert exc.value.code == 1
    assert "run of it is listed yet" in " ".join(capsys.readouterr().out.split())
