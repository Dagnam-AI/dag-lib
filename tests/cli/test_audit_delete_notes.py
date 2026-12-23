"""What ``audit delete`` and ``audit cancel`` say when the platform cannot see the audit or the ids."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import TYPE_CHECKING

import pytest
from tests.audit import _receipts as r
from tests.audit._cleanup import FakeCleanup
from tests.cli._audit_dirs import cli_state, platform_with_everything, published_dir

from dagnam._core.exceptions import APIError
from dagnam.audit.state import load_state, save_state

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, PytestMonkeyPatch, StrCapture


@pytest.fixture(autouse=True)
def no_real_keyring(monkeypatch: PytestMonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)


def _platform(monkeypatch: PytestMonkeyPatch, fake: FakeCleanup) -> FakeCleanup:
    monkeypatch.setattr("dagnam.cli.audit_cleanup.client_from_env", lambda: fake)
    return fake


def _fails(run_cli: CliRunner, *argv: str) -> None:
    with pytest.raises(SystemExit) as exc:
        run_cli(list(argv))
    assert exc.value.code == 1


def _blind_published(tmp_path: Path, monkeypatch: PytestMonkeyPatch) -> Path:
    fake = platform_with_everything(receipt=r.designed())
    fake.account_error = APIError(404, "not found")
    _platform(monkeypatch, fake)
    return published_dir(tmp_path)


def test_a_404_without_the_flag_says_nothing_changed_and_that_the_flag_is_irreversible(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    published = _blind_published(tmp_path, monkeypatch)

    _fails(run_cli, "audit", "delete", str(published), "--yes")

    err = " ".join(capsys.readouterr().err.split())
    assert "Nothing was changed" in err
    assert "--already-deleted" in err
    assert "irreversibly" in err


def test_a_404_with_the_flag_says_what_is_removed_not_that_nothing_changed(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    published = _blind_published(tmp_path, monkeypatch)

    assert run_cli(["audit", "delete", str(published), "--yes", "--already-deleted"]) == 0

    err = " ".join(capsys.readouterr().err.split())
    assert "Nothing was changed" not in err
    assert "rows and deployment keys are removed now" in err
    assert "cannot be undone" in err
    assert not (published / "workloads").exists()


def test_the_help_of_the_flag_says_it_cannot_be_undone(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    with pytest.raises(SystemExit) as exc:
        run_cli(["audit", "delete", "--help"])
    assert exc.value.code == 0
    assert "Irreversible" in " ".join(capsys.readouterr().out.split())


def test_an_audit_the_platform_did_not_answer_is_not_counted_as_an_artifact_still_there(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    published = _blind_published(tmp_path, monkeypatch)

    _fails(run_cli, "audit", "delete", str(published), "--yes")

    err = " ".join(capsys.readouterr().err.split())
    assert "the platform did not finish the delete" in err
    assert "artifact is still there" not in err
    assert "artifacts are still there" not in err


def _unpublished(tmp_path: Path) -> Path:
    root = tmp_path / "audit"
    save_state(root, cli_state())
    return root


def test_a_walk_that_finds_none_of_the_ids_names_the_flag_in_the_receipt_and_the_error(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    root = _unpublished(tmp_path)
    _platform(monkeypatch, FakeCleanup())  # another account's key: every read is a 404

    _fails(run_cli, "audit", "delete", str(root), "--yes")

    captured = capsys.readouterr()
    assert "--already-deleted" in captured.out  # the receipt row's own reason
    assert "--already-deleted" in " ".join(captured.err.split())
    assert load_state(root).halted is None


def test_a_cancel_that_finds_none_of_the_ids_names_the_flag_too(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    root = _unpublished(tmp_path)
    state = load_state(root)
    state.workloads["w1"][next(iter(state.workloads["w1"]))].run_status = "running"
    save_state(root, state)
    _platform(monkeypatch, FakeCleanup())

    _fails(run_cli, "audit", "cancel", str(root))

    captured = capsys.readouterr()
    assert "--already-deleted" in captured.out
    assert "--already-deleted" in " ".join(captured.err.split())


def test_an_error_with_no_missing_ids_says_nothing_about_the_flag(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    published = published_dir(tmp_path)
    fake = platform_with_everything(receipt=r.designed(r.REFUSED_ROW, status="halted"))
    _platform(monkeypatch, fake)

    _fails(run_cli, "audit", "delete", str(published), "--yes")

    assert "--already-deleted" not in capsys.readouterr().err


def _partially_deleted(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> tuple[Path, FakeCleanup]:
    """An unpublished directory one delete left an endpoint of (the platform refused it once)."""
    root = _unpublished(tmp_path)
    mine = platform_with_everything()
    mine.undeletable = {"dep-1"}
    _platform(monkeypatch, mine)
    _fails(run_cli, "audit", "delete", str(root), "--yes")
    assert "dep-1" in mine.present["deployment"]
    return root, mine


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_another_accounts_key_after_a_partial_delete_names_itself_and_changes_nothing(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "dk-other-account-1234")
    monkeypatch.setenv("DAGNAM_API_URL", "https://api.example.test")
    root, mine = _partially_deleted(run_cli, tmp_path, monkeypatch)
    before = _files(root)
    other = FakeCleanup()  # every route answers not-found
    other.identity = "key-b"
    _platform(monkeypatch, other)
    capsys.readouterr()

    _fails(run_cli, "audit", "delete", str(root), "--yes")

    err = " ".join(capsys.readouterr().err.split())
    assert "https://api.example.test" in err
    assert "dk-oth...1234" in err
    assert "dk-other-account-1234" not in err
    assert "--already-deleted" in err
    assert "Everything the audit created is deleted" not in err
    assert load_state(root).halted is None
    assert {k: v for k, v in _files(root).items() if k != "deleted.json"} == {
        k: v for k, v in before.items() if k != "deleted.json"
    }
    assert "dep-1" in mine.present["deployment"]  # still serving, and still reachable


def test_another_accounts_key_after_a_partial_delete_cancels_nothing_either(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    root, _ = _partially_deleted(run_cli, tmp_path, monkeypatch)
    state = load_state(root)
    state.workloads["w1"][next(iter(state.workloads["w1"]))].deploy_status = "running"
    save_state(root, state)
    other = FakeCleanup()
    other.identity = "key-b"
    _platform(monkeypatch, other)
    capsys.readouterr()

    _fails(run_cli, "audit", "cancel", str(root))

    assert "--already-deleted" in " ".join(capsys.readouterr().err.split())
    after = load_state(root)
    assert after.workloads["w1"][next(iter(after.workloads["w1"]))].deploy_status == "running"


@pytest.mark.parametrize("verb", ["delete", "cancel"])
@pytest.mark.parametrize(
    ("text", "named"),
    [
        ('{"schema": "dagnam.audit.state/1", "confirmed_by": 7}', "confirmed_by must be a string"),
        ("{not json", "not valid JSON"),
    ],
    ids=["a confirmed_by that is not a string", "not json"],
)
def test_a_state_file_that_cannot_be_used_is_named_and_nothing_is_touched(
    run_cli: CliRunner,
    tmp_path: Path,
    monkeypatch: PytestMonkeyPatch,
    capsys: StrCapture,
    verb: str,
    text: str,
    named: str,
) -> None:
    root = tmp_path / "audit"
    root.mkdir()
    (root / "state.json").write_text(text, encoding="utf-8")
    fake = platform_with_everything()
    _platform(monkeypatch, fake)

    code = run_cli(["audit", verb, str(root), *(["--yes"] if verb == "delete" else [])])

    assert code == 1
    err = capsys.readouterr().err
    assert "state.json" in err
    assert named in err
    assert "unexpected error" not in err
    assert fake.call_log == []
    assert (root / "state.json").read_text(encoding="utf-8") == text


def test_a_delete_that_keeps_things_for_your_run_says_how_to_get_them_removed(
    run_cli: CliRunner, tmp_path: Path, monkeypatch: PytestMonkeyPatch, capsys: StrCapture
) -> None:
    fake = _platform(monkeypatch, platform_with_everything())
    fake.jobs = [
        {"id": "job-hand", "project_id": "proj-1", "inputs": [{"dataset_version_id": "ds-1-v1"}]}
    ]
    root = tmp_path / "audit"
    save_state(root, cli_state())

    run_cli(["audit", "delete", str(root), "--yes"])

    err = " ".join(capsys.readouterr().err.split())
    assert "except 2 items kept while a run or an endpoint uses them" in err
    assert "once that run or endpoint is gone" in err
    assert "--keep-served-weights" not in err
    assert "--unanswered-dealt-with" not in err
    assert "Everything the audit created" not in err

    run_cli(["audit", "delete", str(root), "--yes", "--unanswered-dealt-with"])

    assert "--unanswered-dealt-with` removes them" in " ".join(capsys.readouterr().err.split())
