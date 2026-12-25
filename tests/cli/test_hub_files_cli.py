"""CLI hub file commands (``dagnam/cli/hub_files.py``)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, RequestsMocker, StrCapture


def test_hub_upload_file(run_cli: CliRunner, capsys: StrCapture, tmp_path: Path) -> None:
    f = tmp_path / "weights.onnx"
    f.write_bytes(b"\x00")
    fake = SimpleNamespace(
        upload_file=mock.Mock(return_value={"id": "f1", "file_name": "weights.onnx"})
    )
    with mock.patch("dagnam.hub", fake):
        run_cli(["hub", "upload-file", "m1", str(f)])
    assert "f1" in capsys.readouterr().out
    fake.upload_file.assert_called_once_with("m1", str(f), version_id=None)


def test_hub_upload_file_into_a_draft_version(run_cli: CliRunner, tmp_path: Path) -> None:
    f = tmp_path / "weights.onnx"
    f.write_bytes(b"\x00")
    fake = SimpleNamespace(upload_file=mock.Mock(return_value={"id": "f1"}))
    with mock.patch("dagnam.hub", fake):
        run_cli(["hub", "upload-file", "m1", str(f), "--version-id", "v1"])
    fake.upload_file.assert_called_once_with("m1", str(f), version_id="v1")


def test_hub_download_prints_each_saved_path(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    saved = [str(tmp_path / "model.safetensors"), str(tmp_path / "head.onnx")]
    with mock.patch("dagnam.hub.download", return_value=saved) as m:
        assert run_cli(["hub", "download", "m1", "--out", str(tmp_path)]) == 0
    m.assert_called_once_with("m1", str(tmp_path), file_id=None)
    assert capsys.readouterr().out.splitlines() == saved


def test_hub_download_one_file_into_cwd_by_default(run_cli: CliRunner, capsys: StrCapture) -> None:
    with mock.patch("dagnam.hub.download", return_value=["model.safetensors"]) as m:
        assert run_cli(["hub", "download", "m1", "--file-id", "f1"]) == 0
    m.assert_called_once_with("m1", ".", file_id="f1")
    assert capsys.readouterr().out == "model.safetensors\n"


# ------------------------------------------------------- files after upload


def test_hub_files_prints_one_line_per_file_with_its_state(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    listing = {
        "model_id": "m1",
        "items": [
            {
                "id": "f1",
                "file_name": "w.safetensors",
                "scan_status": "clean",
                "parameter_count": 7,
            },
            {"id": "f2", "file_name": "x.pt", "scan_status": "pending"},
            {
                "id": "f3",
                "file_name": "y.pt",
                "scan_status": "rejected",
                "rejection": {"code": "contains_code", "message": "it runs code"},
            },
            {"id": "f4", "file_name": "old.onnx"},
            "not a file",
        ],
    }
    fake = SimpleNamespace(list_files=mock.Mock(return_value=listing))
    with mock.patch("dagnam.hub", fake):
        assert run_cli(["hub", "files", "m1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "f1  w.safetensors  clean  7 parameters",
        "f2  x.pt  pending",
        "f3  y.pt  rejected  contains_code: it runs code",
        "f4  old.onnx  clean",
    ]
    fake.list_files.assert_called_once_with("m1")


def test_hub_files_with_no_files_says_so(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(list_files=mock.Mock(return_value={"items": "nope"}))
    with mock.patch("dagnam.hub", fake):
        assert run_cli(["hub", "files", "m1"]) == 0
    assert capsys.readouterr().out.strip() == "No files."


def test_hub_files_json_prints_the_listing(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(list_files=mock.Mock(return_value={"items": [{"id": "f1"}]}))
    with mock.patch("dagnam.hub", fake):
        assert run_cli(["hub", "files", "m1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"items": [{"id": "f1"}]}


def test_hub_delete_file_succeeds_silently(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(delete_file=mock.Mock(return_value=None))
    with mock.patch("dagnam.hub", fake):
        assert run_cli(["hub", "delete-file", "m1", "f1"]) == 0
    assert capsys.readouterr().out == ""
    fake.delete_file.assert_called_once_with("m1", "f1")


def test_hub_delete_file_not_found_says_file_or_model(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    from dagnam._core.exceptions import HubModelNotFoundError

    fake = SimpleNamespace(delete_file=mock.Mock(side_effect=HubModelNotFoundError("m1")))
    with mock.patch("dagnam.hub", fake), pytest.raises(SystemExit) as raised:
        run_cli(["hub", "delete-file", "m1", "f1"])
    assert raised.value.code == 1
    err = capsys.readouterr().err
    assert "File or model not found" in err
    assert "dagnam hub files m1" in err


def test_hub_link_design_sends_a_design_file(
    run_cli: CliRunner, capsys: StrCapture, tmp_path: Path
) -> None:
    design = {"diagram_state": {"nodes": []}, "architecture_config": {"layers": []}}
    path = tmp_path / "design.json"
    path.write_text(json.dumps(design), encoding="utf-8")
    fake = SimpleNamespace(link_design=mock.Mock(return_value={"id": "v1"}))
    with mock.patch("dagnam.hub", fake):
        assert (
            run_cli(
                ["hub", "link-design", "m1", "--version-id", "v1", "--architecture", f"@{path}"]
            )
            == 0
        )
    fake.link_design.assert_called_once_with(
        "m1", "v1", project_id=None, architecture_version_id=None, architecture=design
    )
    assert json.loads(capsys.readouterr().out) == {"id": "v1"}


def test_hub_link_design_sends_a_project(run_cli: CliRunner) -> None:
    fake = SimpleNamespace(link_design=mock.Mock(return_value={"id": "v1"}))
    argv = ["hub", "link-design", "m1", "--version-id", "v1", "--project", "p1"]
    with mock.patch("dagnam.hub", fake):
        assert run_cli([*argv, "--architecture-version", "a1"]) == 0
    fake.link_design.assert_called_once_with(
        "m1", "v1", project_id="p1", architecture_version_id="a1", architecture=None
    )


def test_hub_link_design_needs_exactly_one_source(run_cli: CliRunner, capsys: StrCapture) -> None:
    from dagnam.resources import hub_files

    fake = SimpleNamespace(link_design=hub_files.link_design)
    with mock.patch("dagnam.hub", fake), pytest.raises(SystemExit) as raised:
        run_cli(["hub", "link-design", "m1", "--version-id", "v1"])
    assert raised.value.code == 2
    assert "exactly one of project_id or architecture" in capsys.readouterr().err


def test_hub_link_design_needs_a_version(run_cli: CliRunner) -> None:
    with pytest.raises(SystemExit) as raised:
        run_cli(["hub", "link-design", "m1", "--project", "p1"])
    assert raised.value.code == 2


def test_hub_add_from_training(run_cli: CliRunner) -> None:
    with mock.patch("dagnam.hub.add_file_from_training", return_value={"id": "f"}) as m:
        assert run_cli(["hub", "add-from-training", "m1", "j1", "--checkpoint-id", "c"]) == 0
    m.assert_called_once_with("m1", "j1", artifact=None, checkpoint_id="c", version_id=None)


def test_add_from_training_with_no_checkpoint_prints_the_platforms_sentence(
    run_cli: CliRunner,
    capsys: StrCapture,
    monkeypatch: pytest.MonkeyPatch,
    requests_mock: RequestsMocker,
) -> None:
    monkeypatch.setenv("DAGNAM_API_KEY", "k")
    monkeypatch.setenv("DAGNAM_API_URL", "https://api.test")
    sentence = "This run saved no checkpoint, so there is nothing to attach."
    requests_mock.post(
        "https://api.test/v2/hub/models/m1/files/from-training",
        status_code=409,
        headers={"Content-Type": "application/problem+json"},
        json={"status": 409, "code": "run_has_no_checkpoint", "detail": sentence},
    )
    assert run_cli(["hub", "add-from-training", "m1", "j1"]) == 1
    err = capsys.readouterr().err
    assert sentence in err
    assert "run_has_no_checkpoint" in err
    assert "not found" not in err.lower()


_TERMS = {"items": [{"licence": "gemma", "terms_url": "https://example.test/gemma"}]}


def test_hub_accept_license_shows_the_terms_then_sends_what_was_named(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    with (
        mock.patch("dagnam.hub.licenses", return_value=_TERMS),
        mock.patch("dagnam.hub.accept_license") as accept,
    ):
        argv = ["hub", "accept-license", "m1", "--license", "gemma", "--yes"]
        assert run_cli(argv) == 0
    accept.assert_called_once_with("m1", "gemma", terms_sha256="")
    assert "https://example.test/gemma" in capsys.readouterr().out


def test_hub_accept_license_refuses_without_a_terminal_or_yes(run_cli: CliRunner) -> None:
    with (
        mock.patch("dagnam.hub.licenses", return_value=_TERMS),
        mock.patch("dagnam.hub.accept_license") as accept,
        mock.patch("sys.stdin.isatty", return_value=False),
        pytest.raises(SystemExit),
    ):
        run_cli(["hub", "accept-license", "m1", "--license", "gemma"])
    accept.assert_not_called()


def test_accepting_a_recorded_license_shows_its_text_and_sends_its_digest(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    item = {"licence": "custom", "terms_url": None, "terms_text": "the terms", "terms_sha256": "ab"}
    with (
        mock.patch("dagnam.hub.recorded_license_terms", return_value={"items": [item]}),
        mock.patch("dagnam.hub.accept_recorded_license") as accept,
    ):
        argv = ["hub", "accept-license", "--version-id", "v1", "--license", "custom", "--yes"]
        assert run_cli(argv) == 0
    accept.assert_called_once_with(
        "custom", terms_sha256="ab", catalog_entry_id=None, version_id="v1"
    )
    assert "the terms" in capsys.readouterr().out


def test_a_digest_that_is_not_the_recorded_one_accepts_nothing(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    item = {"licence": "custom", "terms_text": "the terms", "terms_sha256": "ab"}
    with (
        mock.patch("dagnam.hub.recorded_license_terms", return_value={"items": [item]}),
        mock.patch("dagnam.hub.accept_recorded_license") as accept,
        pytest.raises(SystemExit),
    ):
        argv = ["hub", "accept-license", "--version-id", "v1", "--license", "custom", "--yes"]
        run_cli([*argv, "--terms-sha256", "cd"])
    accept.assert_not_called()
    assert "does not name the terms" in capsys.readouterr().err


def test_accept_license_names_exactly_one_model(run_cli: CliRunner) -> None:
    with pytest.raises(SystemExit):
        run_cli(["hub", "accept-license", "--license", "custom"])


@pytest.mark.parametrize("items", [[], [{"licence": "other"}], "nope"])
def test_a_recorded_license_the_model_does_not_ask_for_is_not_accepted(
    run_cli: CliRunner, capsys: StrCapture, items: object
) -> None:
    with (
        mock.patch("dagnam.hub.recorded_license_terms", return_value={"items": items}),
        mock.patch("dagnam.hub.accept_recorded_license") as accept,
        pytest.raises(SystemExit),
    ):
        run_cli(["hub", "accept-license", "--version-id", "v1", "--license", "custom", "--yes"])
    accept.assert_not_called()
    assert "Nothing to accept" in capsys.readouterr().err


def test_accept_license_takes_a_non_catalogue_link_from_the_page(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    page = {"license": "custom", "license_url": "https://example.test/own"}
    with (
        mock.patch("dagnam.hub.licenses", return_value=_TERMS),
        mock.patch("dagnam.hub.get", return_value=page),
        mock.patch("dagnam.hub.accept_license") as accept,
    ):
        assert run_cli(["hub", "accept-license", "m1", "--license", "custom", "--yes"]) == 0
    accept.assert_called_once()
    assert "https://example.test/own" in capsys.readouterr().out
