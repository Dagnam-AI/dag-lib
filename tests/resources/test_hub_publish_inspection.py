"""``hub.publish`` against a platform that inspects uploads: the wait, refusals and duplicates."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from tests.resources._hub_publish import client_and_files, run_publish

from dagnam import hub
from dagnam._core.exceptions import (
    APIError,
    HubError,
    HubModelNotFoundError,
    HubRuleError,
    InspectionTimeoutError,
    UploadError,
)
from dagnam._types import JsonObject, JsonValue
from dagnam.resources import hub_files

# ---------------------------------------------------------------- inspection


class _Clock:
    """A fake ``time`` module for the wait: ``sleep`` moves ``monotonic``, nothing really waits."""

    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def no_real_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Clock()
    monkeypatch.setattr(
        hub_files, "time", SimpleNamespace(sleep=fake.sleep, monotonic=fake.monotonic)
    )


def _entry(file_id: str, name: str, state: str | None, **extra: JsonValue) -> JsonObject:
    entry: JsonObject = {"id": file_id, "file_name": name, **extra}
    if state is not None:
        entry["scan_status"] = state
    return entry


def _files(*entries: JsonObject) -> JsonObject:
    return {"model_id": "m1", "version_id": "d1", "items": list(entries)}


def _inspecting(tmp_path: Path) -> tuple[MagicMock, list[str]]:
    """A client whose uploads answer ``pending`` (a platform that inspects uploads)."""
    client, files = client_and_files(tmp_path)
    client.upload_model_file.return_value = {"id": "f1", "scan_status": "pending"}
    return client, files


class TestWaitBeforeFinalize:
    def test_finalize_runs_only_after_the_files_are_clean(self, tmp_path: Path) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.side_effect = [
            _files(_entry("f1", "weights.safetensors", "pending")),
            _files(_entry("f1", "weights.safetensors", "clean")),
        ]

        def finalize(_model_id: str) -> JsonObject:
            assert client.list_hub_model_files.call_count == 2
            return {"id": "m1", "status": "published"}

        client.finalize_hub_model.side_effect = finalize
        assert run_publish(client, files)["finalized"] is True
        client.list_hub_model_files.assert_called_with("m1", version_id=None)
        client.finalize_hub_model.assert_called_once_with("m1")

    def test_the_progress_callback_sees_inspecting_after_uploaded(self, tmp_path: Path) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.return_value = _files()
        states: list[str] = []
        run_publish(client, files, on_file_progress=lambda _p, _i, _t, s: states.append(s))
        assert states == [
            "uploading",
            "uploaded",
            "inspecting",
            "uploading",
            "uploaded",
            "inspecting",
        ]

    def test_a_server_without_scan_states_publishes_without_waiting(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.list_hub_model_files.return_value = _files(_entry("f1", "weights.safetensors", None))
        states: list[str] = []
        run_publish(client, files, on_file_progress=lambda _p, _i, _t, s: states.append(s))
        assert states == ["uploading", "uploaded", "uploading", "uploaded"]
        client.list_hub_model_files.assert_called_once()
        client.finalize_hub_model.assert_called_once_with("m1")

    def test_a_resumed_file_that_is_still_pending_is_waited_for(self, tmp_path: Path) -> None:
        """The 409-skipped file was uploaded by an earlier run and may still be pending."""
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = [
            HubRuleError(409, "taken", code="duplicate_file"),
            {"id": "f2"},
        ]
        client.list_hub_model_files.side_effect = [
            _files(),  # the refused-copy lookup before each file
            _files(),
            _files(_entry("f1", "weights.safetensors", "pending")),
            _files(_entry("f1", "weights.safetensors", "clean")),
        ]
        run_publish(client, files, model_id="draft-1")
        assert client.list_hub_model_files.call_count == 4
        client.finalize_hub_model.assert_called_once_with("draft-1")


class TestRefusedFiles:
    @pytest.mark.parametrize(
        ("rejection", "expected"),
        [
            ({"code": "contains_code", "message": "it runs code"}, "it runs code (contains_code)"),
            (None, "no reason given (refused)"),
        ],
    )
    def test_a_refused_file_is_removed_and_the_publish_halts(
        self, tmp_path: Path, rejection: JsonObject | None, expected: str
    ) -> None:
        client, files = _inspecting(tmp_path)
        refused = _entry("f9", "weights.safetensors", "rejected", rejection=rejection)
        client.list_hub_model_files.return_value = _files(
            refused, _entry("f2", "head.onnx", "clean")
        )
        states: list[tuple[str, str]] = []
        with pytest.raises(UploadError) as raised:
            run_publish(
                client,
                files,
                on_file_progress=lambda p, _i, _t, s: states.append((Path(p).name, s)),
            )
        message = str(raised.value)
        assert "weights.safetensors was refused: " + expected in message
        assert "model_id='m1'" in message
        client.delete_hub_model_file.assert_called_once_with("m1", "f9")
        client.finalize_hub_model.assert_not_called()
        assert ("weights.safetensors", "refused") in states

    def test_every_refused_file_is_removed_and_named(self, tmp_path: Path) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.return_value = _files(
            _entry("f1", "weights.safetensors", "rejected"),
            _entry("f2", "earlier-run.onnx", "rejected"),
        )
        with pytest.raises(UploadError) as raised:
            run_publish(client, files)
        assert "weights.safetensors was refused" in str(raised.value)
        assert "earlier-run.onnx was refused" in str(raised.value)
        assert [call.args for call in client.delete_hub_model_file.call_args_list] == [
            ("m1", "f1"),
            ("m1", "f2"),
        ]

    def test_a_finalize_refusal_by_a_rule_names_the_code_and_the_retry(
        self, tmp_path: Path
    ) -> None:
        client, files = client_and_files(tmp_path)
        client.finalize_hub_model.side_effect = HubRuleError(
            409, "Still inspecting: w.safetensors", code="files_pending"
        )
        with pytest.raises(HubError) as raised:
            run_publish(client, files)
        message = str(raised.value)
        assert "Hub model m1 is still a draft" in message
        assert "Still inspecting: w.safetensors (files_pending)" in message
        assert "hub.finalize('m1')" in message
        assert isinstance(raised.value.__cause__, HubRuleError)


class TestResumeAfterRefusal:
    def test_a_refused_copy_is_removed_before_the_file_is_sent_again(self, tmp_path: Path) -> None:
        """The platform answers no 409 for a refused name: the old row must go first."""
        client, files = client_and_files(tmp_path)
        client.list_hub_model_files.side_effect = [
            _files(
                _entry("old", "WEIGHTS.safetensors", "rejected"),
                _entry("older", "weights.safetensors", "rejected"),
            ),
            _files(_entry("f2", "weights.safetensors", "clean")),
        ]
        states: list[str] = []
        run_publish(
            client,
            files[:1],
            model_id="draft-1",
            on_file_progress=lambda _p, _i, _t, s: states.append(s),
        )
        assert [c.args for c in client.delete_hub_model_file.call_args_list] == [
            ("draft-1", "old"),
            ("draft-1", "older"),
        ]
        client.upload_model_file.assert_called_once()
        assert states == ["uploading", "uploaded"]

    def test_a_409_on_a_name_that_is_not_refused_is_skipped(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = HubRuleError(409, "taken", code="duplicate_file")
        clean = _entry("a", "weights.safetensors", "clean")
        client.list_hub_model_files.side_effect = [
            _files(clean, _entry("b", "other.onnx", "rejected")),
            _files(clean),
        ]
        states: list[str] = []
        run_publish(
            client,
            files[:1],
            model_id="draft-1",
            on_file_progress=lambda _p, _i, _t, s: states.append(s),
        )
        assert states == ["uploading", "skipped"]
        client.upload_model_file.assert_called_once()
        client.delete_hub_model_file.assert_not_called()

    def test_the_duplicate_file_code_is_skipped_on_a_resume(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = HubRuleError(409, "taken", code="duplicate_file")
        client.list_hub_model_files.return_value = _files()
        states: list[str] = []
        run_publish(
            client,
            files[:1],
            model_id="draft-1",
            on_file_progress=lambda _p, _i, _t, s: states.append(s),
        )
        assert states == ["uploading", "skipped"]

    def test_a_409_that_names_a_rule_is_not_a_duplicate(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = HubRuleError(
            409, "A file of a published version cannot be added", code="version_published"
        )
        with pytest.raises(UploadError, match="published version cannot be added"):
            run_publish(client, files, model_id="draft-1")
        client.finalize_hub_model.assert_not_called()


class TestPublishVersionInspection:
    def test_it_waits_on_the_new_version_before_finalizing(self, tmp_path: Path) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.side_effect = [
            _files(_entry("f1", "weights.safetensors", "pending")),
            _files(_entry("f1", "weights.safetensors", "clean")),
        ]

        def finalize(_model_id: str, _version_id: str) -> JsonObject:
            assert client.list_hub_model_files.call_count == 2
            return {"id": "v1", "status": "published"}

        client.finalize_hub_model_version.side_effect = finalize
        out = hub.publish_version("m1", "1.1.0", files=files[:1], client=client)
        assert out == {"id": "v1", "status": "published"}
        client.list_hub_model_files.assert_called_with("m1", version_id="v1")

    def test_a_refused_file_is_removed_and_the_draft_version_is_left(self, tmp_path: Path) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.return_value = _files(
            _entry(
                "f9",
                "weights.safetensors",
                "rejected",
                rejection={"code": "legacy_format", "message": "old pickle"},
            )
        )
        with pytest.raises(UploadError) as raised:
            hub.publish_version("m1", "1.1.0", files=files[:1], client=client)
        message = str(raised.value)
        assert "weights.safetensors was refused: old pickle (legacy_format)" in message
        assert "version v1 of hub model m1" in message
        assert "hub.upload_file(..., version_id='v1')" in message
        assert "hub.finalize_version('m1', 'v1')" in message
        client.delete_hub_model_file.assert_called_once_with("m1", "f9")
        client.finalize_hub_model_version.assert_not_called()

    def test_a_finalize_refusal_by_a_rule_names_the_code(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.finalize_hub_model_version.side_effect = HubRuleError(
            409, "Remove the refused files", code="files_rejected"
        )
        with pytest.raises(HubError) as raised:
            hub.publish_version("m1", "1.1.0", files=files, client=client)
        message = str(raised.value)
        assert "Version v1 of hub model m1 is still a draft" in message
        assert "Remove the refused files (files_rejected)" in message
        assert "hub.finalize_version('m1', 'v1')" in message
        assert "hub.delete_version('m1', 'v1')" in message


class TestFailuresKeepTheDraftsId:
    def test_a_wait_that_runs_out_on_a_version_names_it_and_how_to_finish_it(
        self, tmp_path: Path
    ) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.return_value = _files(
            _entry("f1", "weights.safetensors", "pending")
        )
        with pytest.raises(InspectionTimeoutError) as raised:
            hub.publish_version("m1", "1.1.0", files=files[:1], client=client)
        message = str(raised.value)
        assert "version v1 of hub model m1" in message
        assert "hub.finalize_version('m1', 'v1')" in message
        assert "hub.delete_version('m1', 'v1')" in message
        assert isinstance(raised.value.__cause__, InspectionTimeoutError)
        client.finalize_hub_model_version.assert_not_called()

    def test_a_wait_that_runs_out_on_a_new_model_names_the_resume(self, tmp_path: Path) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.return_value = _files(
            _entry("f1", "weights.safetensors", "pending")
        )
        with pytest.raises(InspectionTimeoutError, match=r"hub model m1.*model_id='m1'"):
            run_publish(client, files[:1])
        client.finalize_hub_model.assert_not_called()

    @pytest.mark.parametrize(
        "failure", [APIError(500, "boom"), HubModelNotFoundError("m1"), HubError("odd")]
    )
    def test_a_list_error_during_the_wait_names_the_draft(
        self, tmp_path: Path, failure: Exception
    ) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.side_effect = failure
        with pytest.raises(UploadError) as raised:
            hub.publish_version("m1", "1.1.0", files=files[:1], client=client)
        message = str(raised.value)
        assert "version v1 of hub model m1" in message
        assert "hub.finalize_version('m1', 'v1')" in message
        assert raised.value.__cause__ is failure
        client.finalize_hub_model_version.assert_not_called()

    def test_a_delete_error_while_removing_a_refused_file_names_the_draft(
        self, tmp_path: Path
    ) -> None:
        client, files = _inspecting(tmp_path)
        client.list_hub_model_files.return_value = _files(
            _entry("f9", "weights.safetensors", "rejected")
        )
        client.delete_hub_model_file.side_effect = APIError(500, "boom")
        with pytest.raises(UploadError, match=r"hub model m1.*model_id='m1'"):
            run_publish(client, files[:1])
        client.finalize_hub_model.assert_not_called()

    def test_a_delete_error_before_a_resumed_upload_names_the_draft(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = APIError(409, "dup")
        client.list_hub_model_files.return_value = _files(
            _entry("old", "weights.safetensors", "rejected")
        )
        client.delete_hub_model_file.side_effect = APIError(500, "boom")
        with pytest.raises(UploadError) as raised:
            run_publish(client, files[:1], model_id="draft-1")
        message = str(raised.value)
        assert "hub model draft-1" in message
        assert "weights.safetensors" in message
        assert "model_id='draft-1'" in message
        assert isinstance(raised.value.__cause__, APIError)

    def test_a_list_error_before_a_resumed_upload_names_the_draft(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = APIError(409, "dup")
        client.list_hub_model_files.side_effect = HubModelNotFoundError("draft-1")
        with pytest.raises(UploadError, match=r"hub model draft-1.*model_id='draft-1'"):
            run_publish(client, files[:1], model_id="draft-1")


@pytest.mark.parametrize("status", ["published", "draft"])
def test_a_lost_finalize_answer_reads_the_page(tmp_path: Path, status: str) -> None:
    client, files = client_and_files(tmp_path)
    client.finalize_hub_model.side_effect = APIError(0, "lost")
    client.get_hub_model.return_value = {"id": "m1", "status": status}
    if status == "published":
        assert run_publish(client, files)["model"] == {"id": "m1", "status": "published"}
    else:
        with pytest.raises(HubError, match="may be published"):
            run_publish(client, files)


def test_a_storage_limit_during_an_upload_still_names_the_draft(tmp_path: Path) -> None:
    client, files = client_and_files(tmp_path)
    client.upload_model_file.side_effect = HubModelNotFoundError("m1")
    with pytest.raises(UploadError, match=r"model_id='m1'"):
        run_publish(client, files)


class TestDuplicateIsVerified:
    def test_a_409_without_the_duplicate_code_halts_a_resume(self, tmp_path: Path) -> None:
        """ "A request is still in progress" says nothing about what is stored."""
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = APIError(409, "in progress")
        with pytest.raises(UploadError):
            run_publish(client, files[:1], model_id="draft-1")
        client.finalize_hub_model.assert_not_called()

    @pytest.mark.parametrize(
        "stored",
        [{"file_size": 2}, {"file_size": 1, "checksum": "00"}],
        ids=["other_size", "other_checksum"],
    )
    def test_a_stored_file_with_other_bytes_halts(self, tmp_path: Path, stored: JsonObject) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = HubRuleError(409, "taken", code="duplicate_file")
        client.list_hub_model_files.return_value = _files(
            _entry("a", "Weights.safetensors", "clean", **stored)
        )
        with pytest.raises(UploadError, match=r"delete_file\('draft-1', 'a'\)"):
            run_publish(client, files[:1], model_id="draft-1")
        client.finalize_hub_model.assert_not_called()

    @pytest.mark.parametrize(
        "stored",
        [
            {"file_size": 1, "checksum": hashlib.sha256(b"x").hexdigest().upper()},
            {"file_size": 9, "original_format": "pt", "stored_format": "safetensors"},
        ],
        ids=["same_bytes", "converted"],
    )
    def test_a_stored_file_that_matches_or_was_converted_is_published(
        self, tmp_path: Path, stored: JsonObject
    ) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = HubRuleError(409, "taken", code="duplicate_file")
        client.list_hub_model_files.return_value = _files(
            _entry("a", "weights.safetensors", "clean", **stored)
        )
        run_publish(client, files[:1], model_id="draft-1")
        client.finalize_hub_model.assert_called_once_with("draft-1")
