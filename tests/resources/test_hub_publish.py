"""``dagnam.hub.publish`` and ``finalize`` (``dagnam/resources/hub_publish.py``): retries,
resume, duplicate names, and the finalize contract."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tests.resources._hub_publish import client_and_files, run_publish

from dagnam import hub
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    APIError,
    HubError,
    HubModelNotFoundError,
    HubRuleError,
    PayloadTooLargeError,
    UploadError,
)
from dagnam.resources.hub_publish import (
    stored_name,
)


class TestRetries:
    def test_a_rejected_file_is_not_retried(self, tmp_path: Path) -> None:
        """A 400/422 (HubError) cannot succeed on a repeat: one attempt, then the halt."""
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = HubError("Unsupported file extension")
        states: list[str] = []
        with pytest.raises(UploadError, match=r"weights\.safetensors"):
            run_publish(client, files, on_file_progress=lambda _p, _i, _t, s: states.append(s))
        assert client.upload_model_file.call_count == 1
        assert states == ["uploading", "failed"]
        client.finalize_hub_model.assert_not_called()

    @pytest.mark.parametrize("status", [403, 404, 409, 410, 422])
    def test_a_4xx_api_error_is_not_retried(self, tmp_path: Path, status: int) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = APIError(status, "no")
        with pytest.raises(UploadError):
            run_publish(client, files)
        assert client.upload_model_file.call_count == 1

    @pytest.mark.parametrize("status", [0, 408, 429, 500, 503])
    def test_a_transient_failure_is_retried(self, tmp_path: Path, status: int) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = [
            APIError(status, "blip"),
            {"id": "f1"},
            {"id": "f2"},
        ]
        result = run_publish(client, files)
        assert client.upload_model_file.call_count == 3
        assert result["finalized"] is True

    def test_an_upload_error_is_not_retried(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = UploadError("refused")
        with pytest.raises(UploadError, match="after 1 attempt"):
            run_publish(client, files, max_retries_per_file=5)
        assert client.upload_model_file.call_count == 1

    def test_a_file_too_large_is_not_retried_and_names_the_draft(self, tmp_path: Path) -> None:
        """A 413 is the platform's request ceiling; a repeat sends the same bytes."""
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = PayloadTooLargeError("Request body too large")
        with pytest.raises(UploadError, match=r"model m1 halted.*too large"):
            run_publish(client, files, max_retries_per_file=5)
        assert client.upload_model_file.call_count == 1

    def test_a_file_that_changed_mid_send_is_not_retried_and_names_the_draft(
        self, tmp_path: Path
    ) -> None:
        """The client raises the file's own OSError; publish halts with the resume hint."""
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = OSError("a file shrank while it was being sent")
        with pytest.raises(UploadError, match=r"model m1 halted.*shrank"):
            run_publish(client, files, max_retries_per_file=5)
        assert client.upload_model_file.call_count == 1
        client.finalize_hub_model.assert_not_called()


class TestVersion:
    def test_the_first_version_is_named_in_the_create_payload(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        result = run_publish(client, files)
        assert client.create_hub_model.call_args.args[0]["version"] == "1.0.0"
        assert "changelog" not in client.create_hub_model.call_args.args[0]
        client.create_hub_model_version.assert_not_called()
        assert result["version"] is None

    def test_version_and_changelog_are_sent_in_the_create_payload(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        hub.publish(
            name="n",
            description="d",
            task_type="classification",
            framework="pytorch",
            files=files,
            version="2.0.0",
            changelog="first",
            client=client,
        )
        payload = client.create_hub_model.call_args.args[0]
        assert (payload["version"], payload["changelog"]) == ("2.0.0", "first")

    def test_the_result_version_is_the_finalized_models_latest_version(
        self, tmp_path: Path
    ) -> None:
        client, files = client_and_files(tmp_path)
        latest = {"id": "v1", "version": "1.0.0"}
        client.finalize_hub_model.return_value = {"id": "m1", "latest_version": latest}
        assert run_publish(client, files)["version"] == latest


class TestMove:
    def test_hub_publish_lives_in_hub_publish(self) -> None:
        assert hub.publish.__module__ == "dagnam.resources.hub_publish"

    def test_create_uses_the_shared_payload(self) -> None:
        client = MagicMock(spec=DagnamClient)
        client.create_hub_model.return_value = {"id": "m1"}
        hub.create(
            name="n",
            description="d",
            task_type="classification",
            framework="pytorch",
            tags=["a"],
            metadata={"k": "v"},
            client=client,
        )
        payload = client.create_hub_model.call_args.args[0]
        assert payload == {
            "name": "n",
            "description": "d",
            "task_type": "classification",
            "framework": "pytorch",
            "license": "mit",
            "visibility": "public",
            "tags": ["a"],
            "metadata": {"k": "v"},
        }


class TestFinalize:
    def test_finalize_delegates_to_the_client(self) -> None:
        client = MagicMock(spec=DagnamClient)
        client.finalize_hub_model.return_value = {"id": "m1", "status": "published"}
        assert hub.finalize("m1", client=client)["status"] == "published"
        client.finalize_hub_model.assert_called_once_with("m1")

    def test_finalize_404_propagates(self) -> None:
        client = MagicMock(spec=DagnamClient)
        client.finalize_hub_model.side_effect = HubModelNotFoundError("m1")
        with pytest.raises(HubModelNotFoundError):
            hub.finalize("m1", client=client)

    def test_finalize_is_exported(self) -> None:
        assert "finalize" in hub.__all__

    def test_publish_reports_the_finalized_model(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        result = run_publish(client, files)
        assert result["finalized"] is True
        assert result["model"] == {"id": "m1", "status": "published"}


class TestResume:
    def test_model_id_skips_create_and_uploads_into_the_draft(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        result = run_publish(client, files, model_id="draft-1")
        client.create_hub_model.assert_not_called()
        targets = [call.args[0] for call in client.upload_model_file.call_args_list]
        assert targets == ["draft-1", "draft-1"]
        client.finalize_hub_model.assert_called_once_with("draft-1")
        assert result["finalized"] is True
        assert result["model"] == {"id": "m1", "status": "published"}

    def test_resume_skips_a_file_the_draft_already_holds(self, tmp_path: Path) -> None:
        """The platform answers 409 to a name the model already has: skipped, not a halt."""
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = [
            HubRuleError(409, "taken", code="duplicate_file"),
            {"id": "f2"},
        ]
        states: list[str] = []
        result = run_publish(
            client,
            files,
            model_id="draft-1",
            on_file_progress=lambda _p, _i, _t, s: states.append(s),
        )
        assert states == ["uploading", "skipped", "uploading", "uploaded"]
        assert result["files"] == [{"id": "f2"}]
        client.finalize_hub_model.assert_called_once_with("draft-1")

    def test_resume_skip_needs_no_progress_callback(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = [
            HubRuleError(409, "taken", code="duplicate_file"),
            {"id": "f2"},
        ]
        assert run_publish(client, files, model_id="draft-1")["files"] == [{"id": "f2"}]

    def test_409_on_a_fresh_publish_halts_with_the_resume_hint(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = APIError(409, "dup")
        with pytest.raises(UploadError, match=r"hub\.publish\(\.\.\., model_id='m1'\)"):
            run_publish(client, files)
        assert client.upload_model_file.call_count == 1
        client.finalize_hub_model.assert_not_called()

    def test_409_after_a_retry_of_the_same_file_counts_as_uploaded(self, tmp_path: Path) -> None:
        """The first attempt stored the file but its answer was lost; the retry's 409 is success."""
        client, files = client_and_files(tmp_path)
        client.upload_model_file.side_effect = [
            APIError(503, "blip"),
            HubRuleError(409, "taken", code="duplicate_file"),
            {"id": "f2"},
        ]
        states: list[str] = []
        result = run_publish(client, files, on_file_progress=lambda _p, _i, _t, s: states.append(s))
        assert states == ["uploading", "retrying", "skipped", "uploading", "uploaded"]
        assert result["files"] == [{"id": "f2"}]
        client.create_hub_model.assert_called_once()
        client.finalize_hub_model.assert_called_once_with("m1")

    def test_duplicate_base_names_are_refused_before_any_network_call(self, tmp_path: Path) -> None:
        client, files = client_and_files(tmp_path)
        (tmp_path / "b").mkdir()
        twin = tmp_path / "b" / "weights.safetensors"
        twin.write_bytes(b"z")
        with pytest.raises(ValueError, match=r"weights\.safetensors"):
            run_publish(client, [*files, str(twin)])
        client.create_hub_model.assert_not_called()
        client.upload_model_file.assert_not_called()

    def test_names_that_differ_only_by_case_are_refused(self, tmp_path: Path) -> None:
        client, _files = client_and_files(tmp_path)
        (tmp_path / "c").mkdir()
        pair = [tmp_path / "a.safetensors", tmp_path / "c" / "A.safetensors"]
        for path in pair:
            path.write_bytes(b"z")
        with pytest.raises(ValueError, match="one name"):
            run_publish(client, [str(path) for path in pair])
        client.create_hub_model.assert_not_called()

    @pytest.mark.parametrize("name", ["a.pt", "a.pth", "a.bin", "a.h5", "other.json"])
    def test_a_refused_format_is_refused_before_the_page_exists(
        self, tmp_path: Path, name: str
    ) -> None:
        client, _files = client_and_files(tmp_path)
        path = tmp_path / name
        path.write_bytes(b"z")
        with pytest.raises(ValueError, match="convert-to-safetensors"):
            run_publish(client, [str(path)])
        with pytest.raises(ValueError, match="convert-to-safetensors"):
            hub.publish_version("m1", "1.1.0", files=[str(path)], client=client)
        client.create_hub_model.assert_not_called()
        client.create_hub_model_version.assert_not_called()


def test_stored_name_is_the_base_name() -> None:
    assert stored_name("/tmp/some/dir/head.onnx") == "head.onnx"


def test_docstring_examples_use_task_types_the_platform_accepts() -> None:
    assert 'task_type="generation"' in (hub.search.__doc__ or "")
    assert 'task_type="classification"' in (hub.create.__doc__ or "")
    for fn in (hub.search, hub.create):
        assert "text-generation" not in (fn.__doc__ or "")
