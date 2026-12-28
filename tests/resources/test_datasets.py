"""Dataset operations use the id returned by the platform."""

from unittest.mock import MagicMock

import pytest

from dagnam import datasets
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import LROFailedError


def test_the_upload_operation_polls_analysis_status() -> None:
    client = MagicMock(spec=DagnamClient)
    client.upload_dataset.return_value = {"id": "d", "analysis_status": "pending"}
    client.get_dataset.return_value = {"id": "d", "analysis_status": "completed"}
    op = datasets.upload("x", "n", "text", "json", client=client)
    assert op.wait().result()["id"] == "d"
    client.get_dataset.assert_called_once_with("d")


def test_import_url_is_json_and_polled() -> None:
    client = MagicMock(spec=DagnamClient)
    client.upload_dataset_from_url.return_value = {"dataset_id": "d", "status": "queued"}
    client.get_dataset.return_value = {"analysis_status": "failed", "analysis_error": "bad file"}
    with pytest.raises(LROFailedError, match="bad file"):
        datasets.upload_from_url(
            "https://example.test/a", "n", "text", "json", description="d", client=client
        ).wait().result()
    client.get_dataset.assert_called_once_with("d")


def test_a_version_operation_is_started_and_polled_to_its_result() -> None:
    client = MagicMock(spec=DagnamClient)
    client.create_explicit_splits.return_value = {"id": "o", "status": "queued"}
    client.get_dataset_operation.return_value = {"status": "succeeded", "result": {"rows": 1}}
    op = datasets.create_explicit_splits("d", "v", {"train": [0]}, client=client)
    assert op.wait().result()["result"] == {"rows": 1}
    client.get_dataset_operation.assert_called_once_with("d", "o")


def test_a_failed_operation_raises_with_the_platforms_reason() -> None:
    client = MagicMock(spec=DagnamClient)
    client.scan_pii.return_value = {"id": "o"}
    client.get_dataset_operation.return_value = {"status": "rejected", "error_code": "contaminated"}
    with pytest.raises(LROFailedError, match="contaminated"):
        datasets.scan_pii("d", "v", client=client).wait().result()


def test_dataset_resources() -> None:
    client = MagicMock(spec=DagnamClient)
    assert datasets.list(client=client) == client.list_datasets.return_value
    assert datasets.list_versions("d", client=client) == client.list_dataset_versions.return_value
    assert datasets.get("d", client=client) == client.get_dataset_meta.return_value
    assert (
        datasets.split_by_ratio("d", "v", {"train": 1}, client=client)
        == client.split_by_ratio.return_value
    )
    assert (
        datasets.list_version_reports("d", "v", client=client)
        == client.list_version_reports.return_value
    )
    assert not hasattr(datasets, "list_system")
    with pytest.raises(ValueError, match="id"):
        datasets.scan_pii("d", "v", client=client)


def test_upload_and_scan_pass_their_options_through() -> None:
    client = MagicMock(spec=DagnamClient)
    client.upload_dataset.return_value = {"id": "d"}
    client.scan_pii.return_value = {"id": "o"}

    def progress(sent: int, total: int) -> None:
        del sent, total

    datasets.upload("x", "n", "text", "json", progress_cb=progress, client=client)
    assert client.upload_dataset.call_args.kwargs["progress_cb"] is progress
    datasets.scan_pii("d", "v", {"email": "redact"}, client=client)
    client.scan_pii.assert_called_once_with("d", "v", {"email": "redact"})


def test_runs_passes_the_cursor_through() -> None:
    client = MagicMock()
    assert datasets.runs("d", cursor="c", client=client) == client.list_dataset_runs.return_value
    client.list_dataset_runs.assert_called_once_with("d", cursor="c")


def test_the_lifecycle_calls_delegate() -> None:
    client = MagicMock(spec=DagnamClient)
    datasets.list_deleted(limit=2, client=client)
    client.list_deleted_datasets.assert_called_once_with(limit=2, cursor=None)
    datasets.restore("d", client=client)
    client.restore_dataset.assert_called_once_with("d")
    datasets.delete_version("d", "v", client=client)
    client.delete_dataset_version.assert_called_once_with("d", "v")
    datasets.cancel_operation("d", "a", client=client)
    client.cancel_dataset_operation.assert_called_once_with("d", "a")
