"""A hub client double and the publish call, shared by the hub publish tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

from dagnam import hub
from dagnam._core.client import DagnamClient
from dagnam._types import JsonObject

Progress = Callable[[str, int, int, str], object]


def client_and_files(tmp_path: Path) -> tuple[MagicMock, list[str]]:
    """A client whose every hub call succeeds, and two local files to publish."""
    client = MagicMock(spec=DagnamClient)
    client.create_hub_model.return_value = {"id": "m1", "name": "n"}
    client.upload_model_file.return_value = {"id": "f1"}
    client.create_hub_model_version.return_value = {"id": "v1", "version": "1.0.0"}
    client.finalize_hub_model.return_value = {"id": "m1", "status": "published"}
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"x")
    head = tmp_path / "head.onnx"
    head.write_bytes(b"y")
    return client, [str(weights), str(head)]


def run_publish(
    client: MagicMock,
    files: list[str],
    *,
    model_id: str | None = None,
    max_retries_per_file: int = 2,
    on_file_progress: Progress | None = None,
) -> JsonObject:
    return hub.publish(
        name="n",
        description="d",
        task_type="classification",
        framework="pytorch",
        files=files,
        model_id=model_id,
        max_retries_per_file=max_retries_per_file,
        on_file_progress=on_file_progress,
        client=client,
    )
