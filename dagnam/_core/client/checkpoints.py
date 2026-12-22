"""Synchronous checkpoints client methods."""

from __future__ import annotations

from pathlib import Path

from dagnam._core.client.base import BaseDagnamClient, is_success_response
from dagnam._core.client.base_download import ALLOW_REDIRECTS, is_redirect_response
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_checkpoint,
    raise_for_training_job,
    response_json_object,
)
from dagnam._types import JsonObject, ensure_json_array


class CheckpointsClientMixin(BaseDagnamClient):
    """Checkpoints resource methods for DagnamClient."""

    def list_checkpoints(self, job_id: str) -> list[JsonObject]:
        """GET /v2/training/jobs/{job_id}/checkpoints"""
        job_path = quote_path_segment(job_id)
        url = f"{self.api_url}/v2/training/jobs/{job_path}/checkpoints"
        resp = self._request(
            "GET",
            url,
            raise_for=lambda r: raise_for_training_job(r, job_id),
            allow_redirects=ALLOW_REDIRECTS,
        )
        return [
            item
            for item in ensure_json_array(response_json_object(resp)["items"])
            if isinstance(item, dict)
        ]

    def download_checkpoint_stream(
        self, job_id: str, checkpoint_id: str, dest_path: Path
    ) -> tuple[Path, str | None]:
        """Stream-download a checkpoint file to dest_path.

        GET /v2/training/jobs/{job_id}/checkpoints/{checkpoint_id}/download

        The backend may either stream the file bytes directly (local storage) or
        respond with a 302/303/307/308 redirect whose ``Location`` is a presigned
        object-storage URL serving the bytes. Both are handled; the presigned URL
        is fetched WITHOUT the API key.

        Returns (dest_path, expected_sha256) — the caller must verify.
        """
        job_path = quote_path_segment(job_id)
        checkpoint_path = quote_path_segment(checkpoint_id)
        url = f"{self.api_url}/v2/training/jobs/{job_path}/checkpoints/{checkpoint_path}/download"
        resp = self._get_stream(url)

        # The checksum may ride on the redirect response or the final body
        # response; prefer the one on whichever response carries the bytes,
        # falling back to the redirect's header.
        expected_checksum = resp.headers.get("X-Checksum-SHA256")

        if is_redirect_response(resp):
            resp = self._follow_one_redirect(resp)
            expected_checksum = resp.headers.get("X-Checksum-SHA256") or expected_checksum

        if not is_success_response(resp):
            # Read the (small) error body first so the mapper sees its markers.
            _ = resp.content
            raise_for_checkpoint(resp, checkpoint_id)

        written = self._stream_response_to_file(resp, Path(dest_path))
        return written, expected_checksum
