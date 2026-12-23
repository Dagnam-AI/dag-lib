"""The predictions file of an evaluation run: one redirect, a checked digest, no storage URL."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from dagnam._core.client.base import BaseDagnamClient, is_success_response, requests
from dagnam._core.client.base_download import is_redirect_response
from dagnam._core.client.common import ResponseLike, raise_for_generic
from dagnam._core.exceptions import APIError, ChecksumError
from dagnam._core.files import temp_beside
from dagnam._core.wire import v2

logger = logging.getLogger("dagnam.predictions")

STORAGE_REFUSED = "The storage refused the download; ask again for a new link."


def raise_for_predictions(resp: ResponseLike, run_id: str) -> None:
    """The platform's refusal of a predictions download."""
    if resp.status_code == 404:
        raise APIError(
            404,
            f"No predictions for evaluation run '{run_id}': it was not found, or has saved none.",
        )
    if resp.status_code == 410:
        raise APIError(410, "The predictions file is no longer stored.")
    raise_for_generic(resp)


def keep_if_verified(part: Path, dest: Path, expected: str | None) -> Path:
    """Move ``part`` to ``dest`` when its SHA-256 is ``expected``; else ``ChecksumError``."""
    if expected is None:
        logger.warning("The predictions came with no SHA-256: they could not be verified.")
    else:
        with part.open("rb") as handle:
            found = hashlib.file_digest(handle, "sha256").hexdigest()
        if found != expected.lower():
            raise ChecksumError(f"Predictions checksum mismatch: expected {expected}, got {found}")
    part.replace(dest)
    return dest


class PredictionsClientMixin(BaseDagnamClient):
    """Evaluation predictions for DagnamClient."""

    def download_evaluation_predictions(self, run_id: str, dest_path: Path) -> Path:
        """Save a run's predictions (JSON lines) to ``dest_path``, checked against its digest.

        ``GET /v2/training/evaluations/{run_id}/predictions``, a redirect to storage that is
        followed without the API key. ``dest_path`` changes only once the whole file is verified.
        """
        resp = self._get_stream(
            f"{self.api_url}{v2('/training/evaluations/{r}/predictions', r=run_id)}"
        )
        expected = resp.headers.get("X-Checksum-SHA256")
        if is_redirect_response(resp):
            resp = self._follow_one_redirect(resp)
            expected = expected or resp.headers.get("X-Checksum-SHA256")
            if not is_success_response(resp):
                resp.close()
                raise APIError(resp.status_code, STORAGE_REFUSED)
        elif not is_success_response(resp):
            _ = resp.content  # the (small) error body, for the mapper
            raise_for_predictions(resp, run_id)
        dest = Path(dest_path)
        part = temp_beside(dest, ".unverified")
        try:
            self._stream_response_to_file(resp, part)
            return keep_if_verified(part, dest, expected)
        except requests.RequestException as exc:
            # Its text can hold the signed URL.
            raise APIError(0, f"Download failed: {type(exc).__name__}") from None
        finally:
            part.unlink(missing_ok=True)
