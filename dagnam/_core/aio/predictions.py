"""Async evaluation predictions (see :mod:`dagnam._core.client.predictions`)."""

from __future__ import annotations

from pathlib import Path

import httpx

from dagnam._core.aio.base import BaseAsyncDagnamClient, redirect_location, refuse_second_redirect
from dagnam._core.client.predictions import STORAGE_REFUSED, keep_if_verified, raise_for_predictions
from dagnam._core.exceptions import APIError
from dagnam._core.files import temp_beside
from dagnam._core.wire import v2


class AsyncPredictionsMixin(BaseAsyncDagnamClient):
    """Evaluation predictions for AsyncDagnamClient."""

    async def download_evaluation_predictions(self, run_id: str, dest_path: Path) -> Path:
        """Save a run's predictions (JSON lines) to ``dest_path``, checked against its digest."""
        url = f"{self.api_url}{v2('/training/evaluations/{r}/predictions', r=run_id)}"
        dest = Path(dest_path)
        part = temp_beside(dest, ".unverified")
        try:
            async with self._client.stream("GET", url, headers=await self._auth_headers()) as resp:
                expected = resp.headers.get("x-checksum-sha256")
                location = redirect_location(resp, self.api_url)
                if location is None:
                    if not resp.is_success:
                        await resp.aread()  # the error body, for the mapper
                        raise_for_predictions(resp, run_id)
                    await self._stream_response_to_file(resp, part)
            if location is not None:
                # Without the API key: the signature is in the URL.
                async with self._client.stream("GET", location) as resp:
                    refuse_second_redirect(resp)
                    if not resp.is_success:
                        raise APIError(resp.status_code, STORAGE_REFUSED)
                    expected = expected or resp.headers.get("x-checksum-sha256")
                    await self._stream_response_to_file(resp, part)
            return keep_if_verified(part, dest, expected)
        except httpx.HTTPError as exc:
            # Its text can hold the signed URL.
            raise APIError(0, f"Download failed: {type(exc).__name__}") from None
        finally:
            part.unlink(missing_ok=True)
