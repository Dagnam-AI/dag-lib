"""Async training jobs and event streams."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
from httpx_sse import EventSource

from dagnam._core.aio.base import content_disposition_safe_name
from dagnam._core.aio.compute import AsyncComputeMixin
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_checkpoint,
    raise_for_generic,
    raise_for_training_job,
    raise_for_training_state,
    response_json_object,
    response_json_value,
)
from dagnam._core.exceptions import APIError, ResponseError, TrainingJobNotFoundError
from dagnam._core.sse import (
    TERMINAL_TRAINING_EVENTS,
    SSEEvent,
    aiter_with_reconnect,
    parse_raw_event,
)
from dagnam._types import (
    JsonObject,
    JsonValue,
    QueryParams,
    QueryValue,
    ensure_json_object,
)


class AsyncTrainingMixin(AsyncComputeMixin):
    """Async Training resource methods for AsyncDagnamClient."""

    async def _training_req(
        self,
        method: str,
        path: str,
        *,
        job_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonValue = None,
        idempotent: bool = False,
    ) -> JsonValue | str | None:
        """Issue an authenticated training request and decode the body.

        Maps 404 to :class:`TrainingJobNotFoundError` only when a ``job_id`` is
        supplied (collection routes have no job to miss); other non-2xx codes are
        mapped by :func:`raise_for_generic` (401 → auth, 402/413 → quota, else
        :class:`APIError` carrying the backend detail).

        ``idempotent=True`` mints an ``Idempotency-Key`` so a transient failure
        on a create POST retries into a server-side replay, mirroring the sync
        client.
        """
        resp = await self._request(
            method,
            path,
            params=params,
            json=json_body,
            raise_for=lambda r: raise_for_generic(
                r, TrainingJobNotFoundError if job_id else None, job_id
            ),
            idempotent=idempotent,
        )
        if not resp.content:
            return None
        try:
            return response_json_value(resp)
        except ResponseError:
            return resp.text

    async def create_training_job(self, payload: JsonObject) -> JsonObject:
        """Create a platform training job. ``POST /v2/training/jobs``."""
        return ensure_json_object(
            await self._training_req(
                "POST", "/v2/training/jobs", json_body=payload, idempotent=True
            )
        )

    async def get_training_job(self, job_id: str) -> JsonObject:
        """Fetch one training job. ``GET /v2/training/jobs/{id}``."""
        return ensure_json_object(
            await self._training_req(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}",
                job_id=job_id,
            )
        )

    async def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        """List training jobs for the credential. ``GET /v2/training/jobs``."""
        return ensure_json_object(
            await self._training_req("GET", "/v2/training/jobs", params=filters)
        )

    async def cancel_training_job(self, job_id: str) -> JsonObject:
        """Cancel a non-terminal job. ``POST /v2/training/jobs/{id}/cancel``."""
        return ensure_json_object(
            await self._training_req(
                "POST",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/cancel",
                job_id=job_id,
            )
        )

    async def restart_training_job(self, job_id: str) -> JsonObject:
        """Restart a terminal job. ``POST /v2/training/jobs/{id}/restart``."""
        return ensure_json_object(
            await self._training_req(
                "POST",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/restart",
                idempotent=True,
                job_id=job_id,
            )
        )

    async def pause_training_job(self, job_id: str) -> JsonObject:
        """Request a pause. The job may still be running when accepted."""
        return await self._job_action(job_id, "pause", None)

    async def resume_training_job(self, job_id: str, **settings: JsonValue) -> JsonObject:
        """Start a new job from the paused job's checkpoint."""
        return await self._job_action(job_id, "resume", settings)

    async def restore_from_checkpoint(
        self, job_id: str, checkpoint_id: str, **settings: JsonValue
    ) -> JsonObject:
        return await self._job_action(
            job_id,
            f"checkpoints/{quote_path_segment(checkpoint_id)}/restore",
            settings,
            checkpoint_id,
        )

    async def _job_action(
        self, job_id: str, action: str, body: JsonObject | None, checkpoint_id: str | None = None
    ) -> JsonObject:
        response = await self._request(
            "POST",
            f"/v2/training/jobs/{quote_path_segment(job_id)}/{action}",
            json=body,
            idempotent=body is not None,
            raise_for=lambda r: (
                raise_for_checkpoint(r, checkpoint_id or job_id)
                if r.status_code == 410
                else raise_for_training_state(r, job_id)
            ),
        )
        return response_json_object(response)

    async def estimate_training_resources(self, config: JsonObject) -> JsonObject:
        """Estimate compute cost for a training config.

        ``POST /v2/training/estimate-resources`` (a collection route: the
        body is a ``TrainingConfig`` dict and there is no job to miss).
        """
        return ensure_json_object(
            await self._training_req("POST", "/v2/training/estimate-resources", json_body=config)
        )

    async def get_allowed_strategies(self) -> JsonObject:
        """List distribution strategies available to the credential.

        ``GET /v2/training/allowed-strategies`` returns a flat
        ``{strategy_label: available}`` map plus a registry-driven
        ``required_tiers`` ``{strategy_label: tier}`` entry naming the minimum
        tier that unlocks each *lockable* strategy (free strategies omitted).
        The whole object is returned untouched.
        """
        return ensure_json_object(
            await self._training_req("GET", "/v2/training/allowed-strategies")
        )

    async def _stream_training_download(
        self, url: str, dest_dir: str | Path, *, job_id: str, default: str
    ) -> Path:
        """Stream a job download to a basename-only file inside ``dest_dir``.

        Shared by :meth:`download_training_code` and :meth:`download_dag`: maps a
        404 to :class:`TrainingJobNotFoundError`, reduces the
        ``Content-Disposition`` filename to a bare basename so a hostile header
        can never escape ``dest_dir``, and streams the body chunk by chunk.
        """
        try:
            async with self._client.stream("GET", url, headers=self._headers()) as resp:
                if not resp.is_success:
                    await resp.aread()  # populate the body for the error message
                    raise_for_generic(resp, TrainingJobNotFoundError, job_id)
                name = content_disposition_safe_name(
                    resp.headers.get("content-disposition"), default=default
                )
                dest = Path(dest_dir) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as fh:
                    async for chunk in resp.aiter_bytes():
                        fh.write(chunk)
                return dest
        except httpx.ConnectError as exc:
            raise APIError(0, f"Connection failed: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise APIError(0, f"Request timed out: {exc}") from exc

    async def download_training_code(self, job_id: str, dest_dir: str | Path) -> Path:
        """Stream the generated training-code ZIP to a file inside ``dest_dir``.

        ``GET /api/v1/training/jobs/{id}/download-code``. Async mirror of the
        sync ``download_training_code``.
        """
        url = f"{self.api_url}/api/v1/training/jobs/{quote_path_segment(job_id)}/download-code"
        return await self._stream_training_download(
            url, dest_dir, job_id=job_id, default=f"{job_id}-code.zip"
        )

    async def download_dag(self, job_id: str, dest_dir: str | Path) -> Path:
        """Stream a job's DAG JSON to a file inside ``dest_dir``.

        ``GET /api/v1/training/jobs/{id}/dag``. Async mirror of the sync
        ``download_dag``.
        """
        url = f"{self.api_url}/api/v1/training/jobs/{quote_path_segment(job_id)}/dag"
        return await self._stream_training_download(
            url, dest_dir, job_id=job_id, default=f"{job_id}-dag.json"
        )

    async def bulk_delete_training_jobs(self, job_ids: list[str]) -> JsonObject:
        """Delete multiple jobs. ``POST /v2/training/jobs/delete``."""
        return ensure_json_object(
            await self._training_req(
                "POST",
                "/v2/training/jobs/delete",
                json_body={"job_ids": [str(job_id) for job_id in job_ids]},
            )
        )

    async def get_training_logs(self, job_id: str, **filters: QueryValue) -> JsonObject:
        """Fetch paginated training logs for one job."""
        return ensure_json_object(
            await self._training_req(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/logs",
                job_id=job_id,
                params=filters,
            )
        )

    async def get_training_metrics(self, job_id: str, **filters: QueryValue) -> JsonObject:
        """Fetch paginated training metrics for one job."""
        return ensure_json_object(
            await self._training_req(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/metrics",
                job_id=job_id,
                params=filters,
            )
        )

    async def get_training_metrics_summary(self, job_id: str) -> JsonObject:
        """Fetch aggregate training metrics for one job."""
        return ensure_json_object(
            await self._training_req(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/metrics/summary",
                job_id=job_id,
            )
        )

    async def _open_training_stream(
        self, job_id: str, cursor: str | None
    ) -> AsyncIterator[SSEEvent]:
        async with self._open_sse(
            "GET",
            f"/v2/training/jobs/{quote_path_segment(job_id)}/events",
            raise_for=lambda r: raise_for_training_job(r, job_id),
            last_event_id=cursor,
        ) as response:
            async for event in EventSource(response).aiter_sse():
                yield parse_raw_event(event)

    def stream_training_events(
        self, job_id: str, last_event_id: str | None = None
    ) -> AsyncIterator[SSEEvent]:
        """Yield parsed SSE events for a training job, reconnecting transparently.

        A reconnect sends the last event id and uses the same account credential.
        """
        return aiter_with_reconnect(
            lambda cursor: self._open_training_stream(job_id, cursor),
            terminal_events=TERMINAL_TRAINING_EVENTS,
            transient_errors=(httpx.TransportError, ConnectionError, OSError),
            resource_label=f"training stream {job_id}",
            last_event_id=last_event_id,
        )
