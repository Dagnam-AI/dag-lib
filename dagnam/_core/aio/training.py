"""Async training jobs and event streams."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
import time

import httpx
from httpx_sse import EventSource

from dagnam._core.aio.base import redirect_location, refuse_second_redirect
from dagnam._core.aio.compute import AsyncComputeMixin
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_checkpoint,
    raise_for_generic,
    raise_for_saved_model,
    raise_for_training_job,
    raise_for_training_state,
    response_json_object,
    response_json_value,
)
from dagnam._core.client.dataset_upload import fields
from dagnam._core.client.deployment_notes import keyed_run
from dagnam._core.client.predictions import STORAGE_REFUSED
from dagnam._core.client.training import raise_for_run_archive
from dagnam._core.exceptions import (
    APIError,
    LROTimeoutError,
    ResponseError,
    TrainingJobNotFoundError,
)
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
        idempotency_key: str | None = None,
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
            idempotency_key=idempotency_key,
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

    async def restart_training_job(
        self, job_id: str, *, idempotency_key: str | None = None, **settings: JsonValue
    ) -> JsonObject:
        """Restart a terminal job. ``POST /v2/training/jobs/{id}/restart``."""
        with keyed_run(idempotency_key) as key:
            return ensure_json_object(
                await self._training_req(
                    "POST",
                    f"/v2/training/jobs/{quote_path_segment(job_id)}/restart",
                    json_body=settings or None,
                    idempotent=True,
                    idempotency_key=key,
                    job_id=job_id,
                )
            )

    async def pause_training_job(self, job_id: str) -> JsonObject:
        """Request a pause. The job may still be running when accepted."""
        return await self._job_action(job_id, "pause", None)

    async def resume_training_job(
        self, job_id: str, *, idempotency_key: str | None = None, **settings: JsonValue
    ) -> JsonObject:
        """Start a new job from the paused job's checkpoint (keyed as a restart is)."""
        with keyed_run(idempotency_key) as key:
            return await self._job_action(job_id, "resume", settings, idempotency_key=key)

    async def restore_from_checkpoint(
        self,
        job_id: str,
        checkpoint_id: str,
        *,
        idempotency_key: str | None = None,
        **settings: JsonValue,
    ) -> JsonObject:
        """Start a new job from a checkpoint (keyed as a restart is)."""
        with keyed_run(idempotency_key) as key:
            return await self._job_action(
                job_id,
                f"checkpoints/{quote_path_segment(checkpoint_id)}/restore",
                settings,
                checkpoint_id,
                idempotency_key=key,
            )

    async def _job_action(
        self,
        job_id: str,
        action: str,
        body: JsonObject | None,
        checkpoint_id: str | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> JsonObject:
        response = await self._request(
            "POST",
            f"/v2/training/jobs/{quote_path_segment(job_id)}/{action}",
            json=body,
            idempotent=body is not None,
            idempotency_key=idempotency_key,
            raise_for=lambda r: (
                raise_for_saved_model(r, job_id)
                if action == "model"
                else raise_for_checkpoint(r, checkpoint_id or job_id)
                if r.status_code == 410
                else raise_for_training_state(r, job_id)
            ),
        )
        return response_json_object(response)

    async def export_checkpoint(
        self,
        job_id: str,
        checkpoint_id: str,
        *,
        rate_id: str | None = None,
        max_duration_seconds: int | None = None,
        idempotency_key: str | None = None,
        **settings: JsonValue,
    ) -> JsonObject:
        """Start a run that only turns a checkpoint into a final model. **Costs credits.**

        ``POST /v2/training/jobs/{id}/checkpoints/{checkpoint}/restore`` with
        ``export_only``. ``rate_id`` is the price of :meth:`get_continue_quote`; a
        different one in force is refused with :class:`~dagnam.PriceChangedError`.
        """
        return await self.restore_from_checkpoint(
            job_id,
            checkpoint_id,
            idempotency_key=idempotency_key,
            export_only=True,
            **fields(rate_id=rate_id, max_duration_seconds=max_duration_seconds),
            **settings,
        )

    async def get_continue_quote(self, job_id: str) -> JsonObject:
        """What continuing a run costs per hour. ``GET .../continue-quote``."""
        return ensure_json_object(
            await self._training_req(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/continue-quote",
                job_id=job_id,
            )
        )

    async def request_run_archive(
        self, job_id: str, parts: Sequence[str] | None = None
    ) -> JsonObject:
        """Ask for a ZIP of a run's files. ``POST /v2/training/jobs/{id}/archive``.

        ``parts`` is sent as given; left out, no body is sent. Answers
        ``{id, status, size_bytes, created_at, expires_at, parts}``; it is made later.
        Sent once.
        """
        return ensure_json_object(
            await self._training_req(
                "POST",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/archive",
                job_id=job_id,
                json_body=None if parts is None else {"parts": list(parts)},
            )
        )

    async def get_run_archive(self, job_id: str) -> JsonObject:
        """The run's latest archive. ``GET /v2/training/jobs/{id}/archive``.

        ``status`` is ``pending``, ``processing``, ``completed`` or ``failed``.
        """
        response = await self._request(
            "GET",
            f"/v2/training/jobs/{quote_path_segment(job_id)}/archive",
            raise_for=lambda r: raise_for_run_archive(r, job_id),
        )
        return response_json_object(response)

    async def download_run_archive(self, job_id: str, dest_path: Path) -> Path:
        """Save the run's finished archive to ``dest_path`` (as the sync client does)."""
        url = f"{self.api_url}/v2/training/jobs/{quote_path_segment(job_id)}/archive/download"
        dest = Path(dest_path)
        try:
            async with self._client.stream("GET", url, headers=await self._auth_headers()) as resp:
                location = redirect_location(resp, self.api_url)
                if location is None:
                    if not resp.is_success:
                        await resp.aread()  # the error body, for the mapper
                        raise_for_run_archive(resp, job_id)
                    await self._stream_response_to_file(resp, dest)
            if location is not None:
                # Without the API key: the signature is in the URL.
                async with self._client.stream("GET", location) as resp:
                    refuse_second_redirect(resp)
                    if not resp.is_success:
                        raise APIError(resp.status_code, STORAGE_REFUSED)
                    await self._stream_response_to_file(resp, dest)
        except httpx.HTTPError as exc:
            # Its text can hold the signed URL.
            raise APIError(0, f"Download failed: {type(exc).__name__}") from None
        return dest

    async def save_model(
        self, job_id: str, *, wait: bool = True, timeout: float = 300
    ) -> JsonObject:
        """Save a design run's model; ``wait`` repeats until ``ready`` (see the sync client)."""
        deadline = time.monotonic() + timeout
        delay = 2.0
        while True:
            saved = await self._job_action(job_id, "model", {})
            if not wait or saved.get("status") == "ready":
                return saved
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LROTimeoutError(
                    f"saving the model of job {job_id} was not ready within {timeout:.1f}s"
                )
            await self._async_sleep(min(delay, remaining))
            delay = min(10.0, delay * 2)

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
        tier that unlocks a strategy. A strategy that is ``False`` with no entry
        there is one no upgrade opens: its code is generated and downloaded only.
        The whole object is returned untouched.
        """
        return ensure_json_object(
            await self._training_req("GET", "/v2/training/allowed-strategies")
        )

    async def get_training_code(self, job_id: str) -> JsonObject:
        """The code a run was made with, ``{files, ir}``. ``GET /v2/training/jobs/{id}/code``."""
        return ensure_json_object(
            await self._training_req(
                "GET", f"/v2/training/jobs/{quote_path_segment(job_id)}/code", job_id=job_id
            )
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
