"""Synchronous training client methods."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from dagnam._core._resume import created_body
from dagnam._core.client.base import (
    DEFAULT_TIMEOUT,
    content_disposition_safe_name,
    requests,
)
from dagnam._core.client.base_download import (
    ALLOW_REDIRECTS,
)
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_checkpoint,
    raise_for_generic,
    raise_for_training_job,
    raise_for_training_state,
    requests_query_params,
    response_json_object,
    response_json_value,
)
from dagnam._core.client.compute import ComputeClientMixin
from dagnam._core.exceptions import ResponseError, TrainingJobNotFoundError
from dagnam._types import JsonObject, JsonValue, QueryParams, QueryValue


class TrainingClientMixin(ComputeClientMixin):
    """Training resource methods for DagnamClient."""

    def _training_request(
        self,
        method: str,
        path: str,
        *,
        job_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonValue = None,
        timeout: int = DEFAULT_TIMEOUT,
        idempotent: bool = False,
        read_back: Callable[[str], JsonObject] | None = None,
    ) -> JsonValue | str | None:
        """Issue an authenticated training-job request and decode the body.

        Maps 404 to :class:`TrainingJobNotFoundError` only when a ``job_id`` is
        supplied (collection routes have no job to miss); 401 to
        :class:`AuthError`; every other non-2xx to :class:`APIError` carrying the
        backend's detail message (e.g. tier-limit rejections on create).

        ``idempotent=True`` mints an ``Idempotency-Key`` for the POST so a
        transient failure retries into a server-side replay instead of creating
        a duplicate job (see the backend idempotency middleware).
        """
        url = f"{self.api_url}{path}"
        resp = self._request(
            method,
            url,
            raise_for=lambda r: raise_for_generic(
                r, TrainingJobNotFoundError if job_id else None, job_id
            ),
            params=requests_query_params(params),
            json=json_body,
            timeout=timeout,
            allow_redirects=ALLOW_REDIRECTS,
            idempotent=idempotent,
        )
        if not resp.content:
            return None
        try:
            value = response_json_value(resp)
        except ResponseError:
            return resp.text
        if read_back is not None and isinstance(value, dict):
            # A replay that dropped its body points at the job it made: read it.
            return created_body(resp, value, read_back)
        return value

    def create_training_job(self, payload: JsonObject) -> JsonObject:
        """Create a platform training job. ``POST /v2/training/jobs``."""
        return self._expect_object(
            self._training_request(
                "POST",
                "/v2/training/jobs",
                json_body=payload,
                idempotent=True,
                read_back=self.get_training_job,
            )
        )

    def get_training_job(self, job_id: str) -> JsonObject:
        """Fetch one training job. ``GET /v2/training/jobs/{id}``."""
        return self._expect_object(
            self._training_request(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}",
                job_id=job_id,
            )
        )

    def list_training_jobs(self, **filters: QueryValue) -> JsonObject:
        """List training jobs for the credential. ``GET /v2/training/jobs``."""
        return self._expect_object(
            self._training_request("GET", "/v2/training/jobs", params=filters)
        )

    def cancel_training_job(self, job_id: str) -> JsonObject:
        """Cancel a non-terminal job. ``POST /v2/training/jobs/{id}/cancel``."""
        return self._expect_object(
            self._training_request(
                "POST",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/cancel",
                job_id=job_id,
            )
        )

    def restart_training_job(self, job_id: str) -> JsonObject:
        """Restart a terminal job. ``POST /v2/training/jobs/{id}/restart``."""
        return self._expect_object(
            self._training_request(
                "POST",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/restart",
                idempotent=True,
                job_id=job_id,
            )
        )

    def pause_training_job(self, job_id: str) -> JsonObject:
        """Request a pause. The job may still be running when accepted."""
        return self._job_action(job_id, "pause", None)

    def resume_training_job(self, job_id: str, **settings: JsonValue) -> JsonObject:
        """Start a new job from the paused job's checkpoint."""
        return self._job_action(job_id, "resume", settings)

    def restore_from_checkpoint(
        self, job_id: str, checkpoint_id: str, **settings: JsonValue
    ) -> JsonObject:
        return self._job_action(
            job_id,
            f"checkpoints/{quote_path_segment(checkpoint_id)}/restore",
            settings,
            checkpoint_id,
        )

    def _job_action(
        self, job_id: str, action: str, body: JsonObject | None, checkpoint_id: str | None = None
    ) -> JsonObject:
        response = self._request(
            "POST",
            f"{self.api_url}/v2/training/jobs/{quote_path_segment(job_id)}/{action}",
            json=body,
            idempotent=body is not None,
            raise_for=lambda r: (
                raise_for_checkpoint(r, checkpoint_id or job_id)
                if r.status_code == 410
                else raise_for_training_state(r, job_id)
            ),
            allow_redirects=ALLOW_REDIRECTS,
        )
        return response_json_object(response)

    def estimate_training_resources(self, config: JsonObject) -> JsonObject:
        """Estimate compute cost for a training config.

        ``POST /v2/training/estimate-resources`` (a collection route: the
        body is a ``TrainingConfig`` dict and there is no job to miss).
        """
        return self._expect_object(
            self._training_request("POST", "/v2/training/estimate-resources", json_body=config)
        )

    def get_allowed_strategies(self) -> JsonObject:
        """List distribution strategies available to the credential.

        ``GET /v2/training/allowed-strategies`` returns a flat
        ``{strategy_label: available}`` map plus a registry-driven
        ``required_tiers`` ``{strategy_label: tier}`` entry naming the minimum
        tier that unlocks each *lockable* strategy (free strategies omitted).
        The whole object is returned untouched.
        """
        return self._expect_object(self._training_request("GET", "/v2/training/allowed-strategies"))

    def download_training_code(self, job_id: str, dest_dir: str | Path) -> Path:
        """Stream the generated training-code ZIP to a file inside ``dest_dir``.

        ``GET /api/v1/training/jobs/{id}/download-code``. The saved filename is
        taken from the response's ``Content-Disposition`` header and reduced to
        a bare basename (see ``content_disposition_safe_name``), so a hostile or
        malformed header can never write outside ``dest_dir``. The body is
        streamed straight to disk, never buffered in memory.
        """
        url = f"{self.api_url}/api/v1/training/jobs/{quote_path_segment(job_id)}/download-code"
        resp = self._get_stream(url)
        raise_for_generic(resp, TrainingJobNotFoundError, job_id)
        name = content_disposition_safe_name(
            resp.headers.get("Content-Disposition"), default=f"{job_id}-code.zip"
        )
        return self._stream_response_to_file(resp, Path(dest_dir) / name)

    def download_dag(self, job_id: str, dest_dir: str | Path) -> Path:
        """Stream a job's DAG JSON to a file inside ``dest_dir``.

        ``GET /api/v1/training/jobs/{id}/dag``. Mirrors
        :meth:`download_training_code`: the filename comes from the
        ``Content-Disposition`` header, reduced to a bare basename.
        """
        url = f"{self.api_url}/api/v1/training/jobs/{quote_path_segment(job_id)}/dag"
        resp = self._get_stream(url)
        raise_for_generic(resp, TrainingJobNotFoundError, job_id)
        name = content_disposition_safe_name(
            resp.headers.get("Content-Disposition"), default=f"{job_id}-dag.json"
        )
        return self._stream_response_to_file(resp, Path(dest_dir) / name)

    def bulk_delete_training_jobs(self, job_ids: list[str]) -> JsonObject:
        """Delete multiple jobs. ``POST /v2/training/jobs/delete``."""
        return self._expect_object(
            self._training_request(
                "POST",
                "/v2/training/jobs/delete",
                json_body={"job_ids": [str(job_id) for job_id in job_ids]},
            )
        )

    def get_training_logs(self, job_id: str, **filters: QueryValue) -> JsonObject:
        """Fetch paginated training logs for one job."""
        return self._expect_object(
            self._training_request(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/logs",
                job_id=job_id,
                params=filters,
            )
        )

    def get_training_metrics(self, job_id: str, **filters: QueryValue) -> JsonObject:
        """Fetch paginated training metrics for one job."""
        return self._expect_object(
            self._training_request(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/metrics",
                job_id=job_id,
                params=filters,
            )
        )

    def get_training_metrics_summary(self, job_id: str) -> JsonObject:
        """Fetch aggregate training metrics for one job."""
        return self._expect_object(
            self._training_request(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/metrics/summary",
                job_id=job_id,
            )
        )

    def open_training_stream(
        self, job_id: str, last_event_id: str | None = None
    ) -> requests.Response:
        """Open an authenticated event stream. The caller closes the response."""
        return self._open_sse(
            "GET",
            f"/v2/training/jobs/{quote_path_segment(job_id)}/events",
            raise_for=lambda r: raise_for_training_job(r, job_id),
            last_event_id=last_event_id,
        )
