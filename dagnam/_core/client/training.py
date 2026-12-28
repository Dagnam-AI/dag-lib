"""Synchronous training client methods."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from dagnam._core._resume import created_body
from dagnam._core.client.base import (
    DEFAULT_TIMEOUT,
    is_success_response,
    requests,
)
from dagnam._core.client.base_download import (
    ALLOW_REDIRECTS,
    is_redirect_response,
)
from dagnam._core.client.common import (
    ResponseLike,
    quote_path_segment,
    raise_for_checkpoint,
    raise_for_generic,
    raise_for_saved_model,
    raise_for_training_job,
    raise_for_training_state,
    requests_query_params,
    response_json_object,
    response_json_value,
)
from dagnam._core.client.compute import ComputeClientMixin
from dagnam._core.client.dataset_upload import fields
from dagnam._core.client.deployment_notes import keyed_run
from dagnam._core.client.predictions import STORAGE_REFUSED
from dagnam._core.exceptions import APIError, ResponseError, TrainingJobNotFoundError
from dagnam._core.lro import LongRunningOperation
from dagnam._types import JsonObject, JsonValue, QueryParams, QueryValue


def raise_for_run_archive(resp: ResponseLike, job_id: str) -> None:
    """The platform's refusal about a run's archive; its 404 does not say what is missing."""
    if resp.status_code == 404:
        raise APIError(
            404,
            f"No archive of training job '{job_id}': the job was not found, or it has none to"
            " give (never asked for, failed or expired).",
        )
    raise_for_generic(resp)


def archive_body(parts: Sequence[str] | None) -> JsonValue:
    """The body that asks for a run's ZIP: none without ``parts``; a bare string is one part."""
    if parts is None:
        return None
    return {"parts": [parts] if isinstance(parts, str) else list(parts)}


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
        idempotency_key: str | None = None,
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
            idempotency_key=idempotency_key,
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

    def restart_training_job(
        self, job_id: str, *, idempotency_key: str | None = None, **settings: JsonValue
    ) -> JsonObject:
        """Restart a terminal job. ``POST /v2/training/jobs/{id}/restart``.

        With no usable answer the error names the key that replays the call for 24 hours.
        """
        with keyed_run(idempotency_key) as key:
            return self._expect_object(
                self._training_request(
                    "POST",
                    f"/v2/training/jobs/{quote_path_segment(job_id)}/restart",
                    json_body=settings or None,
                    idempotent=True,
                    idempotency_key=key,
                    job_id=job_id,
                )
            )

    def pause_training_job(self, job_id: str) -> JsonObject:
        """Request a pause. The job may still be running when accepted."""
        return self._job_action(job_id, "pause", None)

    def resume_training_job(
        self, job_id: str, *, idempotency_key: str | None = None, **settings: JsonValue
    ) -> JsonObject:
        """Start a new job from the paused job's checkpoint (keyed as a restart is)."""
        with keyed_run(idempotency_key) as key:
            return self._job_action(job_id, "resume", settings, idempotency_key=key)

    def restore_from_checkpoint(
        self,
        job_id: str,
        checkpoint_id: str,
        *,
        idempotency_key: str | None = None,
        **settings: JsonValue,
    ) -> JsonObject:
        """Start a new job from a checkpoint (keyed as a restart is)."""
        with keyed_run(idempotency_key) as key:
            return self._job_action(
                job_id,
                f"checkpoints/{quote_path_segment(checkpoint_id)}/restore",
                settings,
                checkpoint_id,
                idempotency_key=key,
            )

    def _job_action(
        self,
        job_id: str,
        action: str,
        body: JsonObject | None,
        checkpoint_id: str | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> JsonObject:
        response = self._request(
            "POST",
            f"{self.api_url}/v2/training/jobs/{quote_path_segment(job_id)}/{action}",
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
            allow_redirects=ALLOW_REDIRECTS,
        )
        return response_json_object(response)

    def export_checkpoint(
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
        return self.restore_from_checkpoint(
            job_id,
            checkpoint_id,
            idempotency_key=idempotency_key,
            export_only=True,
            **fields(rate_id=rate_id, max_duration_seconds=max_duration_seconds),
            **settings,
        )

    def get_continue_quote(self, job_id: str) -> JsonObject:
        """What continuing a run costs per hour. ``GET .../continue-quote``."""
        return self._expect_object(
            self._training_request(
                "GET",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/continue-quote",
                job_id=job_id,
            )
        )

    def request_run_archive(self, job_id: str, parts: Sequence[str] | None = None) -> JsonObject:
        """Ask for a ZIP of a run's files. ``POST /v2/training/jobs/{id}/archive``.

        ``parts`` is sent as given; left out, no body is sent. Answers
        ``{id, status, size_bytes, created_at, expires_at, parts}``; it is made later.
        Sent once.
        """
        return self._expect_object(
            self._training_request(
                "POST",
                f"/v2/training/jobs/{quote_path_segment(job_id)}/archive",
                job_id=job_id,
                json_body=archive_body(parts),
            )
        )

    def get_run_archive(self, job_id: str) -> JsonObject:
        """The run's latest archive. ``GET /v2/training/jobs/{id}/archive``.

        ``status`` is ``pending``, ``processing``, ``completed`` or ``failed``.
        """
        response = self._request(
            "GET",
            f"{self.api_url}/v2/training/jobs/{quote_path_segment(job_id)}/archive",
            raise_for=lambda r: raise_for_run_archive(r, job_id),
            allow_redirects=ALLOW_REDIRECTS,
        )
        return response_json_object(response)

    def download_run_archive(self, job_id: str, dest_path: Path) -> Path:
        """Save the run's finished archive to ``dest_path``.

        ``GET /v2/training/jobs/{id}/archive/download``, a redirect to storage that is followed
        without the API key. ``dest_path`` changes only once the whole file is on disk.
        """
        resp = self._get_stream(
            f"{self.api_url}/v2/training/jobs/{quote_path_segment(job_id)}/archive/download"
        )
        try:
            if is_redirect_response(resp):
                resp = self._follow_one_redirect(resp)
                if not is_success_response(resp):
                    resp.close()
                    raise APIError(resp.status_code, STORAGE_REFUSED)
            elif not is_success_response(resp):
                _ = resp.content  # the (small) error body, for the mapper
                raise_for_run_archive(resp, job_id)
            resp.raw.enforce_content_length = True  # urllib3 1.x saves a cut-off body otherwise
            return self._stream_response_to_file(resp, Path(dest_path))
        except requests.RequestException as exc:
            # Its text can hold the signed URL.
            raise APIError(0, f"Download failed: {type(exc).__name__}") from None

    def save_model(self, job_id: str, *, wait: bool = True, timeout: float = 300) -> JsonObject:
        """Save a design run's model. ``POST /v2/training/jobs/{id}/model``.

        Answers ``{"version_id", "status": "verifying" | "ready"}`` and is idempotent by job, so
        ``wait`` repeats the POST until ``ready`` (:class:`LROTimeoutError` after ``timeout``).
        A refusal is a :class:`TrainingStateError` whose ``reason`` is ``not_a_design_run``,
        ``run_not_completed``, ``not_a_platform_run``, ``design_framework_unsupported``,
        ``no_final_model``, ``final_model_too_large``, ``design_unavailable``, ``checkpoint_gone``
        or ``model_check_failed`` (asking again then starts over).
        """
        operation = LongRunningOperation(
            poll=lambda: self._job_action(job_id, "model", {}),
            success_states={"ready"},
            failure_states=(),
            name=f"saving the model of job {job_id}",
        )
        if not wait:
            return dict(operation.status())
        return dict(operation.wait(timeout, sleep=self._sleep).result())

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
        tier that unlocks a strategy. A strategy that is ``False`` with no entry
        there is one no upgrade opens: its code is generated and downloaded only.
        The whole object is returned untouched.
        """
        return self._expect_object(self._training_request("GET", "/v2/training/allowed-strategies"))

    def get_training_code(self, job_id: str) -> JsonObject:
        """The code a run was made with, ``{files, ir}``. ``GET /v2/training/jobs/{id}/code``."""
        return self._expect_object(
            self._training_request(
                "GET", f"/v2/training/jobs/{quote_path_segment(job_id)}/code", job_id=job_id
            )
        )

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
