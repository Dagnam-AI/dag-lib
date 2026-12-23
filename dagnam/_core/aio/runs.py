"""Run-token reports and presigned storage uploads."""

from __future__ import annotations

from pathlib import Path

from dagnam._core.aio.training import AsyncTrainingMixin
from dagnam._core.aio.transfer import asend
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_training_job,
    raise_for_training_state,
    response_json_object,
)
from dagnam._core.exceptions import ResponseError
from dagnam._core.run_wire import (
    CheckpointBody,
    RunCredential,
    accumulate,
    artifact_body,
    batches,
    ending,
    signed_parts,
)
from dagnam._core.transfer import Presigned, Source, parse_ticket
from dagnam._types import JsonObject, JsonValue


class AsyncRunsClientMixin(RunCredential, AsyncTrainingMixin):
    async def register_local_run(
        self,
        *,
        project_id: str,
        framework: str,
        config: JsonObject,
        max_duration_seconds: int | None = None,
    ) -> JsonObject:
        """Create a local-execution run that is never enqueued remotely."""
        payload: JsonObject = {
            "project_id": str(project_id),
            "framework": framework,
            "execution_mode": "local",
            "config": config,
        }
        if max_duration_seconds is not None:
            payload["max_duration_seconds"] = max_duration_seconds
        return await self.create_training_job(payload)

    async def mint_run_token(self, job_id: str) -> JsonObject:
        response = await self._request(
            "POST",
            f"/v2/training/jobs/{quote_path_segment(job_id)}/run-token",
            raise_for=lambda r: raise_for_training_job(r, job_id),
        )
        result = response_json_object(response)
        token = result.get("token")
        if not isinstance(token, str):
            raise ResponseError(200, "Missing run token")
        self.bind_run_token(job_id, token)
        return result

    async def _report(self, job_id: str, path: str, body: JsonObject | None = None) -> JsonObject:
        response = await self._request(
            "GET" if body is None else "POST",
            f"/v2/training/jobs/{quote_path_segment(job_id)}/run/{path}",
            headers=self.run_headers(job_id),
            json=body,
            raise_for=lambda r: raise_for_training_state(r, job_id),
        )
        return response_json_object(response)

    async def get_run_inputs(self, job_id: str) -> JsonObject:
        return await self._report(job_id, "inputs")

    async def upload_training_events(
        self, job_id: str, events: list[dict], *, source: dict | None = None
    ) -> dict:
        result = None
        for payload in batches(events, source, self._instance):
            result = accumulate(result, await self._report(job_id, "events", payload))
        return result if result is not None else {"accepted": 0, "duplicates": 0}

    async def end_run(
        self, job_id: str, *, status: str, error: str | None = None, exit_code: int = 1
    ) -> JsonObject:
        return await self._report(job_id, "end", ending(status, error, exit_code))

    async def post_evaluation_results(self, job_id: str, results: list[JsonObject]) -> JsonObject:
        return await self._report(
            job_id, "evaluation-results", {"results": list[JsonValue](results)}
        )

    async def _transfer(
        self, job_id: str, resource: str, reserved: JsonObject, body: Source
    ) -> tuple[str, JsonObject]:
        ticket = parse_ticket(reserved)
        upload = quote_path_segment(ticket.upload_id)

        async def parts(numbers: list[int]) -> list[tuple[int, Presigned]]:
            return signed_parts(
                await self._report(
                    job_id, f"{resource}/{upload}/parts", {"part_numbers": list[JsonValue](numbers)}
                )
            )

        rows = await asend(ticket, body, api_url=self.api_url, request_parts=parts)
        return ticket.upload_id, {"parts": list[JsonValue](rows)}

    async def push_checkpoint(
        self, job_id: str, body: Source, *, epoch: int, step: int, name: str
    ) -> JsonObject:
        stream = CheckpointBody(body)
        reserved = await self._report(
            job_id,
            "checkpoints",
            {"epoch": epoch, "step": step, "name": name, "size_bytes": len(stream)},
        )
        upload, completion = await self._transfer(job_id, "checkpoints", reserved, stream)
        result = await self._report(
            job_id, f"checkpoints/{quote_path_segment(upload)}/complete", completion
        )
        return {
            "checkpoint_id": result.get("id"),
            "epoch": epoch,
            "step": step,
            "size_bytes": len(stream),
            "sha256": stream.digest.hexdigest(),
        }

    async def initiate_run_artifacts(self, job_id: str, payload: JsonObject) -> JsonObject:
        return await self._report(job_id, "artifacts", payload)

    async def upload_run_artifact(
        self, job_id: str, file_path: Path, *, name: str, sha256: str
    ) -> JsonObject:
        """Send one file of the run's model as its artifact of type ``name``."""
        body = artifact_body(file_path)
        reserved = await self.initiate_run_artifacts(
            job_id, {"name": name, "size_bytes": len(body), "sha256": sha256}
        )
        upload, completion = await self._transfer(job_id, "artifacts", reserved, body)
        return await self.complete_run_artifact(job_id, upload, completion)

    async def complete_run_artifact(
        self, job_id: str, upload_id: str, payload: JsonObject
    ) -> JsonObject:
        return await self._report(
            job_id, f"artifacts/{quote_path_segment(upload_id)}/complete", payload
        )

    async def finalize_run_artifacts(self, job_id: str) -> JsonObject:
        return await self._report(job_id, "artifacts:finalize", {})
