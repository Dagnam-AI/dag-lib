"""Async model registry client methods (API v2)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import httpx

from dagnam._core.aio.base import redirect_location, refuse_second_redirect
from dagnam._core.aio.base_stream import aread_error_prefix
from dagnam._core.aio.dataset_upload import AsyncDatasetUploadMixin
from dagnam._core.client.common import raise_for_model, raise_for_purge, response_json_object
from dagnam._core.client.dataset_upload import FileSource
from dagnam._core.client.hub import TERMS_CHANGED
from dagnam._core.client.models import (
    artifact_reservation,
    check_artifact_format,
    entry_path,
    license_subject,
    version_path,
)
from dagnam._core.exceptions import APIError, ModelError, ResponseError
from dagnam._core.pagination import page_params
from dagnam._core.wire import v2
from dagnam._types import JsonObject, QueryParams, QueryValue


class AsyncModelsMixin(AsyncDatasetUploadMixin):
    """Async model registry resource methods."""

    async def _registry(
        self,
        method: str,
        path: str,
        *,
        model_id: str | None = None,
        params: QueryParams | None = None,
        body: JsonObject | None = None,
        keyed: bool = False,
        raise_for: Callable[[httpx.Response], None] | None = None,
    ) -> JsonObject:
        response = await self._request(
            method,
            path,
            params=params,
            json=body,
            raise_for=raise_for or (lambda r: raise_for_model(r, model_id)),
            idempotent=keyed,  # only where the route honours Idempotency-Key
        )
        return {} if response.status_code == 204 else response_json_object(response)

    # ---------------------------------------------------------------- entries

    async def create_model_entry(self, payload: JsonObject) -> JsonObject:
        return await self._registry("POST", v2("/registry/models"), body=payload, keyed=True)

    async def get_model_entry(self, model_id: str) -> JsonObject:
        return await self._registry("GET", entry_path(model_id), model_id=model_id)

    async def list_model_entries(self, **filter_params: QueryValue) -> JsonObject:
        """One page. Filters: ``search``, ``visibility``, ``sort_by``, ``order``, ``cursor``, ``limit``."""
        # httpx sends ``None`` as an empty value, which the server refuses as a cursor.
        params = {key: value for key, value in filter_params.items() if value is not None}
        return await self._registry("GET", v2("/registry/models"), params=params)

    async def update_model_entry(self, model_id: str, payload: JsonObject) -> JsonObject:
        return await self._registry("PATCH", entry_path(model_id), model_id=model_id, body=payload)

    async def delete_model_entry(self, model_id: str) -> None:
        await self._registry("DELETE", entry_path(model_id), model_id=model_id)

    # --------------------------------------------------------------- versions

    async def create_model_version(self, model_id: str, payload: JsonObject) -> JsonObject:
        return await self._registry(
            "POST",
            entry_path(model_id) + "/versions",
            model_id=model_id,
            body=payload,
            keyed=True,
        )

    async def list_model_versions(
        self, model_id: str, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        return await self._registry(
            "GET",
            entry_path(model_id) + "/versions",
            model_id=model_id,
            params=page_params(limit, cursor),
        )

    async def get_model_version(self, version_id: str) -> JsonObject:
        return await self._registry("GET", version_path(version_id), model_id=version_id)

    async def purge_model_version(self, version_id: str) -> JsonObject | None:
        """``DELETE /v2/registry/versions/{id}``: this one version's weights, never its entry."""
        answer = await self._registry(
            "DELETE",
            version_path(version_id),
            model_id=version_id,
            raise_for=lambda r: raise_for_purge(r, version_id),
        )
        return answer or None

    async def get_model_version_lineage(self, version_id: str) -> JsonObject:
        return await self._registry(
            "GET", version_path(version_id) + "/lineage", model_id=version_id
        )

    async def finalize_model_version(self, version_id: str) -> JsonObject:
        return await self._registry(
            "POST", version_path(version_id) + "/finalize", model_id=version_id
        )

    async def get_task_contract(self, key: str, version: str) -> JsonObject:
        return await self._registry(
            "GET", v2("/registry/task-contracts/{k}/versions/{v}", k=key, v=version)
        )

    # -------------------------------------------------------------- artifacts

    async def list_model_version_artifacts(self, version_id: str) -> JsonObject:
        return await self._registry(
            "GET", version_path(version_id) + "/artifacts", model_id=version_id
        )

    async def upload_model_artifact(
        self, version_id: str, file_path: str | Path, *, artifact_type: str, logical_key: str
    ) -> JsonObject:
        """Reserve, send to storage and complete one artifact; it is ``pending`` until verified."""
        check_artifact_format(file_path)
        source = FileSource(Path(file_path))
        # Off the event loop: the declaration hashes the whole file.
        declared = await asyncio.to_thread(artifact_reservation, source, artifact_type, logical_key)
        return await self._upload_file(
            version_path(version_id) + "/artifacts/uploads",
            source,
            declared,
            raise_for=lambda r: raise_for_model(r, version_id),
        )

    async def download_model_artifact(
        self, version_id: str, artifact_id: str, dest_path: Path
    ) -> Path:
        """Async mirror of ``ModelsClientMixin.download_model_artifact_stream``."""
        url = self.api_url + v2(
            "/registry/versions/{v}/artifacts/{a}/content", v=version_id, a=artifact_id
        )
        try:
            async with self._client.stream(
                "GET", url, headers=await self._auth_headers()
            ) as response:
                location = redirect_location(response, self.api_url)
                if location is None:
                    if response.status_code >= 400:
                        raise_for_model(await aread_error_prefix(response), artifact_id)
                    raise ResponseError(response.status_code, "Missing storage redirect")
            async with (
                httpx.AsyncClient(timeout=self.timeout) as storage,
                storage.stream("GET", location) as data,
            ):
                refuse_second_redirect(data)
                if data.status_code != 200:
                    raise APIError(data.status_code, "Storage download refused")
                await self._stream_response_to_file(data, Path(dest_path))
        except httpx.HTTPError:
            raise APIError(0, "Artifact download interrupted") from None
        return Path(dest_path)

    # --------------------------------------------------------------- licenses

    async def recorded_license_terms(
        self, *, catalog_entry_id: str | None = None, version_id: str | None = None
    ) -> JsonObject:
        subject = license_subject(catalog_entry_id, version_id)
        return await self._registry("GET", v2("/registry/licence-terms"), params=dict(subject))

    async def accept_recorded_license(
        self,
        license: str,
        *,
        catalog_entry_id: str | None = None,
        version_id: str | None = None,
        terms_sha256: str = "",
    ) -> None:
        body: JsonObject = dict(license_subject(catalog_entry_id, version_id))
        body["accept"] = [{"licence": license, "terms_sha256": terms_sha256}]
        try:
            await self._registry("POST", v2("/registry/licence-acceptance"), body=body)
        except ModelError as exc:
            if str(exc) != "accept":  # the field name the platform's 422 answers with
                raise
            raise ModelError(TERMS_CHANGED) from exc
