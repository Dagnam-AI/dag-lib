"""Model hub API v2."""

from __future__ import annotations

from pathlib import Path

import httpx

from dagnam._core.aio.base import redirect_location, refuse_second_redirect
from dagnam._core.aio.base_stream import aread_error_prefix
from dagnam._core.aio.dataset_upload import AsyncDatasetUploadMixin
from dagnam._core.client.common import raise_for_hub, response_json_object
from dagnam._core.client.dataset_upload import FileSource
from dagnam._core.client.hub import (
    TERMS_CHANGED,
    check_format,
    check_version,
    checked_update,
    download_targets,
    filters,
    model,
    staged,
    training_body,
    version_path,
)
from dagnam._core.exceptions import APIError, HubError, ResponseError
from dagnam._core.pagination import page_params
from dagnam._core.wire import v2
from dagnam._types import JsonObject, QueryParams, QueryValue


class AsyncHubMixin(AsyncDatasetUploadMixin):
    async def _hub(
        self,
        method: str,
        path: str,
        mid: str | None = None,
        *,
        params: QueryParams | None = None,
        body: JsonObject | None = None,
        keyed: bool = False,
    ) -> JsonObject:
        response = await self._request(
            method,
            path,
            params=params,
            json=body,
            raise_for=lambda r: raise_for_hub(r, mid),
            idempotent=keyed,  # only where the route honours Idempotency-Key
        )
        return {} if response.status_code == 204 else response_json_object(response)

    async def list_hub_models(self, **filter_params: QueryValue) -> JsonObject:
        return await self._hub("GET", v2("/hub/models"), params=filters(filter_params))

    async def get_hub_model(self, model_id: str) -> JsonObject:
        return await self._hub("GET", model(model_id), model_id)

    async def create_hub_model(self, payload: JsonObject) -> JsonObject:
        if "version" in payload:
            check_version(payload["version"])
        return await self._hub("POST", v2("/hub/models"), body=payload, keyed=True)

    async def update_hub_model(self, model_id: str, payload: JsonObject) -> JsonObject:
        return await self._hub("PATCH", model(model_id), model_id, body=checked_update(payload))

    async def delete_hub_model(self, model_id: str, *, draft_only: bool = False) -> None:
        await self._hub(
            "DELETE",
            model(model_id),
            model_id,
            params={"draft_only": "true"} if draft_only else None,
        )

    async def finalize_hub_model(self, model_id: str) -> JsonObject:
        return await self._hub("POST", model(model_id) + "/finalize", model_id)

    async def list_hub_model_files(
        self, model_id: str, version_id: str | None = None
    ) -> JsonObject:
        return await self._hub(
            "GET",
            model(model_id) + "/files",
            model_id,
            params={"version_id": version_id} if version_id else None,
        )

    async def upload_model_file(
        self, model_id: str, file_path: str, version_id: str | None = None
    ) -> JsonObject:
        check_format(file_path)
        source = FileSource(Path(file_path))
        return await self._upload_file(
            model(model_id) + "/files/uploads",
            source,
            {"filename": source.path.name, "size_bytes": len(source)},
            params={"version_id": version_id} if version_id else None,
            raise_for=lambda r: raise_for_hub(r, model_id),
        )

    async def add_file_from_training(
        self,
        model_id: str,
        job_id: str,
        *,
        artifact: str | None = None,
        checkpoint_id: str | None = None,
        version_id: str | None = None,
    ) -> JsonObject:
        return await self._hub(
            "POST",
            model(model_id) + "/files/from-training",
            model_id,
            body=training_body(job_id, artifact, checkpoint_id),
            params={"version_id": version_id} if version_id else None,
        )

    async def download_hub_model_files(
        self,
        model_id: str,
        dest_dir: str | Path,
        file_id: str | None = None,
        version_id: str | None = None,
    ) -> list[Path]:
        page = await self.list_hub_model_files(model_id, version_id)
        targets = download_targets(page, dest_dir, file_id)
        for fid, dest, checksum in targets:
            url = self.api_url + v2("/hub/models/{m}/files/{f}/content", m=model_id, f=fid)
            try:
                async with self._client.stream(
                    "GET", url, headers=await self._auth_headers()
                ) as response:
                    location = redirect_location(response, self.api_url)
                    if location is None:
                        if response.is_error:
                            raise_for_hub(await aread_error_prefix(response), model_id)
                        raise ResponseError(response.status_code, "Missing storage redirect")
                async with (
                    httpx.AsyncClient(timeout=self.timeout) as storage,
                    storage.stream("GET", location) as data,
                ):
                    refuse_second_redirect(data)
                    if data.status_code != 200:
                        raise APIError(data.status_code, "Storage download refused")
                    with staged(dest, checksum) as part:
                        await self._stream_response_to_file(data, part)
            except httpx.HTTPError:
                raise APIError(0, "Hub download interrupted") from None
        return [dest for _, dest, _ in targets]

    async def delete_hub_model_file(self, model_id: str, file_id: str) -> None:
        await self._hub("DELETE", v2("/hub/models/{m}/files/{f}", m=model_id, f=file_id), model_id)

    async def list_hub_model_versions(self, model_id: str) -> JsonObject:
        return await self._hub("GET", model(model_id) + "/versions", model_id)

    async def create_hub_model_version(self, model_id: str, payload: JsonObject) -> JsonObject:
        check_version(payload.get("version"))
        return await self._hub(
            "POST", model(model_id) + "/versions", model_id, body=payload, keyed=True
        )

    async def finalize_hub_model_version(self, model_id: str, version_id: str) -> JsonObject:
        return await self._hub("POST", version_path(model_id, version_id) + "/finalize", model_id)

    async def delete_hub_model_version(self, model_id: str, version_id: str) -> None:
        await self._hub("DELETE", version_path(model_id, version_id), model_id)

    async def link_hub_model_design(
        self, model_id: str, version_id: str, body: JsonObject
    ) -> JsonObject:
        return await self._hub(
            "PUT", version_path(model_id, version_id) + "/architecture", model_id, body=body
        )

    async def get_hub_model_architecture(self, model_id: str, version_id: str) -> JsonObject:
        return await self._hub(
            "GET", version_path(model_id, version_id) + "/architecture", model_id
        )

    async def list_hub_model_derivatives(
        self,
        model_id: str,
        *,
        stage: list[str] | None = None,
        cursor: str | None = None,
        limit: int = 20,
    ) -> JsonObject:
        params: dict[str, QueryValue] = dict(page_params(limit, cursor))
        if stage:
            params["stage"] = stage
        return await self._hub("GET", model(model_id) + "/derivatives", model_id, params=params)

    async def star_hub_model(self, model_id: str) -> None:
        await self._hub("POST", model(model_id) + "/star", model_id)

    async def unstar_hub_model(self, model_id: str) -> None:
        await self._hub("DELETE", model(model_id) + "/star", model_id)

    async def list_hub_model_reviews(
        self,
        model_id: str,
        *,
        cursor: str | None = None,
        limit: int = 20,
        sort_by: str | None = None,
    ) -> JsonObject:
        params = page_params(limit, cursor)
        if sort_by:
            params["sort_by"] = sort_by
        return await self._hub("GET", model(model_id) + "/reviews", model_id, params=params)

    async def add_hub_model_review(self, model_id: str, payload: JsonObject) -> JsonObject:
        return await self._hub("POST", model(model_id) + "/reviews", model_id, body=payload)

    async def list_hub_licenses(self) -> JsonObject:
        return await self._hub("GET", v2("/licences"))

    async def accept_hub_license(self, model_id: str, license: str, terms_sha256: str = "") -> None:
        body: JsonObject = {"accept": [{"licence": license, "terms_sha256": terms_sha256}]}
        try:
            await self._hub("POST", model(model_id) + "/licence-acceptance", model_id, body=body)
        except HubError as exc:
            if str(exc) != "accept":  # the field name the platform's 422 answers with
                raise
            raise HubError(TERMS_CHANGED) from exc

    async def use_hub_model_in_studio(
        self, model_id: str, payload: JsonObject | None = None
    ) -> JsonObject:
        return await self._hub(
            "POST", model(model_id) + "/use-in-studio", model_id, body=payload, keyed=True
        )

    async def list_hub_categories(self) -> JsonObject:
        return await self._hub("GET", v2("/hub/models/categories"))

    async def get_hub_featured(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        return await self._hub("GET", v2("/hub/models/featured"), params=page_params(limit, cursor))

    async def get_hub_trending(self, days: int = 7) -> JsonObject:
        return await self._hub("GET", v2("/hub/models/trending"), params={"days": days})

    async def list_hub_starred(
        self, sort_by: str = "date_starred", *, cursor: str | None = None, limit: int = 20
    ) -> JsonObject:
        return await self._hub(
            "GET",
            v2("/hub/models/starred"),
            params={"sort_by": sort_by, **page_params(limit, cursor)},
        )

    async def list_hub_drafts(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        return await self._hub("GET", v2("/hub/models/drafts"), params=page_params(limit, cursor))

    async def report_hub_model(
        self, model_id: str, reason: str, *, details: str, good_faith: bool
    ) -> JsonObject:
        return await self._hub(
            "POST",
            model(model_id) + "/report",
            model_id,
            body={"reason": reason, "details": details, "good_faith": good_faith},
            keyed=True,
        )
