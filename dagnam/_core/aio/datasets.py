"""Dataset catalogue, metadata and resumable downloads."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from dagnam._core.aio.base import (
    parse_content_disposition_filename,
    redirect_location,
    refuse_second_redirect,
)
from dagnam._core.aio.dataset_operations import AsyncDatasetOperationsMixin
from dagnam._core.aio.dataset_upload import AsyncDatasetUploadMixin
from dagnam._core.client.base import safe_download_basename
from dagnam._core.client.base_download import resolve_max_download_bytes
from dagnam._core.client.common import raise_for_dataset
from dagnam._core.client.dataset_upload import fields
from dagnam._core.client.datasets import check_resumed, range_total
from dagnam._core.exceptions import APIError, DownloadTooLargeError
from dagnam._core.files import open_partial, resume_size
from dagnam._core.pagination import page_params
from dagnam._core.transfer import is_safe_target
from dagnam._core.wire import v2
from dagnam._types import JsonObject, JsonValue


async def _append(response: httpx.Response, partial: Path) -> None:
    """Add the body to ``partial``, bounded over what it already holds."""
    limit = resolve_max_download_bytes()
    try:
        with open_partial(partial) as file:
            if file.tell() + int(response.headers.get("content-length", 0)) > limit:
                raise DownloadTooLargeError(0, "Download exceeds byte limit")
            async for chunk in response.aiter_bytes():
                if file.tell() + len(chunk) > limit:
                    raise DownloadTooLargeError(0, "Download exceeds byte limit")
                file.write(chunk)
    except DownloadTooLargeError:
        await asyncio.to_thread(partial.unlink, missing_ok=True)
        raise


class AsyncDatasetsMixin(AsyncDatasetOperationsMixin, AsyncDatasetUploadMixin):
    async def list_datasets(
        self,
        *,
        scope: str = "all",
        source_type: str | None = None,
        dataset_type: str | None = None,
        format: str | None = None,
        analysis_status: str | None = None,
        search: str | None = None,
        sort_by: str | None = None,
        order: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> JsonObject:
        params = page_params(limit, cursor)
        filters = {
            "scope": scope,
            "source_type": source_type,
            "dataset_type": dataset_type,
            "format": format,
            "analysis_status": analysis_status,
            "search": search,
            "sort_by": sort_by,
            "order": order,
        }
        params.update({k: v for k, v in filters.items() if v is not None})
        return await self._dataset("GET", v2("/datasets"), "datasets", params=params)

    async def get_dataset(self, dataset_id: str) -> JsonObject:
        return await self._dataset("GET", v2("/datasets/{d}", d=dataset_id), dataset_id)

    async def get_dataset_meta(self, dataset_id: str, version: str | None = None) -> JsonObject:
        return await self._dataset(
            "GET",
            v2("/datasets/{d}/meta", d=dataset_id),
            dataset_id,
            params={"version": version} if version else None,
        )

    async def get_dataset_projects(self, dataset_id: str) -> JsonObject:
        """The projects that link a dataset of your workspace. ``GET /v2/datasets/{id}/projects``.

        ``{"items": [{"project_id"}], "next_cursor": None}``, deleted projects that are not yet
        purged included; at most 1000 in the one page.
        """
        return await self._dataset("GET", v2("/datasets/{d}/projects", d=dataset_id), dataset_id)

    async def list_dataset_versions(self, dataset_id: str) -> JsonObject:
        return await self._dataset("GET", v2("/datasets/{d}/versions", d=dataset_id), dataset_id)

    async def preview_dataset(self, dataset_id: str, rows: int = 10) -> JsonObject:
        return await self._dataset(
            "GET", v2("/datasets/{d}/preview", d=dataset_id), dataset_id, params={"rows": rows}
        )

    async def update_dataset(
        self,
        dataset_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        visibility: str | None = None,
        clear_description: bool = False,
    ) -> JsonObject:
        body = fields(name=name, description=description, visibility=visibility)
        if clear_description:
            body["description"] = None
        if not body:
            raise ValueError(
                "update_dataset requires at least one of name, description, or visibility"
            )
        return await self._dataset(
            "PATCH", v2("/datasets/{d}", d=dataset_id), dataset_id, body=body
        )

    async def delete_dataset(self, dataset_id: str) -> None:
        await self._request(
            "DELETE",
            v2("/datasets/{d}", d=dataset_id),
            raise_for=lambda r: raise_for_dataset(r, dataset_id),
        )

    async def update_dataset_roles(
        self,
        dataset_id: str,
        column_roles: dict[str, str],
        task_type_hint: str | None = None,
        *,
        roles_version: int | None = None,
    ) -> JsonObject:
        """Save the column roles. ``PATCH /v2/datasets/{id}/roles``.

        The save names the ``roles_version`` it was made against; left out, the dataset is read
        first. Saved by someone else since then, nothing is saved: :class:`RolesChangedError`.
        """
        if len(column_roles) > 2000:
            raise ValueError("at most 2000 column roles are allowed")
        version: JsonValue = roles_version
        if version is None:
            # Named only to whoever may save; 0 lets the server answer everyone else 403 or 404.
            version = (await self.get_dataset(dataset_id)).get("roles_version", 0)
        body: JsonObject = {
            "column_roles": dict[str, JsonValue](column_roles),
            "task_type_hint": task_type_hint,
            "roles_version": version,
        }
        return await self._dataset(
            "PATCH",
            v2("/datasets/{d}/roles", d=dataset_id),
            dataset_id,
            body=body,
        )

    async def download_dataset(
        self,
        dataset_id: str,
        output_dir: Path,
        *,
        download_url: str | None = None,
        filename: str | None = None,
        version: str | None = None,
        resume: bool = True,
    ) -> Path:
        """Follow one redirect, sending a byte range only to storage."""
        await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=True)
        name = safe_download_basename(filename, default="dataset") if filename is not None else None
        partial = output_dir / f"{name}.part"
        offset = resume_size(partial) if name and resume else 0
        url = self.api_url + v2("/datasets/{d}/download", d=dataset_id)
        params = {"version": version} if version else None
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            async with AsyncExitStack() as stack:
                response = None
                location = download_url
                if location is None:
                    response = await stack.enter_async_context(
                        self._client.stream(
                            "GET", url, headers=await self._auth_headers(), params=params
                        )
                    )
                    location = redirect_location(response, self.api_url)
                    if location is None and response.is_error:
                        await response.aread()
                        raise_for_dataset(response, dataset_id)
                if location is not None:
                    if not is_safe_target(location, self.api_url):
                        raise APIError(0, "Unsafe download target")
                    storage = await stack.enter_async_context(
                        httpx.AsyncClient(timeout=self.timeout)
                    )
                    response = await stack.enter_async_context(
                        storage.stream("GET", location, headers=headers)
                    )
                    refuse_second_redirect(response)
                assert response is not None
                # 416: the partial is already complete or longer than the file.
                stale = response.status_code == 416 and offset > 0
                if response.status_code not in (200, 206) and not stale:
                    raise APIError(response.status_code, "Download refused")
                dest = output_dir / (
                    name
                    or parse_content_disposition_filename(
                        response.headers.get("Content-Disposition")
                    )
                )
                partial = dest.with_name(dest.name + ".part")
                if stale or response.status_code == 206:
                    total = range_total(response.headers.get("Content-Range", ""), offset)
                    if stale or not offset or total is None:
                        partial.unlink(missing_ok=True)
                        if not offset:
                            raise APIError(206, "Unexpected partial download")
                        return await self.download_dataset(
                            dataset_id,
                            output_dir,
                            filename=name,
                            version=version,
                            resume=False,
                            download_url=download_url,
                        )
                    await _append(response, partial)
                    check_resumed(partial, total)
                else:
                    # Written in place, not staged: an interrupted body is what a resume continues.
                    partial.unlink(missing_ok=True)
                    await _append(response, partial)
                return partial.replace(dest)
        except httpx.TimeoutException:
            raise APIError(0, "Request timed out") from None
        except httpx.HTTPError:
            raise APIError(0, "Connection failed") from None
