"""Async projects client methods."""

from __future__ import annotations

from pathlib import Path

import httpx

from dagnam._core.aio.base import (
    BaseAsyncDagnamClient,
    content_disposition_safe_name,
    redirect_location,
    refuse_second_redirect,
)
from dagnam._core.aio.transfer import asend
from dagnam._core.client.common import raise_for_generic, raise_for_project, response_json_value
from dagnam._core.client.projects import (
    BULK_DELETE_CHUNK,
    no_parts,
    raise_for_thumbnail,
    thumbnail_reservation,
    warn_partly_deleted,
)
from dagnam._core.exceptions import APIError, DagnamError, ResponseError
from dagnam._core.pagination import page_params
from dagnam._core.tar_stream import FileStream
from dagnam._core.transfer import Presigned, parse_ticket
from dagnam._core.wire import v2
from dagnam._types import (
    JsonObject,
    JsonValue,
    QueryParams,
    QueryValue,
    ensure_json_array,
    ensure_json_object,
)


class AsyncProjectsMixin(BaseAsyncDagnamClient):
    """Async Projects resource methods."""

    async def _project_req(
        self,
        method: str,
        path: str,
        *,
        project_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonValue = None,
        idempotent: bool = False,
    ) -> JsonValue | str | None:
        resp = await self._request(
            method,
            path,
            params=params,
            json=json_body,
            raise_for=lambda r: raise_for_project(r, project_id),
            idempotent=idempotent,
        )
        if not resp.content:
            return None
        try:
            return response_json_value(resp)
        except ResponseError:
            return resp.text

    async def list_projects(self, **filter_params: QueryValue) -> JsonObject:
        """One page of the caller's projects. ``GET /v2/projects``."""
        return ensure_json_object(
            await self._project_req("GET", v2("/projects"), params=filter_params)
        )

    async def get_project(self, project_id: str) -> JsonObject:
        return ensure_json_object(
            await self._project_req(
                "GET", v2("/projects/{id}", id=project_id), project_id=project_id
            )
        )

    async def create_project(self, payload: JsonObject) -> JsonObject:
        """``POST /v2/projects`` with an ``Idempotency-Key``, retried like the sync twin."""
        return ensure_json_object(
            await self._project_req("POST", v2("/projects"), json_body=payload, idempotent=True)
        )

    async def update_project(self, project_id: str, payload: JsonObject) -> JsonObject:
        """``PATCH /v2/projects/{id}``: what is named changes; ``description: None`` clears it."""
        return ensure_json_object(
            await self._project_req(
                "PATCH",
                v2("/projects/{id}", id=project_id),
                project_id=project_id,
                json_body=payload,
            )
        )

    async def delete_project(self, project_id: str) -> None:
        await self._project_req(
            "DELETE", v2("/projects/{id}", id=project_id), project_id=project_id
        )

    async def list_deleted_projects(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        """One page of deleted projects, newest deletion first. ``GET /v2/projects/deleted``."""
        return ensure_json_object(
            await self._project_req(
                "GET", v2("/projects/deleted"), params=dict(page_params(limit, cursor))
            )
        )

    async def restore_project(
        self, project_id: str, revoke_share_links: bool | None = None
    ) -> JsonObject:
        """Restore a deleted project. ``POST /v2/projects/{id}/restore``.

        The platform requires ``revoke_share_links`` when the project has live share links.
        """
        body: JsonObject | None = None
        if revoke_share_links is not None:
            body = {"revoke_share_links": revoke_share_links}
        return ensure_json_object(
            await self._project_req(
                "POST",
                v2("/projects/{id}/restore", id=project_id),
                project_id=project_id,
                json_body=body,
            )
        )

    async def duplicate_project(self, project_id: str, title: str | None = None) -> JsonObject:
        body: JsonObject | None = {"title": title} if title else None
        return ensure_json_object(
            await self._project_req(
                "POST",
                v2("/projects/{id}/duplicate", id=project_id),
                project_id=project_id,
                json_body=body,
                idempotent=True,
            )
        )

    async def save_architecture(self, project_id: str, payload: JsonObject) -> JsonObject:
        """Save a new version. ``POST /v2/projects/{id}/versions``."""
        return ensure_json_object(
            await self._project_req(
                "POST",
                v2("/projects/{id}/versions", id=project_id),
                project_id=project_id,
                json_body=payload,
            )
        )

    async def import_dag(self, payload: JsonObject) -> JsonObject:
        return ensure_json_object(
            await self._project_req(
                "POST", v2("/projects/import-dag"), json_body=payload, idempotent=True
            )
        )

    async def import_dag_existing(self, project_id: str, payload: JsonObject) -> JsonObject:
        return ensure_json_object(
            await self._project_req(
                "POST",
                v2("/projects/{id}/import-dag", id=project_id),
                project_id=project_id,
                json_body=payload,
                idempotent=True,
            )
        )

    async def bulk_delete_projects(self, project_ids: list[str]) -> JsonObject:
        """``POST /v2/projects/bulk-delete``, in chunks of 100; the answers merged.

        Returns ``{"deleted": [id], "refused": [{"id", "code"}]}``.
        """
        deleted: list[JsonValue] = []
        refused: list[JsonValue] = []
        ids: list[JsonValue] = [str(project_id) for project_id in project_ids]
        for start in range(0, len(ids), BULK_DELETE_CHUNK):
            try:
                answer = ensure_json_object(
                    await self._project_req(
                        "POST",
                        v2("/projects/bulk-delete"),
                        json_body={"project_ids": ids[start : start + BULK_DELETE_CHUNK]},
                    )
                )
            except DagnamError:
                warn_partly_deleted(deleted)
                raise
            deleted.extend(ensure_json_array(answer.get("deleted")))
            refused.extend(ensure_json_array(answer.get("refused")))
        return {"deleted": deleted, "refused": refused}

    async def link_dataset(self, project_id: str, dataset_id: str, role: str) -> JsonObject:
        return ensure_json_object(
            await self._project_req(
                "POST",
                v2("/projects/{id}/datasets", id=project_id),
                project_id=project_id,
                json_body={"dataset_id": dataset_id, "role": role},
            )
        )

    async def get_project_datasets(self, project_id: str) -> JsonObject:
        """``{training, validation, testing, unavailable}``; ``unavailable`` holds bare ids."""
        return ensure_json_object(
            await self._project_req(
                "GET", v2("/projects/{id}/datasets", id=project_id), project_id=project_id
            )
        )

    async def unlink_dataset(self, project_id: str, dataset_id: str) -> None:
        await self._project_req(
            "DELETE",
            v2("/projects/{id}/datasets/{dataset}", id=project_id, dataset=dataset_id),
            project_id=project_id,
        )

    async def list_project_shares(self, project_id: str) -> JsonObject:
        """The project's share links, in one page. ``GET /v2/projects/{id}/shares``."""
        return ensure_json_object(
            await self._project_req(
                "GET", v2("/projects/{id}/shares", id=project_id), project_id=project_id
            )
        )

    async def revoke_project_share(self, project_id: str, share_id: str) -> None:
        """``DELETE /v2/projects/{id}/shares/{share_id}``, sent once (see the sync twin)."""
        await self._request(
            "DELETE",
            v2("/projects/{id}/shares/{share}", id=project_id, share=share_id),
            raise_for=raise_for_generic,
            retry=False,
        )

    # ---------------------------------------------------------------- versions

    async def list_project_versions(self, project_id: str, **filters: QueryValue) -> JsonObject:
        """One page of architecture versions. ``GET /v2/projects/{id}/versions``."""
        return ensure_json_object(
            await self._project_req(
                "GET",
                v2("/projects/{id}/versions", id=project_id),
                project_id=project_id,
                params=filters,
            )
        )

    async def get_project_version(self, project_id: str, version_id: str) -> JsonObject:
        """``GET /v2/projects/{id}/versions/{version_id}``."""
        return ensure_json_object(
            await self._project_req(
                "GET",
                v2("/projects/{id}/versions/{version}", id=project_id, version=version_id),
                project_id=project_id,
            )
        )

    async def compare_project_versions(
        self, project_id: str, version_a: str, version_b: str
    ) -> JsonObject:
        """``GET /v2/projects/{id}/versions/compare?version_a=&version_b=``."""
        return ensure_json_object(
            await self._project_req(
                "GET",
                v2("/projects/{id}/versions/compare", id=project_id),
                project_id=project_id,
                params={"version_a": version_a, "version_b": version_b},
            )
        )

    async def restore_project_version(self, project_id: str, version_id: str) -> JsonObject:
        """A new current version from an old one. ``POST .../versions/{version_id}/restore``."""
        return ensure_json_object(
            await self._project_req(
                "POST",
                v2("/projects/{id}/versions/{version}/restore", id=project_id, version=version_id),
                project_id=project_id,
            )
        )

    async def delete_project_version(self, project_id: str, version_id: str) -> None:
        """``DELETE /v2/projects/{id}/versions/{version_id}``."""
        await self._project_req(
            "DELETE",
            v2("/projects/{id}/versions/{version}", id=project_id, version=version_id),
            project_id=project_id,
        )

    async def get_latest_project_version(self, project_id: str) -> JsonObject:
        """``GET /v2/projects/{id}/versions/latest``."""
        return ensure_json_object(
            await self._project_req(
                "GET", v2("/projects/{id}/versions/latest", id=project_id), project_id=project_id
            )
        )

    # --------------------------------------------------------------- thumbnail

    async def upload_project_thumbnail(self, project_id: str, file_path: str | Path) -> JsonObject:
        """Upload a thumbnail image: reserve, PUT to storage, complete (see the sync twin)."""
        path = Path(file_path)
        if not path.is_file():  # noqa: ASYNC240 - one-shot local stat before opening, not I/O-bound
            raise FileNotFoundError(f"No such file: {path}")
        source = FileStream(path.resolve())  # noqa: ASYNC240 - one-shot local path lookup
        base = v2("/projects/{id}/thumbnail/uploads", id=project_id)

        async def call(url_path: str, body: JsonObject) -> JsonObject:
            resp = await self._request(
                "POST",
                url_path,
                json=body,
                raise_for=lambda r: raise_for_thumbnail(r, project_id),
            )
            return ensure_json_object(response_json_value(resp))

        async def parts_of(numbers: list[int]) -> list[tuple[int, Presigned]]:
            return no_parts(numbers)

        ticket = parse_ticket(await call(base, thumbnail_reservation(path, len(source))))
        parts = await asend(
            ticket,
            source,
            api_url=self.api_url,
            request_parts=parts_of,
            sleep=self._async_sleep,
        )
        done = v2(
            "/projects/{id}/thumbnail/uploads/{upload}/complete",
            id=project_id,
            upload=ticket.upload_id,
        )
        return await call(done, {"parts": [*parts]})

    async def download_project_thumbnail(self, project_id: str, dest_dir: str | Path) -> Path:
        """Download a project's thumbnail image into ``dest_dir`` (see the sync twin)."""
        url = f"{self.api_url}{v2('/projects/{id}/thumbnail', id=project_id)}"

        async def save(resp: httpx.Response) -> Path:
            name = content_disposition_safe_name(
                resp.headers.get("content-disposition"), default=f"{project_id}-thumbnail.png"
            )
            dest = Path(dest_dir) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            await self._stream_response_to_file(resp, dest)
            return dest

        try:
            async with self._client.stream("GET", url, headers=await self._auth_headers()) as resp:
                location = redirect_location(resp, self.api_url)
                if location is None:
                    if not resp.is_success:
                        await resp.aread()  # populate the body for the error message
                        raise_for_project(resp, project_id)
                    return await save(resp)
            async with self._client.stream("GET", location) as resp:  # no credential
                refuse_second_redirect(resp)
                if not resp.is_success:
                    raise APIError(resp.status_code, "Storage did not serve the thumbnail.")
                return await save(resp)
        # The signature rides in the URL, so the transport error's text is never echoed.
        except httpx.ConnectError as exc:
            raise APIError(0, f"Connection failed: {type(exc).__name__}") from None
        except httpx.TimeoutException as exc:
            raise APIError(0, f"Request timed out: {type(exc).__name__}") from None
