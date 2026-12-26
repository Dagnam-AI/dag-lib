"""Synchronous projects client methods."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import warnings

from dagnam._core._resume import confirmed_by, created_body, gone
from dagnam._core.client.base import (
    DEFAULT_TIMEOUT,
    BaseDagnamClient,
    content_disposition_safe_name,
    requests,
)
from dagnam._core.client.base_download import ALLOW_REDIRECTS, is_redirect_response
from dagnam._core.client.common import (
    raise_for_generic,
    raise_for_project,
    raise_for_upload,
    requests_query_params,
    response_json_value,
)
from dagnam._core.exceptions import (
    APIError,
    DagnamError,
    ProjectNotFoundError,
    ResponseError,
    UploadError,
)
from dagnam._core.pagination import page_params
from dagnam._core.tar_stream import FileStream
from dagnam._core.transfer import Presigned, parse_ticket, send
from dagnam._core.wire import v2
from dagnam._types import (
    JsonObject,
    JsonValue,
    QueryParams,
    QueryValue,
    ResponseLike,
    ensure_json_array,
)

BULK_DELETE_CHUNK = 100
"""The most ids the platform takes in one bulk delete."""
_THUMBNAIL_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def thumbnail_reservation(path: Path, size: int) -> JsonObject:
    """The body that reserves a thumbnail upload; the platform decides what it accepts."""
    content_type = _THUMBNAIL_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return {"filename": path.name, "size_bytes": size, "content_type": content_type}


def raise_for_thumbnail(resp: requests.Response | ResponseLike, project_id: str) -> None:
    """A refused thumbnail upload is an ``UploadError``; a 404 is the project's."""
    if resp.status_code == 404:
        raise_for_project(resp, project_id)
    raise_for_upload(resp)


def no_parts(numbers: list[int]) -> list[tuple[int, Presigned]]:
    """A thumbnail is one PUT: the platform has no part route for it."""
    raise UploadError("the platform asked for a thumbnail in parts")


def warn_partly_deleted(deleted: list[JsonValue]) -> None:
    """Name what a bulk delete had already removed before a later chunk failed."""
    if deleted:
        warnings.warn(
            f"Already deleted before this failed: {', '.join(map(str, deleted))}", stacklevel=3
        )


class ProjectsClientMixin(BaseDagnamClient):
    """Projects resource methods for DagnamClient."""

    def _project_request(
        self,
        method: str,
        path: str,
        *,
        project_id: str | None = None,
        params: QueryParams | None = None,
        json_body: JsonValue = None,
        timeout: int = DEFAULT_TIMEOUT,
        idempotent: bool = False,
        resume_salt: str | None = None,
        confirm: Callable[[requests.Response], bool] | None = None,
        read_back: Callable[[str], JsonObject] | None = None,
    ) -> JsonValue | str | None:
        url = f"{self.api_url}{path}"
        resp = self._request(
            method,
            url,
            raise_for=lambda r: raise_for_project(r, project_id),
            params=requests_query_params(params),
            json=json_body,
            timeout=timeout,
            allow_redirects=ALLOW_REDIRECTS,
            idempotent=idempotent,
            resume_salt=resume_salt,
            confirm=confirm,
        )
        if not resp.content:
            return None
        try:
            value = response_json_value(resp)
        except ResponseError:
            return resp.text
        if read_back is not None and isinstance(value, dict):
            # A replay that dropped its body points at the project it made: read it.
            return created_body(resp, value, read_back)
        return value

    def list_projects(self, **filter_params: QueryValue) -> JsonObject:
        """One page of the caller's projects. ``GET /v2/projects``."""
        return self._expect_object(
            self._project_request("GET", v2("/projects"), params=filter_params)
        )

    def get_project(self, project_id: str) -> JsonObject:
        return self._expect_object(
            self._project_request("GET", v2("/projects/{id}", id=project_id), project_id=project_id)
        )

    def create_project(self, payload: JsonObject, *, resume_nonce: str | None = None) -> JsonObject:
        """``POST /v2/projects``, with an ``Idempotency-Key``.

        The platform deduplicates the create on it, so a transient failure --
        a read timeout after the project already exists -- is retried into a
        replay of the first answer rather than a second, orphaned project.

        A project's body is a title, so on a client with ``resume_creates`` it
        is not keyed by its content. ``resume_nonce`` is a value the caller
        saved before asking and keeps for this project alone: the same nonce
        asked again replays the project it made, another nonce never does. A replay
        is read back, and a project deleted since is created afresh.
        """
        return self._expect_object(
            self._project_request(
                "POST",
                v2("/projects"),
                json_body=payload,
                idempotent=True,
                resume_salt=resume_nonce,
                confirm=confirmed_by(self.get_project, gone(ProjectNotFoundError)),
                read_back=self.get_project,
            )
        )

    def update_project(self, project_id: str, payload: JsonObject) -> JsonObject:
        """``PATCH /v2/projects/{id}``: what is named changes; ``description: None`` clears it."""
        return self._expect_object(
            self._project_request(
                "PATCH",
                v2("/projects/{id}", id=project_id),
                project_id=project_id,
                json_body=payload,
            )
        )

    def delete_project(self, project_id: str) -> None:
        self._project_request("DELETE", v2("/projects/{id}", id=project_id), project_id=project_id)

    def list_deleted_projects(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        """One page of deleted projects, newest deletion first. ``GET /v2/projects/deleted``."""
        return self._expect_object(
            self._project_request(
                "GET", v2("/projects/deleted"), params=dict(page_params(limit, cursor))
            )
        )

    def restore_project(
        self, project_id: str, revoke_share_links: bool | None = None
    ) -> JsonObject:
        """Restore a deleted project. ``POST /v2/projects/{id}/restore``.

        The platform requires ``revoke_share_links`` when the project has live share links.
        """
        body: JsonObject | None = None
        if revoke_share_links is not None:
            body = {"revoke_share_links": revoke_share_links}
        return self._expect_object(
            self._project_request(
                "POST",
                v2("/projects/{id}/restore", id=project_id),
                project_id=project_id,
                json_body=body,
            )
        )

    def duplicate_project(self, project_id: str, title: str | None = None) -> JsonObject:
        body: JsonObject | None = {"title": title} if title else None
        return self._expect_object(
            self._project_request(
                "POST",
                v2("/projects/{id}/duplicate", id=project_id),
                project_id=project_id,
                json_body=body,
                idempotent=True,
            )
        )

    def save_architecture(self, project_id: str, payload: JsonObject) -> JsonObject:
        """Save a new version. ``POST /v2/projects/{id}/versions``."""
        return self._expect_object(
            self._project_request(
                "POST",
                v2("/projects/{id}/versions", id=project_id),
                project_id=project_id,
                json_body=payload,
            )
        )

    def import_dag(self, payload: JsonObject) -> JsonObject:
        return self._expect_object(
            self._project_request(
                "POST", v2("/projects/import-dag"), json_body=payload, idempotent=True
            )
        )

    def import_dag_existing(self, project_id: str, payload: JsonObject) -> JsonObject:
        return self._expect_object(
            self._project_request(
                "POST",
                v2("/projects/{id}/import-dag", id=project_id),
                project_id=project_id,
                json_body=payload,
                idempotent=True,
            )
        )

    def bulk_delete_projects(self, project_ids: list[str]) -> JsonObject:
        """``POST /v2/projects/bulk-delete``, in chunks of 100; the answers merged.

        Returns ``{"deleted": [id], "refused": [{"id", "code"}]}``.
        """
        deleted: list[JsonValue] = []
        refused: list[JsonValue] = []
        ids: list[JsonValue] = [str(project_id) for project_id in project_ids]
        for start in range(0, len(ids), BULK_DELETE_CHUNK):
            try:
                answer = self._expect_object(
                    self._project_request(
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

    def link_dataset(self, project_id: str, dataset_id: str, role: str) -> JsonObject:
        return self._expect_object(
            self._project_request(
                "POST",
                v2("/projects/{id}/datasets", id=project_id),
                project_id=project_id,
                json_body={"dataset_id": dataset_id, "role": role},
            )
        )

    def get_project_datasets(self, project_id: str) -> JsonObject:
        """``{training, validation, testing, unavailable}``; ``unavailable`` holds bare ids."""
        return self._expect_object(
            self._project_request(
                "GET", v2("/projects/{id}/datasets", id=project_id), project_id=project_id
            )
        )

    def unlink_dataset(self, project_id: str, dataset_id: str) -> None:
        self._project_request(
            "DELETE",
            v2("/projects/{id}/datasets/{dataset}", id=project_id, dataset=dataset_id),
            project_id=project_id,
        )

    def list_project_shares(self, project_id: str) -> JsonObject:
        """The project's share links, in one page. ``GET /v2/projects/{id}/shares``."""
        return self._expect_object(
            self._project_request(
                "GET", v2("/projects/{id}/shares", id=project_id), project_id=project_id
            )
        )

    def revoke_project_share(self, project_id: str, share_id: str) -> None:
        """``DELETE /v2/projects/{id}/shares/{share_id}``.

        Sent once: after a lost answer a second send would report "not found" for a revoke that
        worked. A 404 here is the link's as often as the project's, so it stays an ``APIError``.
        """
        path = v2("/projects/{id}/shares/{share}", id=project_id, share=share_id)
        self._request(
            "DELETE",
            f"{self.api_url}{path}",
            raise_for=raise_for_generic,
            timeout=DEFAULT_TIMEOUT,
            allow_redirects=ALLOW_REDIRECTS,
            retry=False,
        )

    # ---------------------------------------------------------------- versions

    def list_project_versions(self, project_id: str, **filters: QueryValue) -> JsonObject:
        """One page of architecture versions. ``GET /v2/projects/{id}/versions``."""
        return self._expect_object(
            self._project_request(
                "GET",
                v2("/projects/{id}/versions", id=project_id),
                project_id=project_id,
                params=filters,
            )
        )

    def get_project_version(self, project_id: str, version_id: str) -> JsonObject:
        """``GET /v2/projects/{id}/versions/{version_id}``."""
        return self._expect_object(
            self._project_request(
                "GET",
                v2("/projects/{id}/versions/{version}", id=project_id, version=version_id),
                project_id=project_id,
            )
        )

    def compare_project_versions(
        self, project_id: str, version_a: str, version_b: str
    ) -> JsonObject:
        """``GET /v2/projects/{id}/versions/compare?version_a=&version_b=``."""
        return self._expect_object(
            self._project_request(
                "GET",
                v2("/projects/{id}/versions/compare", id=project_id),
                project_id=project_id,
                params={"version_a": version_a, "version_b": version_b},
            )
        )

    def restore_project_version(self, project_id: str, version_id: str) -> JsonObject:
        """A new current version from an old one. ``POST .../versions/{version_id}/restore``."""
        return self._expect_object(
            self._project_request(
                "POST",
                v2("/projects/{id}/versions/{version}/restore", id=project_id, version=version_id),
                project_id=project_id,
            )
        )

    def delete_project_version(self, project_id: str, version_id: str) -> None:
        """``DELETE /v2/projects/{id}/versions/{version_id}``."""
        self._project_request(
            "DELETE",
            v2("/projects/{id}/versions/{version}", id=project_id, version=version_id),
            project_id=project_id,
        )

    def get_latest_project_version(self, project_id: str) -> JsonObject:
        """``GET /v2/projects/{id}/versions/latest``."""
        return self._expect_object(
            self._project_request(
                "GET", v2("/projects/{id}/versions/latest", id=project_id), project_id=project_id
            )
        )

    # --------------------------------------------------------------- thumbnail

    def upload_project_thumbnail(self, project_id: str, file_path: str | Path) -> JsonObject:
        """Upload a thumbnail image: reserve, PUT to storage, complete.

        Returns ``{"upload": {...}}``. The platform processes the image afterwards;
        the project's ``thumbnail_url`` is set once it has.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        source = FileStream(path.resolve())
        base = v2("/projects/{id}/thumbnail/uploads", id=project_id)

        def call(url_path: str, body: JsonObject) -> JsonObject:
            return self._expect_object(
                response_json_value(
                    self._request(
                        "POST",
                        url_path,
                        raise_for=lambda r: raise_for_thumbnail(r, project_id),
                        json=body,
                        allow_redirects=ALLOW_REDIRECTS,
                    )
                )
            )

        ticket = parse_ticket(call(base, thumbnail_reservation(path, len(source))))
        parts = send(
            ticket,
            source,
            api_url=self.api_url,
            request_parts=no_parts,
            sleep=self._sleep,
        )
        done = v2(
            "/projects/{id}/thumbnail/uploads/{upload}/complete",
            id=project_id,
            upload=ticket.upload_id,
        )
        return call(done, {"parts": [*parts]})

    def download_project_thumbnail(self, project_id: str, dest_dir: str | Path) -> Path:
        """Download a project's thumbnail image into ``dest_dir``.

        ``GET /v2/projects/{id}/thumbnail`` redirects to storage; the redirect is followed
        without the credential. A ``Content-Disposition`` name is reduced to a bare basename
        (see ``content_disposition_safe_name``), so it can never write outside ``dest_dir``.
        """
        url = f"{self.api_url}{v2('/projects/{id}/thumbnail', id=project_id)}"
        resp = self._get_stream(url)
        if not is_redirect_response(resp):
            raise_for_project(resp, project_id)
        resp = self._follow_one_redirect(resp)
        if not 200 <= resp.status_code < 300:
            resp.close()
            raise APIError(resp.status_code, "Storage did not serve the thumbnail.")
        name = content_disposition_safe_name(
            resp.headers.get("Content-Disposition"), default=f"{project_id}-thumbnail.png"
        )
        return self._stream_response_to_file(resp, Path(dest_dir) / name)
