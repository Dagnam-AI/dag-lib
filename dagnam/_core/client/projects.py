"""Synchronous projects client methods."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from dagnam._core._resume import confirmed_by, created_body, gone
from dagnam._core.client.base import (
    DEFAULT_TIMEOUT,
    APIError,
    BaseDagnamClient,
    content_disposition_safe_name,
    requests,
)
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import (
    quote_path_segment,
    raise_for_project,
    requests_query_params,
    response_json_object,
    response_json_value,
)
from dagnam._core.exceptions import ProjectNotFoundError, ResponseError
from dagnam._types import JsonObject, JsonValue, QueryParams, QueryValue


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

    def list_projects(self, **filter_params: QueryValue) -> JsonObject | str | None:
        value = self._project_request("GET", "/api/v1/projects", params=filter_params)
        if isinstance(value, dict | str) or value is None:
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def get_project(self, project_id: str) -> JsonObject:
        value = self._project_request(
            "GET", f"/api/v1/projects/{quote_path_segment(project_id)}", project_id=project_id
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def create_project(self, payload: JsonObject, *, resume_nonce: str | None = None) -> JsonObject:
        """``POST /api/v1/projects``, with an ``Idempotency-Key``.

        The platform deduplicates the create on it, so a transient failure --
        a read timeout after the project already exists -- is retried into a
        replay of the first answer rather than a second, orphaned project.

        A project's body is a title, so on a client with ``resume_creates`` it
        is not keyed by its content. ``resume_nonce`` is a value the caller
        saved before asking and keeps for this project alone: the same nonce
        asked again replays the project it made, another nonce never does. A replay
        is read back, and a project deleted since is created afresh.
        """
        value = self._project_request(
            "POST",
            "/api/v1/projects",
            json_body=payload,
            idempotent=True,
            resume_salt=resume_nonce,
            confirm=confirmed_by(self.get_project, gone(ProjectNotFoundError)),
            read_back=self.get_project,
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def update_project(self, project_id: str, payload: JsonObject) -> JsonObject:
        value = self._project_request(
            "PUT",
            f"/api/v1/projects/{quote_path_segment(project_id)}",
            project_id=project_id,
            json_body=payload,
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def delete_project(self, project_id: str) -> None:
        self._project_request(
            "DELETE", f"/api/v1/projects/{quote_path_segment(project_id)}", project_id=project_id
        )

    def duplicate_project(self, project_id: str, title: str | None = None) -> JsonObject:
        body: JsonObject | None = {"title": title} if title else None
        value = self._project_request(
            "POST",
            f"/api/v1/projects/{quote_path_segment(project_id)}/duplicate",
            project_id=project_id,
            json_body=body,
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def save_architecture(self, project_id: str, payload: JsonObject) -> JsonObject:
        value = self._project_request(
            "POST",
            f"/api/v1/projects/{quote_path_segment(project_id)}/save",
            project_id=project_id,
            json_body=payload,
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def import_dag(self, payload: JsonObject) -> JsonObject:
        value = self._project_request("POST", "/api/v1/projects/import-dag", json_body=payload)
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def import_dag_existing(self, project_id: str, payload: JsonObject) -> JsonObject:
        value = self._project_request(
            "POST",
            f"/api/v1/projects/{quote_path_segment(project_id)}/import-dag",
            project_id=project_id,
            json_body=payload,
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def bulk_delete_projects(self, project_ids: list[str]) -> JsonObject:
        value = self._project_request(
            "POST",
            "/api/v1/projects/bulk-delete",
            json_body={"project_ids": [str(project_id) for project_id in project_ids]},
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def link_dataset(self, project_id: str, dataset_id: str, role: str) -> JsonObject:
        value = self._project_request(
            "POST",
            f"/api/v1/projects/{quote_path_segment(project_id)}/datasets",
            project_id=project_id,
            json_body={"dataset_id": dataset_id, "role": role},
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def get_project_datasets(self, project_id: str) -> JsonObject:
        value = self._project_request(
            "GET",
            f"/api/v1/projects/{quote_path_segment(project_id)}/datasets",
            project_id=project_id,
        )
        if isinstance(value, dict):
            return value
        raise TypeError(f"Expected JSON object, got {type(value).__name__}")

    def unlink_dataset(self, project_id: str, dataset_id: str) -> None:
        self._project_request(
            "DELETE",
            (
                f"/api/v1/projects/{quote_path_segment(project_id)}"
                f"/datasets/{quote_path_segment(dataset_id)}"
            ),
            project_id=project_id,
        )

    # ---------------------------------------------------------------- versions

    def list_project_versions(self, project_id: str, **filters: QueryValue) -> JsonObject:
        """List a project's architecture versions. ``GET /api/v1/projects/{id}/versions``."""
        return self._expect_object(
            self._project_request(
                "GET",
                f"/api/v1/projects/{quote_path_segment(project_id)}/versions",
                project_id=project_id,
                params=filters,
            )
        )

    def get_project_version(self, project_id: str, version_id: str) -> JsonObject:
        """Get one architecture version. ``GET /api/v1/projects/{id}/versions/{version_id}``."""
        return self._expect_object(
            self._project_request(
                "GET",
                (
                    f"/api/v1/projects/{quote_path_segment(project_id)}"
                    f"/versions/{quote_path_segment(version_id)}"
                ),
                project_id=project_id,
            )
        )

    def compare_project_versions(
        self, project_id: str, version_a: str, version_b: str
    ) -> JsonObject:
        """Compare two architecture versions.

        ``GET /api/v1/projects/{id}/versions/compare?version_a=&version_b=``.
        """
        return self._expect_object(
            self._project_request(
                "GET",
                f"/api/v1/projects/{quote_path_segment(project_id)}/versions/compare",
                project_id=project_id,
                params={"version_a": version_a, "version_b": version_b},
            )
        )

    def restore_project_version(self, project_id: str, version_id: str) -> JsonObject:
        """Restore a project to a prior version (creates a new current version).

        ``POST /api/v1/projects/{id}/restore/{version_id}`` — note the path is
        ``/restore/{version_id}``, a sibling of ``/versions``, not
        ``/versions/{version_id}/restore``.
        """
        return self._expect_object(
            self._project_request(
                "POST",
                (
                    f"/api/v1/projects/{quote_path_segment(project_id)}"
                    f"/restore/{quote_path_segment(version_id)}"
                ),
                project_id=project_id,
            )
        )

    def delete_project_version(self, project_id: str, version_id: str) -> None:
        """Delete one architecture version. ``DELETE /api/v1/projects/{id}/versions/{version_id}``."""
        self._project_request(
            "DELETE",
            (
                f"/api/v1/projects/{quote_path_segment(project_id)}"
                f"/versions/{quote_path_segment(version_id)}"
            ),
            project_id=project_id,
        )

    def get_latest_project_version(self, project_id: str) -> JsonObject:
        """Get the current (latest) architecture version. ``GET /api/v1/projects/{id}/latest``."""
        return self._expect_object(
            self._project_request(
                "GET",
                f"/api/v1/projects/{quote_path_segment(project_id)}/latest",
                project_id=project_id,
            )
        )

    # --------------------------------------------------------------- thumbnail

    def upload_project_thumbnail(self, project_id: str, file_path: str | Path) -> JsonObject:
        """Upload a project thumbnail image. ``POST /api/v1/projects/{id}/thumbnail`` (multipart).

        Streams the file as ``multipart/form-data`` under the ``file`` field and
        returns ``{"thumbnail_url": <str>}``.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        url = f"{self.api_url}/api/v1/projects/{quote_path_segment(project_id)}/thumbnail"
        try:
            with open(path, "rb") as fh:
                files = {"file": (path.name, fh)}
                resp = requests.post(
                    url,
                    headers=self._headers(),
                    files=files,
                    timeout=DEFAULT_TIMEOUT,
                    allow_redirects=ALLOW_REDIRECTS,
                )
        except requests.ConnectionError as exc:
            raise APIError(0, f"Connection failed: {exc}") from exc
        except requests.Timeout as exc:
            raise APIError(0, f"Request timed out: {exc}") from exc
        raise_for_project(resp, project_id)
        return response_json_object(resp)

    def download_project_thumbnail(self, project_id: str, dest_dir: str | Path) -> Path:
        """Stream-download a project's thumbnail image into ``dest_dir``.

        ``GET /api/v1/projects/{id}/thumbnail`` returns the raw image bytes. The
        saved filename is taken from the ``Content-Disposition`` header and
        reduced to a bare basename (see ``content_disposition_safe_name``), so a
        hostile or malformed header can never write outside ``dest_dir``.
        """
        url = f"{self.api_url}/api/v1/projects/{quote_path_segment(project_id)}/thumbnail"
        resp = self._get_stream(url)
        raise_for_project(resp, project_id)
        name = content_disposition_safe_name(
            resp.headers.get("Content-Disposition"), default=f"{project_id}-thumbnail.png"
        )
        return self._stream_response_to_file(resp, Path(dest_dir) / name)
