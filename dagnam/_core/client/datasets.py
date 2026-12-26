"""Dataset catalogue, metadata and resumable downloads."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import re
from urllib.parse import urljoin

import requests

from dagnam._core.client.base import parse_content_disposition_filename, safe_download_basename
from dagnam._core.client.base_download import (
    STREAM_CONNECT_TIMEOUT,
    STREAM_READ_TIMEOUT,
    is_redirect_response,
)
from dagnam._core.client.common import raise_for_dataset
from dagnam._core.client.dataset_operations import DatasetOperationsMixin
from dagnam._core.client.dataset_upload import DatasetUploadMixin, fields
from dagnam._core.exceptions import APIError
from dagnam._core.files import resume_size
from dagnam._core.pagination import page_params
from dagnam._core.transfer import is_safe_target, no_netrc
from dagnam._core.wire import v2
from dagnam._types import JsonObject, JsonValue


def range_total(header: str, offset: int) -> int | None:
    """The file's size, if ``Content-Range`` runs from ``offset`` to its end; else ``None``."""
    match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", header.strip())
    if match is None:
        return None
    first, last, total = (int(part) for part in match.groups())
    return total if first == offset and first <= last == total - 1 else None


def check_resumed(partial: Path, total: int) -> None:
    """Keep a resumed file from being taken as whole when it is not ``total`` bytes long."""
    size = partial.stat().st_size
    if size == total:
        return
    if size > total:
        partial.unlink()  # not the file's bytes: nothing to resume from
    raise APIError(206, f"Incomplete download: {size} of {total} bytes")


class DatasetsClientMixin(DatasetOperationsMixin, DatasetUploadMixin):
    def list_datasets(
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
        return self._dataset("GET", v2("/datasets"), "datasets", params=params)

    def get_dataset(self, dataset_id: str) -> JsonObject:
        return self._dataset("GET", v2("/datasets/{d}", d=dataset_id), dataset_id)

    def get_dataset_meta(self, dataset_id: str, version: str | None = None) -> JsonObject:
        return self._dataset(
            "GET",
            v2("/datasets/{d}/meta", d=dataset_id),
            dataset_id,
            params={"version": version} if version else None,
        )

    def get_dataset_projects(self, dataset_id: str) -> JsonObject:
        """The projects that link a dataset of your workspace. ``GET /v2/datasets/{id}/projects``.

        ``{"items": [{"project_id"}], "next_cursor": None}``, deleted projects that are not yet
        purged included; at most 1000 in the one page.
        """
        return self._dataset("GET", v2("/datasets/{d}/projects", d=dataset_id), dataset_id)

    def list_dataset_versions(self, dataset_id: str) -> JsonObject:
        return self._dataset("GET", v2("/datasets/{d}/versions", d=dataset_id), dataset_id)

    def preview_dataset(self, dataset_id: str, rows: int = 10) -> JsonObject:
        return self._dataset(
            "GET", v2("/datasets/{d}/preview", d=dataset_id), dataset_id, params={"rows": rows}
        )

    def update_dataset(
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
        return self._dataset("PATCH", v2("/datasets/{d}", d=dataset_id), dataset_id, body=body)

    def delete_dataset(self, dataset_id: str) -> None:
        self._request(
            "DELETE",
            v2("/datasets/{d}", d=dataset_id),
            raise_for=lambda r: raise_for_dataset(r, dataset_id),
            allow_redirects=False,
        )

    def update_dataset_roles(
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
            version = self.get_dataset(dataset_id).get("roles_version", 0)
        body: JsonObject = {
            "column_roles": dict[str, JsonValue](column_roles),
            "task_type_hint": task_type_hint,
            "roles_version": version,
        }
        return self._dataset(
            "PATCH",
            v2("/datasets/{d}/roles", d=dataset_id),
            dataset_id,
            body=body,
        )

    def download_dataset(
        self,
        dataset_id: str,
        output_dir: Path,
        *,
        download_url: str | None = None,
        filename: str | None = None,
        version: str | None = None,
        resume: bool = True,
        show_progress: bool = True,
    ) -> Path:
        """Follow one redirect, sending a byte range only to storage."""
        output_dir.mkdir(parents=True, exist_ok=True)
        name = safe_download_basename(filename, default="dataset") if filename is not None else None
        partial = output_dir / f"{name}.part"
        offset = resume_size(partial) if name and resume else 0
        url = self.api_url + v2("/datasets/{d}/download", d=dataset_id)
        params = {"version": version} if version else None
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with ExitStack() as stack:
                response = None
                location = download_url
                timeout = (STREAM_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT)
                if location is None:
                    response = stack.enter_context(
                        requests.get(
                            url,
                            headers=self._headers(),
                            params=params,
                            timeout=timeout,
                            stream=True,
                            allow_redirects=False,
                        )
                    )
                    if is_redirect_response(response):
                        location = urljoin(url, response.headers["Location"])
                    else:
                        raise_for_dataset(response, dataset_id)
                if location is not None:
                    if not is_safe_target(location, self.api_url):
                        raise APIError(0, "Unsafe download target")
                    storage = stack.enter_context(requests.Session())
                    storage.auth = no_netrc
                    response = stack.enter_context(
                        storage.get(
                            location,
                            headers=headers,
                            timeout=timeout,
                            stream=True,
                            allow_redirects=False,
                        )
                    )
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
                        return self.download_dataset(
                            dataset_id,
                            output_dir,
                            filename=name,
                            version=version,
                            resume=False,
                            download_url=download_url,
                            show_progress=show_progress,
                        )
                    self._append_stream_to_file(response, partial, show_progress=show_progress)
                    check_resumed(partial, total)
                else:
                    # Written in place, not staged: an interrupted body is what a resume continues.
                    partial.unlink(missing_ok=True)
                    self._append_stream_to_file(response, partial, show_progress=show_progress)
                return partial.replace(dest)
        except requests.Timeout:
            raise APIError(0, "Request timed out") from None
        except requests.RequestException:
            raise APIError(0, "Connection failed") from None
