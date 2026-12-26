"""Synchronous model registry client methods (API v2)."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
from pathlib import Path

import requests

from dagnam._core.client.base_download import is_redirect_response
from dagnam._core.client.common import (
    raise_for_model,
    raise_for_purge,
    read_error_prefix,
    requests_query_params,
    response_json_object,
)
from dagnam._core.client.dataset_upload import DatasetUploadMixin, FileSource
from dagnam._core.client.hub import TERMS_CHANGED
from dagnam._core.exceptions import APIError, ModelError, ResponseError
from dagnam._core.pagination import page_params
from dagnam._core.wire import v2
from dagnam._types import JsonObject, QueryParams, QueryValue

UNSAFE_SUFFIXES = frozenset({".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle", ".h5", ".hdf5"})
"""Pickle and HDF5 weight files: the platform never takes them."""


def check_artifact_format(file_path: str | Path) -> None:
    """Refuse a pickle or HDF5 file before any request."""
    if Path(file_path).suffix.lower() in UNSAFE_SUFFIXES:
        raise ValueError(
            f"{Path(file_path).name} is a pickle or HDF5 file, which the registry does not take. "
            "Upload .safetensors or .onnx weights; convert with dagnam convert-to-safetensors."
        )


def artifact_reservation(source: FileSource, artifact_type: str, logical_key: str) -> JsonObject:
    """The body that declares one artifact: its digest is checked against what storage received."""
    with source.path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "artifact_type": artifact_type,
        "logical_key": logical_key,
        "sha256": digest,
        "size_bytes": len(source),
    }


def entry_path(model_id: str) -> str:
    return v2("/registry/models/{m}", m=model_id)


def version_path(version_id: str) -> str:
    return v2("/registry/versions/{v}", v=version_id)


def license_subject(catalog_entry_id: str | None, version_id: str | None) -> dict[str, str]:
    """The one model a recorded license is read or accepted on."""
    if (catalog_entry_id is None) == (version_id is None):
        raise ValueError("Pass exactly one of catalog_entry_id or version_id")
    if catalog_entry_id is not None:
        return {"catalog_entry_id": catalog_entry_id}
    return {"version_id": str(version_id)}


class ModelsClientMixin(DatasetUploadMixin):
    """Model registry resource methods for DagnamClient."""

    def _registry(
        self,
        method: str,
        path: str,
        *,
        model_id: str | None = None,
        params: QueryParams | None = None,
        body: JsonObject | None = None,
        keyed: bool = False,
        raise_for: Callable[[requests.Response], None] | None = None,
    ) -> JsonObject:
        response = self._request(
            method,
            path,
            params=requests_query_params(params),
            json=body,
            raise_for=raise_for or (lambda r: raise_for_model(r, model_id)),
            idempotent=keyed,  # only where the route honours Idempotency-Key
            allow_redirects=False,
        )
        return {} if response.status_code == 204 else response_json_object(response)

    # ---------------------------------------------------------------- entries

    def create_model_entry(self, payload: JsonObject) -> JsonObject:
        return self._registry("POST", v2("/registry/models"), body=payload, keyed=True)

    def get_model_entry(self, model_id: str) -> JsonObject:
        return self._registry("GET", entry_path(model_id), model_id=model_id)

    def list_model_entries(self, **filter_params: QueryValue) -> JsonObject:
        """One page. Filters: ``search``, ``visibility``, ``sort_by``, ``order``, ``cursor``, ``limit``."""
        return self._registry("GET", v2("/registry/models"), params=filter_params)

    def update_model_entry(self, model_id: str, payload: JsonObject) -> JsonObject:
        return self._registry("PATCH", entry_path(model_id), model_id=model_id, body=payload)

    def delete_model_entry(self, model_id: str) -> None:
        self._registry("DELETE", entry_path(model_id), model_id=model_id)

    # --------------------------------------------------------------- versions

    def create_model_version(self, model_id: str, payload: JsonObject) -> JsonObject:
        return self._registry(
            "POST",
            entry_path(model_id) + "/versions",
            model_id=model_id,
            body=payload,
            keyed=True,
        )

    def list_model_versions(
        self, model_id: str, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        return self._registry(
            "GET",
            entry_path(model_id) + "/versions",
            model_id=model_id,
            params=page_params(limit, cursor),
        )

    def get_model_version(self, version_id: str) -> JsonObject:
        return self._registry("GET", version_path(version_id), model_id=version_id)

    def purge_model_version(self, version_id: str) -> JsonObject | None:
        """``DELETE /v2/registry/versions/{id}``: this one version's weights, never its entry.

        Idempotent. The platform answers one receipt row (``kind``, ``id``, ``status``,
        ``code``) and refuses (409) a version a live deployment serves. ``None`` for an answer
        with no row.
        """
        answer = self._registry(
            "DELETE",
            version_path(version_id),
            model_id=version_id,
            raise_for=lambda r: raise_for_purge(r, version_id),
        )
        return answer or None

    def get_model_version_lineage(self, version_id: str) -> JsonObject:
        return self._registry("GET", version_path(version_id) + "/lineage", model_id=version_id)

    def finalize_model_version(self, version_id: str) -> JsonObject:
        return self._registry("POST", version_path(version_id) + "/finalize", model_id=version_id)

    def get_task_contract(self, key: str, version: str) -> JsonObject:
        return self._registry(
            "GET", v2("/registry/task-contracts/{k}/versions/{v}", k=key, v=version)
        )

    # -------------------------------------------------------------- artifacts

    def list_model_version_artifacts(self, version_id: str) -> JsonObject:
        return self._registry("GET", version_path(version_id) + "/artifacts", model_id=version_id)

    def upload_model_artifact(
        self, version_id: str, file_path: str | Path, *, artifact_type: str, logical_key: str
    ) -> JsonObject:
        """Reserve, send to storage and complete one artifact; it is ``pending`` until verified."""
        check_artifact_format(file_path)
        source = FileSource(Path(file_path))
        return self._upload_file(
            version_path(version_id) + "/artifacts/uploads",
            source,
            artifact_reservation(source, artifact_type, logical_key),
            raise_for=lambda r: raise_for_model(r, version_id),
        )

    def download_model_artifact_stream(
        self, version_id: str, artifact_id: str, dest_path: Path
    ) -> Path:
        """Save one artifact to ``dest_path`` through its redirect to storage.

        The storage request carries no credential. The caller verifies the digest.
        """
        url = self.api_url + v2(
            "/registry/versions/{v}/artifacts/{a}/content", v=version_id, a=artifact_id
        )
        try:
            with self._get_stream(url) as response:
                if not is_redirect_response(response):
                    if response.status_code >= 400:
                        raise_for_model(read_error_prefix(response), artifact_id)
                    raise ResponseError(response.status_code, "Missing storage redirect")
                with self._follow_one_redirect(response) as data:
                    if data.status_code != 200:
                        raise APIError(data.status_code, "Storage download refused")
                    return self._stream_response_to_file(data, Path(dest_path))
        except requests.RequestException:
            raise APIError(0, "Artifact download interrupted") from None

    # --------------------------------------------------------------- licenses

    def recorded_license_terms(
        self, *, catalog_entry_id: str | None = None, version_id: str | None = None
    ) -> JsonObject:
        subject = license_subject(catalog_entry_id, version_id)
        return self._registry("GET", v2("/registry/licence-terms"), params=dict(subject))

    def accept_recorded_license(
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
            self._registry("POST", v2("/registry/licence-acceptance"), body=body)
        except ModelError as exc:
            if str(exc) != "accept":  # the field name the platform's 422 answers with
                raise
            raise ModelError(TERMS_CHANGED) from exc
