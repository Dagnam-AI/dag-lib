"""Model hub API v2."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import warnings

import requests

from dagnam._core.client.base import safe_download_basename
from dagnam._core.client.base_download import is_redirect_response
from dagnam._core.client.common import (
    raise_for_hub,
    read_error_prefix,
    requests_query_params,
    response_json_object,
)
from dagnam._core.client.dataset_upload import DatasetUploadMixin, FileSource, fields
from dagnam._core.exceptions import APIError, ChecksumError, HubError, ResponseError
from dagnam._core.files import temp_beside
from dagnam._core.pagination import page_params
from dagnam._core.wire import v2
from dagnam._types import JsonObject, QueryParams, QueryValue

TERMS_CHANGED = (
    "Not accepted: the terms changed or were not named. Run the download again to see them."
)


def model(model_id: str) -> str:
    return v2("/hub/models/{model}", model=model_id)


def version_path(model_id: str, version_id: str) -> str:
    return v2("/hub/models/{model}/versions/{version}", model=model_id, version=version_id)


def check_version(value: object) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value):
        raise ValueError("Use three ASCII numbers for the version, for example 1.0.0")


SIDECARS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "NOTICE",
    "LICENSE",
)
"""The files a version may carry beside its weights, by their exact name."""


def check_format(file_path: str) -> None:
    path = Path(file_path)
    if path.name not in SIDECARS and path.suffix.lower() not in {".gguf", ".onnx", ".safetensors"}:
        raise ValueError(
            "Upload .safetensors, .onnx or .gguf weights, or one of "
            f"{', '.join(SIDECARS)}. Convert other weights with dagnam convert-to-safetensors."
        )


def filters(values: QueryParams) -> QueryParams:
    allowed = {
        "search",
        "task_type",
        "framework",
        "license",
        "stage",
        "tags",
        "author_id",
        "is_official",
        "is_verified",
        "sort_by",
        "cursor",
        "limit",
    }
    if values.keys() - allowed:
        raise ValueError("Unknown hub search filter")
    # requests would send True as "True", which the platform refuses.
    return {
        k: str(v).lower() if isinstance(v, bool) else v for k, v in values.items() if v is not None
    }


def checked_update(payload: JsonObject) -> JsonObject:
    allowed = {
        "name",
        "description",
        "framework",
        "license",
        "license_name",
        "license_url",
        "metadata",
        "stage",
        "tags",
        "task_type",
        "visibility",
        "base_model_id",
        "base_model_name",
    }
    if not payload or payload.keys() - allowed:
        raise ValueError("Pass only editable model fields")
    return payload


def training_body(job_id: str, artifact: str | None, checkpoint_id: str | None) -> JsonObject:
    kind = artifact if artifact is not None else ("checkpoint" if checkpoint_id else "final")
    if (
        not job_id
        or kind not in {"final", "checkpoint", "best_checkpoint"}
        or (kind == "checkpoint") != bool(checkpoint_id)
    ):
        raise ValueError(
            "Supply job_id and a valid artifact. Only checkpoint takes a checkpoint_id."
        )
    return fields(job_id=job_id, artifact=kind, checkpoint_id=checkpoint_id)


def safe_dest(dest_dir: str | Path, name: str) -> Path:
    """Refuse traversal, absolute paths, Windows separators and device names, and symlinks."""
    root = Path(dest_dir)
    if (
        not name
        or "\x00" in name
        or name != name.rstrip(" .")  # Windows drops a trailing dot or space
        or safe_download_basename(name, default="") != name
        or (root / name).is_symlink()
    ):
        raise ResponseError(200, "Unsafe hub file name")
    return root / name


@contextmanager
def staged(dest: Path, checksum: str | None) -> Generator[Path]:
    """Yield a path of this download's own; it replaces ``dest`` once complete and verified."""
    part = temp_beside(dest, ".part")
    try:
        yield part
        if checksum is not None:
            with part.open("rb") as handle:
                found = hashlib.file_digest(handle, "sha256").hexdigest()
            if found != checksum.removeprefix("sha256:"):
                raise ChecksumError(
                    f"Checksum mismatch for {dest.name}: the download was discarded"
                )
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def download_targets(
    page: JsonObject, dest_dir: str | Path, file_id: str | None
) -> list[tuple[str, Path, str | None]]:
    """``(file id, destination, listed SHA-256)`` of each file to save; warns of those left out."""
    items = page.get("items")
    if not isinstance(items, list):
        raise ResponseError(200, "Missing hub file list")
    targets: list[tuple[str, Path, str | None]] = []
    names: set[str] = set()
    skipped: list[str] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(fid := item.get("id"), str):
            raise ResponseError(200, "Missing file id")
        if file_id is not None and fid != file_id:
            continue
        # A pending or refused file has no bytes to give.
        if file_id is None and item.get("scan_status") in {"pending", "rejected"}:
            skipped.append(f"{item.get('file_name')!r} ({item.get('scan_status')})")
            continue
        name = item.get("file_name")
        if not isinstance(name, str) or name.casefold() in names:
            raise ResponseError(200, "Missing or duplicate file name")
        names.add(name.casefold())
        checksum = item.get("checksum")
        targets.append(
            (fid, safe_dest(dest_dir, name), checksum if isinstance(checksum, str) else None)
        )
    if file_id is not None and not targets:
        raise ValueError("No such file on the selected version")
    if skipped:
        warnings.warn(f"Not downloaded: {', '.join(skipped)}", stacklevel=3)
    return targets


class HubClientMixin(DatasetUploadMixin):
    def _hub(
        self,
        method: str,
        path: str,
        mid: str | None = None,
        *,
        params: QueryParams | None = None,
        body: JsonObject | None = None,
        keyed: bool = False,
    ) -> JsonObject:
        response = self._request(
            method,
            path,
            params=requests_query_params(params),
            json=body,
            raise_for=lambda r: raise_for_hub(r, mid),
            idempotent=keyed,  # only where the route honours Idempotency-Key
            allow_redirects=False,
        )
        return {} if response.status_code == 204 else response_json_object(response)

    def list_hub_models(self, **filter_params: QueryValue) -> JsonObject:
        return self._hub("GET", v2("/hub/models"), params=filters(filter_params))

    def get_hub_model(self, model_id: str) -> JsonObject:
        return self._hub("GET", model(model_id), model_id)

    def create_hub_model(self, payload: JsonObject) -> JsonObject:
        if "version" in payload:
            check_version(payload["version"])
        return self._hub("POST", v2("/hub/models"), body=payload, keyed=True)

    def update_hub_model(self, model_id: str, payload: JsonObject) -> JsonObject:
        return self._hub("PATCH", model(model_id), model_id, body=checked_update(payload))

    def delete_hub_model(self, model_id: str, *, draft_only: bool = False) -> None:
        self._hub(
            "DELETE",
            model(model_id),
            model_id,
            params={"draft_only": "true"} if draft_only else None,
        )

    def finalize_hub_model(self, model_id: str) -> JsonObject:
        return self._hub("POST", model(model_id) + "/finalize", model_id)

    def list_hub_model_files(self, model_id: str, version_id: str | None = None) -> JsonObject:
        return self._hub(
            "GET",
            model(model_id) + "/files",
            model_id,
            params={"version_id": version_id} if version_id else None,
        )

    def upload_model_file(
        self, model_id: str, file_path: str, version_id: str | None = None
    ) -> JsonObject:
        check_format(file_path)
        source = FileSource(Path(file_path))
        return self._upload_file(
            model(model_id) + "/files/uploads",
            source,
            {"filename": source.path.name, "size_bytes": len(source)},
            params={"version_id": version_id} if version_id else None,
            raise_for=lambda r: raise_for_hub(r, model_id),
        )

    def add_file_from_training(
        self,
        model_id: str,
        job_id: str,
        *,
        artifact: str | None = None,
        checkpoint_id: str | None = None,
        version_id: str | None = None,
    ) -> JsonObject:
        return self._hub(
            "POST",
            model(model_id) + "/files/from-training",
            model_id,
            body=training_body(job_id, artifact, checkpoint_id),
            params={"version_id": version_id} if version_id else None,
        )

    def download_hub_model_files(
        self,
        model_id: str,
        dest_dir: str | Path,
        file_id: str | None = None,
        version_id: str | None = None,
    ) -> list[Path]:
        page = self.list_hub_model_files(model_id, version_id)
        targets = download_targets(page, dest_dir, file_id)
        for fid, dest, checksum in targets:
            url = self.api_url + v2("/hub/models/{m}/files/{f}/content", m=model_id, f=fid)
            try:
                with self._get_stream(url) as response:
                    if not is_redirect_response(response):
                        if response.status_code >= 400:
                            raise_for_hub(read_error_prefix(response), model_id)
                        raise ResponseError(response.status_code, "Missing storage redirect")
                    with self._follow_one_redirect(response) as data:
                        if data.status_code != 200:
                            raise APIError(data.status_code, "Storage download refused")
                        with staged(dest, checksum) as part:
                            self._stream_response_to_file(data, part)
            except requests.RequestException:
                raise APIError(0, "Hub download interrupted") from None
        return [dest for _, dest, _ in targets]

    def delete_hub_model_file(self, model_id: str, file_id: str) -> None:
        self._hub("DELETE", v2("/hub/models/{m}/files/{f}", m=model_id, f=file_id), model_id)

    def list_hub_model_versions(self, model_id: str) -> JsonObject:
        return self._hub("GET", model(model_id) + "/versions", model_id)

    def create_hub_model_version(self, model_id: str, payload: JsonObject) -> JsonObject:
        check_version(payload.get("version"))
        return self._hub("POST", model(model_id) + "/versions", model_id, body=payload, keyed=True)

    def finalize_hub_model_version(self, model_id: str, version_id: str) -> JsonObject:
        return self._hub("POST", version_path(model_id, version_id) + "/finalize", model_id)

    def delete_hub_model_version(self, model_id: str, version_id: str) -> None:
        self._hub("DELETE", version_path(model_id, version_id), model_id)

    def link_hub_model_design(self, model_id: str, version_id: str, body: JsonObject) -> JsonObject:
        return self._hub(
            "PUT", version_path(model_id, version_id) + "/architecture", model_id, body=body
        )

    def get_hub_model_architecture(self, model_id: str, version_id: str) -> JsonObject:
        return self._hub("GET", version_path(model_id, version_id) + "/architecture", model_id)

    def list_hub_model_derivatives(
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
        return self._hub("GET", model(model_id) + "/derivatives", model_id, params=params)

    def star_hub_model(self, model_id: str) -> None:
        self._hub("POST", model(model_id) + "/star", model_id)

    def unstar_hub_model(self, model_id: str) -> None:
        self._hub("DELETE", model(model_id) + "/star", model_id)

    def list_hub_model_reviews(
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
        return self._hub("GET", model(model_id) + "/reviews", model_id, params=params)

    def add_hub_model_review(self, model_id: str, payload: JsonObject) -> JsonObject:
        return self._hub("POST", model(model_id) + "/reviews", model_id, body=payload)

    def list_hub_licenses(self) -> JsonObject:
        return self._hub("GET", v2("/licences"))

    def accept_hub_license(self, model_id: str, license: str, terms_sha256: str = "") -> None:
        body: JsonObject = {"accept": [{"licence": license, "terms_sha256": terms_sha256}]}
        try:
            self._hub("POST", model(model_id) + "/licence-acceptance", model_id, body=body)
        except HubError as exc:
            if str(exc) != "accept":  # the field name the platform's 422 answers with
                raise
            raise HubError(TERMS_CHANGED) from exc

    def use_hub_model_in_studio(
        self, model_id: str, payload: JsonObject | None = None
    ) -> JsonObject:
        return self._hub(
            "POST", model(model_id) + "/use-in-studio", model_id, body=payload, keyed=True
        )

    def list_hub_categories(self) -> JsonObject:
        return self._hub("GET", v2("/hub/models/categories"))

    def get_hub_featured(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        return self._hub("GET", v2("/hub/models/featured"), params=page_params(limit, cursor))

    def get_hub_trending(self, days: int = 7) -> JsonObject:
        return self._hub("GET", v2("/hub/models/trending"), params={"days": days})

    def list_hub_starred(
        self, sort_by: str = "date_starred", *, cursor: str | None = None, limit: int = 20
    ) -> JsonObject:
        return self._hub(
            "GET",
            v2("/hub/models/starred"),
            params={"sort_by": sort_by, **page_params(limit, cursor)},
        )

    def list_hub_drafts(self, *, cursor: str | None = None, limit: int | None = None) -> JsonObject:
        return self._hub("GET", v2("/hub/models/drafts"), params=page_params(limit, cursor))

    def report_hub_model(
        self, model_id: str, reason: str, *, details: str, good_faith: bool
    ) -> JsonObject:
        return self._hub(
            "POST",
            model(model_id) + "/report",
            model_id,
            body={"reason": reason, "details": details, "good_faith": good_faith},
            keyed=True,
        )
