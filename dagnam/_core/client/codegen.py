"""Synchronous codegen client methods."""

from __future__ import annotations

from dagnam._core.client.base import BaseDagnamClient
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import raise_for_codegen, response_json_object
from dagnam._core.wire import v2
from dagnam._types import JsonObject


def code_params(framework: str, version_id: str | None) -> dict[str, str]:
    """The query of a generation."""
    params = {"framework": framework}
    if version_id:
        params["version_id"] = version_id
    return params


class CodegenClientMixin(BaseDagnamClient):
    """Codegen resource methods for DagnamClient."""

    def _codegen_request(
        self, method: str, path: str, params: dict[str, str] | None = None
    ) -> JsonObject:
        return response_json_object(
            self._request(
                method,
                path,
                raise_for=raise_for_codegen,
                params=params,
                allow_redirects=ALLOW_REDIRECTS,
            )
        )

    def generate_code(
        self, project_id: str, framework: str = "pytorch", version_id: str | None = None
    ) -> JsonObject:
        """``GET /v2/projects/{id}/code``: ``{files, metadata, ir}``. Nothing is stored."""
        return self._codegen_request(
            "GET",
            v2("/projects/{id}/code", id=project_id),
            code_params(framework, version_id),
        )

    def preview_code(
        self, project_id: str, framework: str = "pytorch", version_id: str | None = None
    ) -> JsonObject:
        """The same read as :meth:`generate_code`."""
        return self.generate_code(project_id, framework, version_id)

    def validate_code(self, project_id: str, version_id: str | None = None) -> JsonObject:
        """``POST /v2/projects/{id}/validate``: ``{is_valid, errors, warnings, infos}``."""
        return self._codegen_request(
            "POST",
            v2("/projects/{id}/validate", id=project_id),
            {"version_id": version_id} if version_id else None,
        )

    def validate_architecture(self, project_id: str, version_id: str | None = None) -> JsonObject:
        return self.validate_code(project_id, version_id=version_id)
