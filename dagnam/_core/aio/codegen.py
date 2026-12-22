"""Async codegen client methods."""

from __future__ import annotations

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.codegen import code_params
from dagnam._core.client.common import raise_for_codegen, response_json_object
from dagnam._core.wire import v2
from dagnam._types import JsonObject, QueryParams


class AsyncCodegenMixin(BaseAsyncDagnamClient):
    """Async Codegen resource methods."""

    async def _codegen_req(
        self, method: str, path: str, params: QueryParams | None = None
    ) -> JsonObject:
        return response_json_object(
            await self._request(method, path, params=params, raise_for=raise_for_codegen)
        )

    async def generate_code(
        self, project_id: str, framework: str = "pytorch", version_id: str | None = None
    ) -> JsonObject:
        """``GET /v2/projects/{id}/code``: ``{files, metadata, ir}``. Nothing is stored."""
        return await self._codegen_req(
            "GET",
            v2("/projects/{id}/code", id=project_id),
            dict(code_params(framework, version_id)),
        )

    async def preview_code(
        self, project_id: str, framework: str = "pytorch", version_id: str | None = None
    ) -> JsonObject:
        """The same read as :meth:`generate_code`."""
        return await self.generate_code(project_id, framework, version_id)

    async def validate_code(self, project_id: str, version_id: str | None = None) -> JsonObject:
        """``POST /v2/projects/{id}/validate``: ``{is_valid, errors, warnings, infos}``."""
        return await self._codegen_req(
            "POST",
            v2("/projects/{id}/validate", id=project_id),
            {"version_id": version_id} if version_id else None,
        )

    async def validate_architecture(
        self, project_id: str, version_id: str | None = None
    ) -> JsonObject:
        return await self.validate_code(project_id, version_id=version_id)
