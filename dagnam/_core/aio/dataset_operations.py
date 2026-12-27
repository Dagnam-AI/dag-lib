"""Dataset version actions and reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.common import (
    raise_for_dataset,
    raise_for_generic,
    response_json_object,
)
from dagnam._core.client.dataset_upload import fields
from dagnam._core.client.deployment_notes import note_if_may_stand
from dagnam._core.exceptions import DagnamError
from dagnam._core.pagination import page_params
from dagnam._core.wire import v2
from dagnam._types import JsonObject, JsonValue, QueryParams


class AsyncDatasetOperationsMixin(BaseAsyncDagnamClient):
    async def _dataset(
        self,
        method: str,
        path: str,
        dataset_id: str,
        *,
        body: JsonObject | None = None,
        params: QueryParams | None = None,
    ) -> JsonObject:
        response = await self._request(
            method,
            path,
            json=body,
            params=params,
            raise_for=lambda r: raise_for_dataset(r, dataset_id),
            idempotent=method == "POST",
        )
        return response_json_object(response)

    async def get_dataset_operation(self, dataset_id: str, operation_id: str) -> JsonObject:
        return await self._dataset(
            "GET", v2("/datasets/{d}/operations/{o}", d=dataset_id, o=operation_id), dataset_id
        )

    async def start_dataset_operation(
        self, dataset_id: str, version_id: str, kind: str, params: JsonObject
    ) -> JsonObject:
        return await self._dataset(
            "POST",
            v2("/datasets/{d}/versions/{v}/operations", d=dataset_id, v=version_id),
            dataset_id,
            body={"kind": kind, "params": params},
        )

    async def scan_pii(
        self, dataset_id: str, version_id: str, policy: Mapping[str, str] | None = None
    ) -> JsonObject:
        return await self.start_dataset_operation(
            dataset_id,
            version_id,
            "pii_scan",
            {"policy": dict[str, JsonValue](policy)} if policy else {},
        )

    async def create_explicit_splits(
        self, dataset_id: str, version_id: str, memberships: Mapping[str, Sequence[int]]
    ) -> JsonObject:
        rows: JsonObject = {key: list(values) for key, values in memberships.items()}
        return await self.start_dataset_operation(
            dataset_id, version_id, "explicit_split", {"member_row_indices": rows}
        )

    async def split_by_ratio(
        self,
        dataset_id: str,
        version_id: str,
        ratios: Mapping[str, float],
        *,
        seed: int | None = None,
    ) -> JsonObject:
        return await self._dataset(
            "POST",
            v2("/datasets/{d}/versions/{v}/splits/ratio", d=dataset_id, v=version_id),
            dataset_id,
            body=fields(ratios=dict[str, JsonValue](ratios), seed=seed),
        )

    async def list_version_reports(
        self, dataset_id: str, version_id: str, *, cursor: str | None = None
    ) -> JsonObject:
        return await self._dataset(
            "GET",
            v2("/datasets/{d}/versions/{v}/reports", d=dataset_id, v=version_id),
            dataset_id,
            params=page_params(None, cursor),
        )

    async def list_dataset_runs(self, dataset_id: str, *, cursor: str | None = None) -> JsonObject:
        return await self._dataset(
            "GET",
            v2("/datasets/{d}/runs", d=dataset_id),
            dataset_id,
            params=page_params(None, cursor),
        )

    async def delete_dataset_version(self, dataset_id: str, version_id: str) -> None:
        """Sent once, as the sync twin."""
        try:
            await self._request(
                "DELETE",
                v2("/datasets/{d}/versions/{v}", d=dataset_id, v=version_id),
                raise_for=lambda r: raise_for_dataset(r, dataset_id),
                retry=False,
            )
        except DagnamError as exc:
            note_if_may_stand(
                exc,
                "The version may have been deleted. Before trying again, list the versions"
                f" (dagnam dataset versions {dataset_id}).",
            )
            raise

    async def list_deleted_datasets(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        response = await self._request(
            "GET",
            v2("/datasets/deleted"),
            params=page_params(limit, cursor),
            raise_for=raise_for_generic,
        )
        return response_json_object(response)

    async def restore_dataset(self, dataset_id: str) -> JsonObject:
        return await self._dataset("POST", v2("/datasets/{d}/restore", d=dataset_id), dataset_id)

    async def cancel_dataset_operation(self, dataset_id: str, operation_id: str) -> JsonObject:
        """Sent once, as the sync twin."""
        try:
            response = await self._request(
                "POST",
                v2("/datasets/{d}/operations/{o}/cancel", d=dataset_id, o=operation_id),
                raise_for=lambda r: raise_for_dataset(r, dataset_id),
            )
        except DagnamError as exc:
            note_if_may_stand(
                exc,
                "The cancel may have been made. Cancelling an operation that is already over"
                " is refused with operation_not_cancellable.",
            )
            raise
        return response_json_object(response)
