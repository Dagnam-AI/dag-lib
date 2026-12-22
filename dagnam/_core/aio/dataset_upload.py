"""Reserve storage, transfer a file and acknowledge the received parts."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.aio.transfer import asend
from dagnam._core.client.common import raise_for_upload, response_json_object
from dagnam._core.client.dataset_upload import FileSource, fields, patient, signed_parts
from dagnam._core.exceptions import ResponseError
from dagnam._core.transfer import Presigned, parse_ticket
from dagnam._core.wire import v2
from dagnam._types import JsonObject, ResponseLike, ensure_json_object


class AsyncDatasetUploadMixin(BaseAsyncDagnamClient):
    async def _upload_file(
        self,
        path: str,
        source: FileSource,
        body: JsonObject,
        progress_cb: Callable[[int, int], object] | None = None,
        params: dict[str, str] | None = None,
        raise_for: Callable[[ResponseLike], None] = raise_for_upload,
    ) -> JsonObject:
        response = await self._request(
            "POST", path, json=body, params=params, idempotent=True, raise_for=raise_for
        )
        reservation = response_json_object(response)
        upload = reservation.get("upload")
        identifier = upload.get("id") if isinstance(upload, dict) else None
        if not isinstance(identifier, str) or not identifier:
            raise ResponseError(201, "missing upload id")
        target = path + v2("/{id}", id=identifier).removeprefix(v2(""))

        async def sign(numbers: list[int]) -> list[tuple[int, Presigned]]:
            response = await self._request(
                "POST",
                target + "/parts",
                json={"part_numbers": list(numbers)},
                idempotent=True,
                raise_for=raise_for,
            )
            return signed_parts(response_json_object(response))

        sent = 0

        def progress(count: int) -> None:
            nonlocal sent
            sent = min(sent + count, len(source))
            if progress_cb is not None:
                progress_cb(sent, len(source))

        try:
            rows = await asend(
                parse_ticket(reservation),
                source,
                api_url=self.api_url,
                request_parts=sign,
                progress=progress,
            )
            done = await self._request(
                "POST",
                target + "/complete",
                json={"parts": list(rows)},
                idempotent=True,
                raise_for=patient(raise_for),
            )
            return response_json_object(done)
        except BaseException:
            with suppress(Exception):
                await self._request("DELETE", target)
            raise

    async def upload_dataset(
        self,
        file_path: str | Path,
        name: str,
        dataset_type: str,
        format: str,
        description: str | None = None,
        visibility: str = "private",
        license: str | None = None,
        progress_cb: Callable[[int, int], object] | None = None,
    ) -> JsonObject:
        source = FileSource(Path(file_path))
        body = fields(
            filename=source.path.name,
            size_bytes=len(source),
            name=name,
            dataset_type=dataset_type,
            format=format,
            description=description,
            visibility=visibility,
            license=license,
        )
        result = await self._upload_file(v2("/datasets/uploads"), source, body, progress_cb)
        return ensure_json_object(result.get("dataset"))

    async def upload_dataset_from_url(
        self,
        url: str,
        name: str,
        dataset_type: str,
        format: str,
        description: str | None = None,
        visibility: str = "private",
    ) -> JsonObject:
        body = fields(
            url=url,
            name=name,
            dataset_type=dataset_type,
            format=format,
            description=description,
            visibility=visibility,
        )
        return response_json_object(
            await self._request(
                "POST",
                v2("/datasets/from-url"),
                json=body,
                idempotent=True,
                raise_for=raise_for_upload,
            )
        )
