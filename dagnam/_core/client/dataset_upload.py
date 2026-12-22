"""Reserve storage, transfer a file and acknowledge the received parts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path

from dagnam._core.client.base import BaseDagnamClient
from dagnam._core.client.common import raise_for_upload, response_json_object
from dagnam._core.exceptions import APIError, ResponseError
from dagnam._core.transfer import Presigned, parse_ticket, send
from dagnam._core.wire import v2
from dagnam._types import JsonObject, JsonValue, ResponseLike, ensure_json_object


class FileSource:
    def __init__(self, path: Path):
        self.path = path
        self.size = path.stat().st_size

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[bytes]:
        with self.path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                yield chunk


def fields(**values: JsonValue) -> JsonObject:
    return {key: value for key, value in values.items() if value is not None}


def signed_parts(body: JsonObject) -> list[tuple[int, Presigned]]:
    parts = body.get("parts")
    if not isinstance(parts, list):
        raise ResponseError(200, "missing upload parts")
    result: list[tuple[int, Presigned]] = []
    for part in parts:
        if not isinstance(part, dict) or type(number := part.get("part_number")) is not int:
            raise ResponseError(200, "malformed upload part")
        ticket = parse_ticket({"upload": {"id": str(number)}, "put": part.get("put")})
        assert ticket.put is not None
        result.append((number, ticket.put))
    return result


QUEUE_WAIT = 30.0
"""Seconds a full inspection queue may ask us to wait: the server keeps the upload meanwhile."""


def patient(raise_for: Callable[[ResponseLike], None]) -> Callable[[ResponseLike], None]:
    """``raise_for``, honouring a long ``Retry-After`` on a 429 instead of the usual short cap."""

    def check(response: ResponseLike) -> None:
        try:
            raise_for(response)
        except APIError as exc:
            if exc.status_code == 429:
                exc.retry_after_cap = QUEUE_WAIT
            raise

    return check


class DatasetUploadMixin(BaseDagnamClient):
    def _upload_file(
        self,
        path: str,
        source: FileSource,
        body: JsonObject,
        progress_cb: Callable[[int, int], object] | None = None,
        params: dict[str, str] | None = None,
        raise_for: Callable[[ResponseLike], None] = raise_for_upload,
    ) -> JsonObject:
        response = self._request(
            "POST",
            path,
            json=body,
            params=params,
            idempotent=True,
            raise_for=raise_for,
            allow_redirects=False,
        )
        reservation = response_json_object(response)
        upload = reservation.get("upload")
        identifier = upload.get("id") if isinstance(upload, dict) else None
        if not isinstance(identifier, str) or not identifier:
            raise ResponseError(201, "missing upload id")
        target = path + v2("/{id}", id=identifier).removeprefix(v2(""))

        def sign(numbers: list[int]) -> list[tuple[int, Presigned]]:
            response = self._request(
                "POST",
                target + "/parts",
                json={"part_numbers": numbers},
                idempotent=True,
                raise_for=raise_for,
                allow_redirects=False,
            )
            return signed_parts(response_json_object(response))

        sent = 0

        def progress(count: int) -> None:
            nonlocal sent
            sent = min(sent + count, len(source))
            if progress_cb is not None:
                progress_cb(sent, len(source))

        try:
            rows = send(
                parse_ticket(reservation),
                source,
                api_url=self.api_url,
                request_parts=sign,
                progress=progress,
            )
            done = self._request(
                "POST",
                target + "/complete",
                json={"parts": rows},
                idempotent=True,
                raise_for=patient(raise_for),
                allow_redirects=False,
            )
            return response_json_object(done)
        except BaseException:
            with suppress(Exception):
                self._request(
                    "DELETE", target, raise_for=raise_for, allow_redirects=False, retry=False
                )
            raise

    def upload_dataset(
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
        result = self._upload_file(v2("/datasets/uploads"), source, body, progress_cb)
        return ensure_json_object(result.get("dataset"))

    def upload_dataset_from_url(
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
            self._request(
                "POST",
                v2("/datasets/from-url"),
                json=body,
                idempotent=True,
                raise_for=raise_for_upload,
                allow_redirects=False,
            )
        )
