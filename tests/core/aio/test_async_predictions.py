"""Downloading an evaluation run's predictions with the async client."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import APIError, ChecksumError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

SIGNED = "https://storage.test/p.jsonl?X-Amz-Signature=secret"
BODY = b'{"index": 0}\n'


def _files(folder: Path) -> list[Path]:
    return list(folder.iterdir())


def _redirect(mock: RespxMockRouter, digest: str) -> None:
    mock.get("/v2/training/evaluations/r1/predictions").mock(
        return_value=httpx.Response(302, headers={"Location": SIGNED, "X-Checksum-SHA256": digest})
    )


async def test_async_predictions_are_verified(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    _redirect(mock, hashlib.sha256(BODY).hexdigest())
    mock.get(SIGNED).mock(return_value=httpx.Response(200, content=BODY))
    dest = await client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert dest.read_bytes() == BODY


async def test_async_predictions_answered_directly_are_saved(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get("/v2/training/evaluations/r1/predictions").mock(
        return_value=httpx.Response(200, content=BODY)
    )
    dest = await client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert dest.read_bytes() == BODY


@pytest.mark.parametrize("status", [403, 404, 410])
async def test_async_refusal_keeps_its_status(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path, status: int
) -> None:
    mock.get("/v2/training/evaluations/r1/predictions").mock(
        return_value=httpx.Response(status, json={"code": "x"})
    )
    with pytest.raises(APIError) as excinfo:
        await client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert excinfo.value.status_code == status
    assert _files(tmp_path) == []


async def test_async_storage_refusal_leaves_nothing_and_never_names_the_url(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    _redirect(mock, "0" * 64)
    mock.get(SIGNED).mock(return_value=httpx.Response(403, text=SIGNED))
    with pytest.raises(APIError) as excinfo:
        await client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert excinfo.value.status_code == 403
    assert "secret" not in str(excinfo.value)
    assert _files(tmp_path) == []


async def test_async_predictions_with_a_wrong_digest_leave_nothing(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    _redirect(mock, "0" * 64)
    mock.get(SIGNED).mock(return_value=httpx.Response(200, content=BODY))
    with pytest.raises(ChecksumError):
        await client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert _files(tmp_path) == []


async def test_async_storage_failure_never_names_the_url(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    _redirect(mock, "0" * 64)
    mock.get(SIGNED).mock(side_effect=httpx.ReadError(SIGNED))
    with pytest.raises(APIError) as excinfo:
        await client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert "secret" not in str(excinfo.value)
