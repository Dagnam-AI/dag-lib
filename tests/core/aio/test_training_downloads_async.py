"""Async twin of ``tests/core/client/test_training_downloads.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import TrainingJobNotFoundError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

CODE = "/v2/training/jobs/j1/code"
PACKAGE = {"files": [{"name": "train.py", "content": "x = 1\n"}], "ir": {"nodes": []}}


async def test_training_code_is_returned_untouched(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.get(CODE).mock(return_value=httpx.Response(200, json=PACKAGE))
    assert await client.get_training_code("j1") == PACKAGE
    assert route.called


async def test_training_code_404_is_job_not_found(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get(CODE).mock(
        return_value=httpx.Response(
            404,
            content=b'{"code": "not_found", "title": "Not found"}',
            headers={"Content-Type": "application/problem+json"},
        )
    )
    with pytest.raises(TrainingJobNotFoundError):
        await client.get_training_code("j1")
