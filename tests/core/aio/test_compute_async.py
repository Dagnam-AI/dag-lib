"""Compute choices on the training API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter


@pytest.mark.anyio
async def test_options_are_posted_and_returned_untouched(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    answer = {"default": None, "options": [], "nothing_fits": "Too large"}
    path = "/v2/training/compute-options"
    mock.post(path).mock(return_value=httpx.Response(200, json=answer))
    assert await client.training_compute_options({"project_id": "p"}) == answer
