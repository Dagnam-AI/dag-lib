"""Async codegen client mixin."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import CodegenValidationError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

pytestmark = pytest.mark.anyio

PACKAGE = {"files": [], "metadata": {}, "ir": {}}


async def test_generate_and_preview_read_the_one_code_route(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.get("/v2/projects/p1/code").mock(return_value=httpx.Response(200, json=PACKAGE))
    assert await client.generate_code("p1", "flax", "v1") == PACKAGE
    assert dict(route.calls[0].request.url.params) == {"framework": "flax", "version_id": "v1"}
    assert await client.preview_code("p1") == PACKAGE
    assert dict(route.calls[1].request.url.params) == {"framework": "pytorch"}


async def test_validate_code(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post("/v2/projects/p1/validate").mock(
        return_value=httpx.Response(200, json={"is_valid": True})
    )
    await client.validate_code("p1", version_id="v1")
    await client.validate_code("p1")
    await client.validate_architecture("p1")
    assert dict(route.calls[0].request.url.params) == {"version_id": "v1"}
    assert route.call_count == 3


async def test_an_invalid_diagram_is_a_codegen_validation_error(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get("/v2/projects/p1/code").mock(
        return_value=httpx.Response(
            422,
            json={"code": "invalid_diagram", "detail": "no output"},
            headers={"Content-Type": "application/problem+json"},
        )
    )
    with pytest.raises(CodegenValidationError, match="no output"):
        await client.generate_code("p1")
