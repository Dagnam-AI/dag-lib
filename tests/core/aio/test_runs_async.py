"""Async run reports and transfer."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.tar_stream import FileStream

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter
pytestmark = pytest.mark.anyio
RUN = "/v2/training/jobs/j/run"


async def test_run_reports(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.post(RUN + "-token").mock(return_value=httpx.Response(200, json={"token": "rt"}))
    await client.mint_run_token("j")
    mock.get(RUN + "/inputs").mock(return_value=httpx.Response(200, json={}))
    mock.post(RUN + "/end").mock(return_value=httpx.Response(200, json={"status": "completed"}))
    mock.post(RUN + "/evaluation-results").mock(
        return_value=httpx.Response(200, json={"stored": 1})
    )
    assert await client.get_run_inputs("j") == {}
    assert await client.post_evaluation_results("j", [{"value": 1}]) == {"stored": 1}
    push = RUN + "/checkpoints"
    path = tmp_path / "w.pt"
    path.write_bytes(b"x")
    mock.post(push).mock(
        return_value=httpx.Response(
            201, json={"upload": {"id": "u"}, "multipart": {"part_count": 1, "part_bytes": 1}}
        )
    )
    mock.post(push + "/u/parts").mock(
        return_value=httpx.Response(
            200,
            json={
                "parts": [
                    {
                        "part_number": 1,
                        "put": {"method": "PUT", "url": "https://store.test/key", "headers": {}},
                    }
                ]
            },
        )
    )
    put = mock.put("https://store.test/key").mock(
        return_value=httpx.Response(200, headers={"etag": "tag"})
    )
    mock.post(push + "/u/complete").mock(return_value=httpx.Response(201, json={"id": "c"}))
    result = await client.push_checkpoint("j", FileStream(path), epoch=1, step=1, name=path.name)
    assert result["checkpoint_id"] == "c"
    assert "Authorization" not in put.calls[0].request.headers
    assert await client.end_run("j", status="completed") == {"status": "completed"}


async def test_an_artifact_is_reserved_by_type_with_its_digest_then_completed(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    client.bind_run_token("j", "run")
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"abc")
    reserve = mock.post(RUN + "/artifacts").mock(
        return_value=httpx.Response(
            201,
            json={
                "upload": {"id": "u"},
                "put": {"method": "PUT", "url": "https://store.test/a", "headers": {}},
            },
        )
    )
    mock.put("https://store.test/a").mock(return_value=httpx.Response(200))
    mock.post(RUN + "/artifacts/u/complete").mock(
        return_value=httpx.Response(200, json={"id": "a"})
    )
    assert await client.upload_run_artifact("j", path, name="weights", sha256="d") == {"id": "a"}
    assert b'"sha256"' in reserve.calls[0].request.content
