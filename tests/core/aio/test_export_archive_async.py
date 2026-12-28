"""Async mirror of ``tests/core/client/test_export_archive.py``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.exceptions import APIError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

    from dagnam._core.aio import AsyncDagnamClient

pytestmark = pytest.mark.anyio

JOB = "/v2/training/jobs/j1"


async def test_export_sends_only_what_was_given(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{JOB}/checkpoints/c1/restore").mock(
        return_value=httpx.Response(201, json={"id": "j2"})
    )
    assert await client.export_checkpoint("j1", "c1") == {"id": "j2"}
    assert json.loads(route.calls[-1].request.content) == {"export_only": True}
    await client.export_checkpoint("j1", "c1", rate_id="r1", max_duration_seconds=60)
    assert json.loads(route.calls[-1].request.content) == {
        "export_only": True,
        "rate_id": "r1",
        "max_duration_seconds": 60,
    }


async def test_the_continue_quote_is_read(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(f"{JOB}/continue-quote").mock(
        return_value=httpx.Response(200, json={"class": "gpu-a"})
    )
    assert await client.get_continue_quote("j1") == {"class": "gpu-a"}


async def test_an_archive_is_asked_for_once(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(f"{JOB}/archive").mock(return_value=httpx.Response(503))
    with pytest.raises(APIError):
        await client.request_run_archive("j1")
    assert route.call_count == 1
    route.mock(return_value=httpx.Response(202, json={"id": "a1"}))
    assert await client.request_run_archive("j1") == {"id": "a1"}
    assert route.calls[-1].request.content == b""


ARCHIVE = f"{JOB}/archive"
SIGNED = "https://storage.test/run.zip"


@pytest.mark.parametrize("parts", [["logs", "code"], []])
async def test_parts_are_sent_as_given(
    client: AsyncDagnamClient, mock: RespxMockRouter, parts: list[str]
) -> None:
    route = mock.post(ARCHIVE).mock(return_value=httpx.Response(202, json={"id": "a1"}))
    assert await client.request_run_archive("j1", parts) == {"id": "a1"}
    assert json.loads(route.calls[-1].request.content) == {"parts": parts}


async def test_one_part_as_text_is_that_part(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(ARCHIVE).mock(return_value=httpx.Response(202, json={"id": "a1"}))
    await client.request_run_archive("j1", "logs")
    assert json.loads(route.calls[-1].request.content) == {"parts": ["logs"]}


async def test_no_parts_sends_no_body(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post(ARCHIVE).mock(return_value=httpx.Response(202, json={"id": "a1"}))
    await client.request_run_archive("j1", None)
    assert route.calls[-1].request.content == b""


async def test_a_422_for_parts_names_them(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.post(ARCHIVE).mock(
        return_value=httpx.Response(
            422,
            json={"code": "validation_failed", "title": "Unprocessable Entity", "detail": "parts"},
            headers={"Content-Type": "application/problem+json"},
        )
    )
    with pytest.raises(APIError, match="parts") as refused:
        await client.request_run_archive("j1", ["weights"])
    assert (refused.value.status_code, refused.value.code) == (422, "validation_failed")


async def test_the_archive_state_is_read(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(ARCHIVE).mock(return_value=httpx.Response(200, json={"status": "processing"}))
    assert await client.get_run_archive("j1") == {"status": "processing"}


async def test_the_archive_is_saved_without_sending_the_key_to_storage(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(f"{ARCHIVE}/download").mock(
        return_value=httpx.Response(302, headers={"Location": SIGNED})
    )
    storage = mock.get(SIGNED).mock(return_value=httpx.Response(200, content=b"zipped"))
    saved = await client.download_run_archive("j1", tmp_path / "run.zip")
    assert saved.read_bytes() == b"zipped"
    assert "authorization" not in storage.calls[-1].request.headers


async def test_a_direct_answer_is_saved(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(f"{ARCHIVE}/download").mock(return_value=httpx.Response(200, content=b"zipped"))
    saved = await client.download_run_archive("j1", tmp_path / "run.zip")
    assert saved.read_bytes() == b"zipped"


@pytest.mark.parametrize(("status", "text"), [(404, "No archive"), (409, "still being")])
async def test_an_archive_that_cannot_be_given_says_why(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path, status: int, text: str
) -> None:
    body = {"detail": "The export is still being prepared; try again shortly"}
    mock.get(f"{ARCHIVE}/download").mock(return_value=httpx.Response(status, json=body))
    with pytest.raises(APIError, match=text):
        await client.download_run_archive("j1", tmp_path / "run.zip")


@pytest.mark.parametrize(
    "storage", [httpx.Response(403), httpx.ConnectError("https://storage.test/?signature=s")]
)
async def test_a_storage_failure_names_no_url(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    tmp_path: Path,
    storage: httpx.Response | Exception,
) -> None:
    mock.get(f"{ARCHIVE}/download").mock(
        return_value=httpx.Response(302, headers={"Location": SIGNED})
    )
    mock.get(SIGNED).mock(side_effect=[storage])
    with pytest.raises(APIError) as raised:
        await client.download_run_archive("j1", tmp_path / "run.zip")
    assert "signature" not in str(raised.value)


@pytest.mark.parametrize(
    ("settings", "body"), [({}, b""), ({"max_credits": 9}, b'{"max_credits":9}')]
)
async def test_restart_sends_a_body_only_with_a_setting(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    settings: dict[str, int],
    body: bytes,
) -> None:
    route = mock.post(f"{JOB}/restart").mock(return_value=httpx.Response(201, json={"id": "j2"}))
    await client.restart_training_job("j1", idempotency_key=None, **settings)
    assert route.calls[-1].request.content.replace(b" ", b"") == body


RUN_STARTS: list[tuple[str, tuple[str, ...], str]] = [
    ("export_checkpoint", ("j1", "c1"), f"{JOB}/checkpoints/c1/restore"),
    ("restore_from_checkpoint", ("j1", "c1"), f"{JOB}/checkpoints/c1/restore"),
    ("restart_training_job", ("j1",), f"{JOB}/restart"),
    ("resume_training_job", ("j1",), f"{JOB}/resume"),
]


@pytest.mark.parametrize(("method", "ids", "url"), RUN_STARTS)
async def test_a_run_start_with_no_answer_names_the_key_it_sent(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    ids: tuple[str, ...],
    url: str,
) -> None:
    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr(client, "_async_sleep", no_wait)
    route = mock.post(url).mock(side_effect=httpx.ConnectError("gone"))
    with pytest.raises(APIError, match="idempotency key mine"):
        await getattr(client, method)(*ids, idempotency_key="mine")
    assert route.call_count > 1
    assert {call.request.headers["Idempotency-Key"] for call in route.calls} == {"mine"}
