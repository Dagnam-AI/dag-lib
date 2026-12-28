"""Wire-level coverage for checkpoint export, the continue quote and the run archive."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import requests

from dagnam._core.exceptions import APIError, AuthError

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

    from dagnam._core.client import DagnamClient

JOB = "https://api.test/v2/training/jobs/j1"
RESTORE = f"{JOB}/checkpoints/c1/restore"


def test_export_sends_only_what_was_given(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(RESTORE, status_code=201, json={"id": "j2"})
    assert client.export_checkpoint("j1", "c1") == {"id": "j2"}
    assert rmock.last_request.json() == {"export_only": True}
    assert rmock.last_request.headers["Idempotency-Key"]
    client.export_checkpoint("j1", "c1", rate_id="r1", max_duration_seconds=60)
    assert rmock.last_request.json() == {
        "export_only": True,
        "rate_id": "r1",
        "max_duration_seconds": 60,
    }


def test_the_continue_quote_is_read(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{JOB}/continue-quote", json={"class": "gpu-a", "rate_id": "r1"})
    assert client.get_continue_quote("j1") == {"class": "gpu-a", "rate_id": "r1"}


def test_an_archive_is_asked_for_once(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{JOB}/archive", status_code=503)
    with pytest.raises(APIError):
        client.request_run_archive("j1")
    assert rmock.call_count == 1
    rmock.post(f"{JOB}/archive", status_code=202, json={"id": "a1", "status": "pending"})
    assert client.request_run_archive("j1") == {"id": "a1", "status": "pending"}
    assert rmock.last_request.body is None


ARCHIVE = f"{JOB}/archive"


@pytest.mark.parametrize("parts", [["logs", "code"], []])
def test_parts_are_sent_as_given(
    client: DagnamClient, rmock: RequestsMocker, parts: list[str]
) -> None:
    rmock.post(ARCHIVE, status_code=202, json={"id": "a1", "parts": parts})
    assert client.request_run_archive("j1", parts) == {"id": "a1", "parts": parts}
    assert rmock.last_request.json() == {"parts": parts}


def test_one_part_as_text_is_that_part(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ARCHIVE, status_code=202, json={"id": "a1"})
    client.request_run_archive("j1", "logs")
    assert rmock.last_request.json() == {"parts": ["logs"]}


def test_no_parts_sends_no_body(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ARCHIVE, status_code=202, json={"id": "a1"})
    client.request_run_archive("j1", None)
    assert rmock.last_request.body is None


def test_a_422_for_parts_names_them(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(
        ARCHIVE,
        status_code=422,
        json={"code": "validation_failed", "title": "Unprocessable Entity", "detail": "parts"},
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(APIError, match="parts") as refused:
        client.request_run_archive("j1", ["weights"])
    assert (refused.value.status_code, refused.value.code) == (422, "validation_failed")


def test_the_archive_state_is_read(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(ARCHIVE, json={"id": "a1", "status": "processing"})
    assert client.get_run_archive("j1") == {"id": "a1", "status": "processing"}


@pytest.mark.parametrize(("status", "text"), [(404, "No archive"), (409, "still being")])
def test_an_archive_that_cannot_be_given_says_why(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, status: int, text: str
) -> None:
    body = {"detail": "The export is still being prepared; try again shortly"}
    rmock.get(f"{ARCHIVE}/download", status_code=status, json=body)
    with pytest.raises(APIError, match=text):
        client.download_run_archive("j1", tmp_path / "run.zip")
    assert not (tmp_path / "run.zip").exists()


def test_the_archive_is_saved_without_sending_the_key_to_storage(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    signed = "https://storage.test/run.zip?signature=s"
    rmock.get(f"{ARCHIVE}/download", status_code=302, headers={"Location": signed})
    rmock.get(signed, content=b"zipped")
    saved = client.download_run_archive("j1", tmp_path / "run.zip")
    assert saved.read_bytes() == b"zipped"
    assert "Authorization" not in rmock.last_request.headers


def test_a_storage_refusal_names_no_url(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    signed = "https://storage.test/run.zip?signature=s"
    rmock.get(f"{ARCHIVE}/download", status_code=302, headers={"Location": signed})
    rmock.get(signed, status_code=403)
    with pytest.raises(APIError) as raised:
        client.download_run_archive("j1", tmp_path / "run.zip")
    assert "signature" not in str(raised.value)


def test_a_broken_transfer_names_no_url(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rmock.get(f"{ARCHIVE}/download", content=b"z")

    def broken(*_: object, **__: object) -> Path:
        raise requests.ConnectionError("https://storage.test/run.zip?signature=s")

    monkeypatch.setattr(client, "_stream_response_to_file", broken)
    with pytest.raises(APIError, match="Download failed: ConnectionError"):
        client.download_run_archive("j1", tmp_path / "run.zip")


@pytest.mark.parametrize(
    ("settings", "body"), [({}, None), ({"max_credits": None}, {"max_credits": None})]
)
def test_restart_sends_a_body_only_with_a_setting(
    client: DagnamClient,
    rmock: RequestsMocker,
    settings: dict[str, int | None],
    body: dict[str, int | None] | None,
) -> None:
    rmock.post(f"{JOB}/restart", status_code=201, json={"id": "j2"})
    client.restart_training_job("j1", idempotency_key=None, **settings)
    assert (rmock.last_request.json() if rmock.last_request.body else None) == body


RUN_STARTS: list[tuple[str, tuple[str, ...], str]] = [
    ("export_checkpoint", ("j1", "c1"), f"{JOB}/checkpoints/c1/restore"),
    ("restore_from_checkpoint", ("j1", "c1"), f"{JOB}/checkpoints/c1/restore"),
    ("restart_training_job", ("j1",), f"{JOB}/restart"),
    ("resume_training_job", ("j1",), f"{JOB}/resume"),
]


@pytest.mark.parametrize(("method", "ids", "url"), RUN_STARTS)
def test_a_run_start_with_no_answer_names_the_key_it_sent(
    client: DagnamClient, rmock: RequestsMocker, method: str, ids: tuple[str, ...], url: str
) -> None:
    client._sleep = lambda _seconds: None
    rmock.post(url, exc=requests.ConnectionError)
    with pytest.raises(APIError, match="run may have been created") as lost:
        getattr(client, method)(*ids)
    sent = {request.headers["Idempotency-Key"] for request in rmock.request_history}
    assert len(rmock.request_history) > 1
    assert len(sent) == 1
    assert sent.pop() in lost.value.message
    rmock.post(url, status_code=201, json={"id": "j2"})
    assert getattr(client, method)(*ids, idempotency_key="mine") == {"id": "j2"}
    assert rmock.last_request.headers["Idempotency-Key"] == "mine"


@pytest.mark.parametrize(("method", "ids", "url"), RUN_STARTS)
def test_a_refused_run_start_names_no_key(
    client: DagnamClient, rmock: RequestsMocker, method: str, ids: tuple[str, ...], url: str
) -> None:
    rmock.post(url, status_code=422, json={"detail": "bad"})
    with pytest.raises(APIError) as refused:
        getattr(client, method)(*ids, idempotency_key="mine")
    assert "mine" not in refused.value.message


def test_a_lost_try_then_a_401_still_names_the_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    client._sleep = lambda _seconds: None
    rmock.post(
        f"{JOB}/restart",
        [{"exc": requests.ConnectionError}, {"status_code": 401, "json": {"detail": "no"}}],
    )
    with pytest.raises(AuthError) as lost:
        client.restart_training_job("j1", idempotency_key="mine")
    assert "idempotency key mine within 24 hours" in lost.value.__notes__[0]


def test_an_interrupted_run_start_names_the_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{JOB}/resume", exc=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt) as stopped:
        client.resume_training_job("j1", idempotency_key="mine")
    assert "idempotency key mine" in stopped.value.__notes__[0]
