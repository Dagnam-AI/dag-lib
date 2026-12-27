"""Wire-level coverage for checkpoint export, the continue quote and the run archive."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dagnam._core.exceptions import APIError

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
