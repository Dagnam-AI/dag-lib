"""Downloading an evaluation run's predictions with the sync client."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import TYPE_CHECKING, override

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, ChecksumError

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
ROUTE = f"{API}/v2/training/evaluations/r1/predictions"
SIGNED = "https://storage.test/p.jsonl?X-Amz-Signature=secret"
BODY = b'{"index": 0}\n'
DIGEST = hashlib.sha256(BODY).hexdigest()


def _redirect(rmock: RequestsMocker, digest: str) -> None:
    rmock.get(ROUTE, status_code=302, headers={"Location": SIGNED, "X-Checksum-SHA256": digest})


def test_the_file_is_fetched_without_the_key_and_verified(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    _redirect(rmock, DIGEST)
    rmock.get(SIGNED, content=BODY)
    dest = client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert dest.read_bytes() == BODY
    assert "Authorization" not in rmock.request_history[-1].headers


def test_a_direct_answer_with_no_digest_is_saved_with_a_warning(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rmock.get(ROUTE, content=BODY)
    dest = client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert dest.read_bytes() == BODY
    assert "could not be verified" in caplog.text


class _Dropped(io.BytesIO):
    """A body whose connection drops while it is read."""

    @override
    def read(self, size: int | None = -1) -> bytes:
        raise OSError(SIGNED)


def test_a_dropped_connection_leaves_nothing_and_never_names_the_url(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    _redirect(rmock, DIGEST)
    rmock.get(SIGNED, body=_Dropped())
    with pytest.raises(APIError, match="Download failed") as excinfo:
        client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert "secret" not in str(excinfo.value)
    assert list(tmp_path.iterdir()) == []


def test_a_wrong_digest_leaves_nothing(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    _redirect(rmock, "0" * 64)
    rmock.get(SIGNED, content=BODY)
    with pytest.raises(ChecksumError):
        client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", [403, 404, 410])
def test_a_refusal_keeps_its_status(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, status: int
) -> None:
    rmock.get(ROUTE, status_code=status, json={"code": "x"})
    with pytest.raises(APIError) as excinfo:
        client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert excinfo.value.status_code == status


@pytest.mark.parametrize(
    "answer", [{"status_code": 403, "text": SIGNED}, {"exc": requests.ConnectionError(SIGNED)}]
)
def test_a_storage_failure_never_names_the_url(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, answer: dict[str, object]
) -> None:
    _redirect(rmock, DIGEST)
    rmock.get(SIGNED, **answer)
    with pytest.raises(APIError) as excinfo:
        client.download_evaluation_predictions("r1", tmp_path / "p.jsonl")
    assert "secret" not in str(excinfo.value)
