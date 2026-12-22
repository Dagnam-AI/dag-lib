"""Coverage for checkpoint sync mixins."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
import requests_mock as rm_module
from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    AccountPendingDeletionError,
    APIError,
    AuthError,
    CheckpointNotFoundError,
    PermissionDeniedError,
    TrainingJobNotFoundError,
)

API = "https://api.test"


@pytest.fixture
def client() -> DagnamClient:
    return DagnamClient(API, "k")


@pytest.fixture
def rmock():
    with rm_module.Mocker() as m:
        yield m


# ---------------------------------------------------------------- checkpoints


def test_list_checkpoints(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/job1/checkpoints", json={"items": [{"id": "c1"}]})
    assert client.list_checkpoints("job1") == [{"id": "c1"}]


def test_list_checkpoints_404(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/training/jobs/job1/checkpoints",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(TrainingJobNotFoundError):
        client.list_checkpoints("job1")


def test_list_checkpoints_401(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/job1/checkpoints", status_code=401)
    with pytest.raises(AuthError):
        client.list_checkpoints("job1")


def test_list_checkpoints_500(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/training/jobs/job1/checkpoints", status_code=500, text="boom")
    client._sleep = lambda _s: None  # 500 is transient on a GET → retried; don't sleep
    with pytest.raises(APIError):
        client.list_checkpoints("job1")


def test_list_checkpoints_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/training/jobs/job1/checkpoints",
        [{"status_code": 503}, {"status_code": 200, "json": {"items": [{"id": "c1"}]}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.list_checkpoints("job1") == [{"id": "c1"}]
    assert rmock.call_count == 2


def test_list_checkpoints_404_not_retried(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/training/jobs/job1/checkpoints",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
    )
    client._sleep = lambda _s: None
    with pytest.raises(TrainingJobNotFoundError):
        client.list_checkpoints("job1")
    assert rmock.call_count == 1


def test_list_checkpoints_connectionerror(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/v2/training/jobs/job1/checkpoints", exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Request failed"):
        client.list_checkpoints("job1")


def test_list_checkpoints_timeout(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{API}/v2/training/jobs/job1/checkpoints", exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request failed"):
        client.list_checkpoints("job1")


def test_download_checkpoint_stream(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    rmock.get(url, content=b"weights", headers={"X-Checksum-SHA256": "abc"})
    dest = tmp_path / "ckpt.bin"
    written, checksum = client.download_checkpoint_stream("job1", "ckpt1", dest)
    assert written == dest
    assert checksum == "abc"
    assert dest.read_bytes() == b"weights"


def test_download_checkpoint_stream_307_redirect_to_presigned(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    """A 307 to a presigned URL is followed; the API key is NOT forwarded."""
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    presigned = "https://bucket.s3.example.com/ckpt1?sig=xyz"
    rmock.get(
        url,
        status_code=307,
        headers={"Location": presigned},
    )
    rmock.get(presigned, content=b"weights", headers={"X-Checksum-SHA256": "sha-from-s3"})
    dest = tmp_path / "ckpt.bin"
    written, checksum = client.download_checkpoint_stream("job1", "ckpt1", dest)
    assert written == dest
    assert dest.read_bytes() == b"weights"
    assert checksum == "sha-from-s3"
    # The presigned URL (the last request) must not receive the Bearer auth header.
    presigned_req = rmock.last_request
    assert "Authorization" not in presigned_req.headers


def test_download_checkpoint_stream_308_redirect(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    """A 308 redirect is followed identically to a 307."""
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    presigned = "https://bucket.s3.example.com/ckpt1?sig=abc"
    rmock.get(url, status_code=308, headers={"Location": presigned})
    rmock.get(presigned, content=b"bytes")
    dest = tmp_path / "ckpt.bin"
    written, checksum = client.download_checkpoint_stream("job1", "ckpt1", dest)
    assert written == dest
    assert dest.read_bytes() == b"bytes"
    assert checksum is None


def test_download_checkpoint_stream_redirect_checksum_from_original(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    """The checksum header on the redirect response itself is honored."""
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    presigned = "https://bucket.s3.example.com/ckpt1?sig=def"
    rmock.get(
        url,
        status_code=307,
        headers={"Location": presigned, "X-Checksum-SHA256": "sha-from-api"},
    )
    rmock.get(presigned, content=b"weights")
    dest = tmp_path / "ckpt.bin"
    written, checksum = client.download_checkpoint_stream("job1", "ckpt1", dest)
    assert written == dest
    assert checksum == "sha-from-api"


def test_download_checkpoint_stream_redirect_missing_location(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    """A redirect with no Location header surfaces as an APIError."""
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    rmock.get(url, status_code=307)
    with pytest.raises(APIError):
        client.download_checkpoint_stream("job1", "ckpt1", tmp_path / "x")


def test_download_checkpoint_stream_presigned_connectionerror(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    """A connection failure fetching the presigned URL maps to APIError."""
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    presigned = "https://bucket.s3.example.com/ckpt1?sig=xyz"
    rmock.get(url, status_code=307, headers={"Location": presigned})
    rmock.get(presigned, exc=requests.ConnectionError("nope"))
    with pytest.raises(APIError, match="Connection failed"):
        client.download_checkpoint_stream("job1", "ckpt1", tmp_path / "x")


def test_download_checkpoint_stream_presigned_timeout(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    """A timeout fetching the presigned URL maps to APIError."""
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    presigned = "https://bucket.s3.example.com/ckpt1?sig=xyz"
    rmock.get(url, status_code=307, headers={"Location": presigned})
    rmock.get(presigned, exc=requests.Timeout("slow"))
    with pytest.raises(APIError, match="Request timed out"):
        client.download_checkpoint_stream("job1", "ckpt1", tmp_path / "x")


def test_download_checkpoint_stream_401(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    rmock.get(url, status_code=401)
    with pytest.raises(AuthError):
        client.download_checkpoint_stream("job1", "ckpt1", tmp_path / "x")


def test_download_checkpoint_stream_404(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    rmock.get(url, status_code=404, headers={"Content-Type": "application/problem+json"})
    with pytest.raises(CheckpointNotFoundError):
        client.download_checkpoint_stream("job1", "ckpt1", tmp_path / "x")


def test_download_checkpoint_stream_500(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    rmock.get(url, status_code=500, text="boom")
    with pytest.raises(APIError):
        client.download_checkpoint_stream("job1", "ckpt1", tmp_path / "x")


_DOWNLOAD_REFUSALS = [
    pytest.param(
        {"detail": {"error": "account_pending_deletion", "message": "Scheduled."}},
        AccountPendingDeletionError,
        id="pending-deletion",
    ),
    pytest.param(
        {"detail": {"error": "insufficient_scope", "message": "Needs read."}},
        PermissionDeniedError,
        id="insufficient-scope",
    ),
]


@pytest.mark.parametrize(("payload", "exc_type"), _DOWNLOAD_REFUSALS)
def test_download_checkpoint_stream_maps_refusals_like_every_other_route(
    client: DagnamClient,
    rmock: RequestsMocker,
    tmp_path: Path,
    payload: dict[str, object],
    exc_type: type[Exception],
) -> None:
    """The download reads its error body before mapping, so the account and
    permission markers become the same typed errors as on any other route."""
    url = f"{API}/v2/training/jobs/job1/checkpoints/ckpt1/download"
    rmock.get(url, status_code=403, json=payload)
    with pytest.raises(exc_type):
        client.download_checkpoint_stream("job1", "ckpt1", tmp_path / "x")
