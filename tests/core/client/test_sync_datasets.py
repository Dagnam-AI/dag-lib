"""Wire-level coverage for the sync datasets client mixin."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import requests
import requests_mock as rm_module

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    APIError,
    DatasetNotFoundError,
)

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

API = "https://api.test"


# ---------------------------------------------------------------- datasets client


def test_get_dataset_reads_the_analysis_status(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/datasets/ds%201",
        json={"id": "ds 1", "analysis_status": "failed", "analysis_error": "bad rows"},
    )
    assert client.get_dataset("ds 1")["analysis_status"] == "failed"


def test_get_dataset_404_raises_dataset_not_found(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(
        f"{API}/v2/datasets/ds1",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
        json={},
    )
    client._sleep = lambda _s: None
    with pytest.raises(DatasetNotFoundError):
        client.get_dataset("ds1")


def test_get_dataset_meta_with_version(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{API}/v2/datasets/ds1/meta", json={"id": "ds1"})
    client.get_dataset_meta("ds1", version="v2")
    assert rmock.last_request.qs == {"version": ["v2"]}


def test_get_dataset_meta_retries_transient(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/datasets/ds1/meta",
        [{"status_code": 503}, {"status_code": 200, "json": {"id": "ds1"}}],
    )
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    assert client.get_dataset_meta("ds1") == {"id": "ds1"}
    assert rmock.call_count == 2


def test_get_dataset_meta_404_not_retried(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        f"{API}/v2/datasets/ds1/meta",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
        json={},
    )
    client._sleep = lambda _s: None
    with pytest.raises(DatasetNotFoundError):
        client.get_dataset_meta("ds1")
    assert rmock.call_count == 1


def test_download_dataset_full(client: DagnamClient, rmock: RequestsMocker, tmp_path: Path) -> None:
    rmock.get(
        f"{API}/v2/datasets/ds1/download",
        content=b"abc",
        headers={"Content-Disposition": 'attachment; filename="ds.bin"'},
    )
    out = client.download_dataset("ds1", tmp_path)
    assert out.read_bytes() == b"abc"


def test_download_dataset_full_removes_stale_derived_part(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    # No filename arg → derived from Content-Disposition. A stale .part with the
    # derived name must be unlinked before the fresh full download (line 228).
    stale = tmp_path / "ds.bin.part"
    stale.write_bytes(b"stale")
    rmock.get(
        f"{API}/v2/datasets/ds1/download",
        content=b"fresh",
        headers={"Content-Disposition": 'attachment; filename="ds.bin"'},
    )
    out = client.download_dataset("ds1", tmp_path)
    assert out.read_bytes() == b"fresh"


def test_download_dataset_resume_disabled_without_partial(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    # resume=False with a filename but no pre-existing .part exercises the
    # false leg of the cleanup guard (branch 185->187).
    rmock.get(f"{API}/v2/datasets/ds1/download", content=b"fresh")
    out = client.download_dataset("ds1", tmp_path, filename="ds.bin", resume=False)
    assert out.read_bytes() == b"fresh"


def test_download_dataset_resume_falls_back_to_full(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    part = tmp_path / "ds.bin.part"
    part.write_bytes(b"old")
    rmock.get(
        f"{API}/v2/datasets/ds1/download",
        content=b"new",
        status_code=200,
    )
    out = client.download_dataset("ds1", tmp_path, filename="ds.bin", resume=True)
    # Server ignored Range; we restart with fresh body.
    assert out.read_bytes() == b"new"


def test_download_dataset_resume_disabled_cleans_partial(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    part = tmp_path / "ds.bin.part"
    part.write_bytes(b"stale")
    rmock.get(
        f"{API}/v2/datasets/ds1/download",
        content=b"fresh",
    )
    out = client.download_dataset("ds1", tmp_path, filename="ds.bin", resume=False)
    assert out.read_bytes() == b"fresh"


def test_download_dataset_with_presigned_url(client: DagnamClient, tmp_path: Path) -> None:
    presigned = "https://presigned.test/blob"
    with rm_module.Mocker() as m:
        m.get(
            presigned,
            content=b"blob",
            headers={"Content-Disposition": 'attachment; filename="blob.bin"'},
        )
        out = client.download_dataset("ds1", tmp_path, download_url=presigned)
        assert out.name == "blob.bin"
        # Presigned path must not send auth headers
        assert "Authorization" not in m.last_request.headers


def test_download_dataset_connectionerror(
    client: DagnamClient, monkeypatch: PytestMonkeyPatch, tmp_path: Path
) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.ConnectionError("nope")

    monkeypatch.setattr(requests, "get", _boom)
    with pytest.raises(APIError, match="Connection failed"):
        client.download_dataset("ds1", tmp_path)


def test_download_dataset_timeout(
    client: DagnamClient, monkeypatch: PytestMonkeyPatch, tmp_path: Path
) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "get", _boom)
    with pytest.raises(APIError, match="Request timed out"):
        client.download_dataset("ds1", tmp_path)


def test_download_dataset_404(client: DagnamClient, rmock: RequestsMocker, tmp_path: Path) -> None:
    rmock.get(
        f"{API}/v2/datasets/missing/download",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
        json={},
    )
    with pytest.raises(DatasetNotFoundError):
        client.download_dataset("missing", tmp_path)


def test_download_dataset_absolute_filename_cannot_escape_output_dir(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    # A server-controlled absolute filename (dataset metadata["filename"]) must be
    # reduced to a bare basename inside output_dir — never an arbitrary-file-write.
    outdir = tmp_path / "cache"
    outdir.mkdir()
    victim = tmp_path / "VICTIM.txt"
    victim.write_text("legit", encoding="utf-8")
    rmock.get(f"{API}/v2/datasets/ds1/download", content=b"PAYLOAD", status_code=200)

    out = client.download_dataset("ds1", outdir, filename=str(victim), resume=False)

    assert victim.read_text(encoding="utf-8") == "legit"  # untouched
    assert out.parent == outdir  # write landed inside output_dir
    assert out.name == "VICTIM.txt"  # reduced to bare basename
    assert out.read_bytes() == b"PAYLOAD"


def test_download_dataset_traversal_filename_cannot_escape_output_dir(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    outdir = tmp_path / "a" / "b" / "cache"
    outdir.mkdir(parents=True)
    rmock.get(f"{API}/v2/datasets/ds1/download", content=b"X", status_code=200)

    out = client.download_dataset(
        "ds1", outdir, filename="../../../../etc/cron.d/evil", resume=False
    )

    assert out.parent == outdir
    assert out.name == "evil"
    assert not (tmp_path / "a" / "etc").exists()


def test_download_dataset_unsafe_filename_falls_back_to_default(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    # A filename that reduces to nothing usable (".." / a reserved device) uses
    # the "dataset" default rather than writing a bogus/redirected file.
    rmock.get(f"{API}/v2/datasets/ds1/download", content=b"Y", status_code=200)
    out = client.download_dataset("ds1", tmp_path, filename="..", resume=False)
    assert out.parent == tmp_path
    assert out.name == "dataset"


# ------------------------------------------- shared account-status 403 mapping
# These rejections come from server-side middleware, so they can land on any
# route. The sync client must map them exactly like the async mirror does —
# see the twin tests in tests/core/aio/test_async_datasets.py.


ROOT = "https://api.test/v2/datasets"


def test_dataset_pages(client: DagnamClient, rmock: RequestsMocker) -> None:
    page = {"items": [{"id": "d"}], "next_cursor": "c"}
    rmock.get(ROOT + "?scope=mine&search=x&limit=2", status_code=200, json=page)
    assert client.list_datasets(scope="mine", search="x", limit=2) == page
    assert rmock.call_count > 0
    rmock.get(ROOT + "/d/versions", status_code=200, json=page)
    assert client.list_dataset_versions("d") == page
    rmock.get(ROOT + "/d", status_code=200, json={"id": "d"})
    assert client.get_dataset("d") == {"id": "d"}


def test_the_meta_splits_carry_their_rule(client: DagnamClient, rmock: RequestsMocker) -> None:
    meta = {"splits": [{"rule": {"seed": 3}}]}
    rmock.get(ROOT + "/d/meta?version=v", status_code=200, json=meta)
    assert client.get_dataset_meta("d", "v") == meta


def test_roles_over_2000_entries_are_refused_locally(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    with pytest.raises(ValueError, match="2000"):
        client.update_dataset_roles("d", {str(i): "feature" for i in range(2001)})


def test_download_follows_the_redirect_without_the_credential(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    url = "https://store.test/d"
    rmock.get(ROOT + "/d/download?version=v", status_code=302, headers={"Location": url})
    rmock.get(url, status_code=200, content=b"abc")
    result = client.download_dataset("d", tmp_path, version="v")
    assert result.read_bytes() == b"abc"
    assert "Authorization" in rmock.request_history[0].headers
    assert "Authorization" not in rmock.request_history[1].headers


def test_resume_sends_range_to_the_storage_url(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    (tmp_path / "x.part").write_bytes(b"a")
    url = "https://store.test/d"
    rmock.get(ROOT + "/d/download", status_code=302, headers={"Location": url})
    rmock.get(url, status_code=206, headers={"Content-Range": "bytes 1-2/3"}, content=b"bc")
    result = client.download_dataset("d", tmp_path, filename="x")
    assert result.read_bytes() == b"abc"
    assert "Range" not in rmock.request_history[0].headers
    assert rmock.request_history[1].headers["Range"] == "bytes=1-"


def test_get_dataset_projects_reads_the_linking_projects(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    listing = {"items": [{"project_id": "p1"}], "next_cursor": None}
    rmock.get(f"{API}/v2/datasets/ds1/projects", json=listing)
    assert client.get_dataset_projects("ds1") == listing


def test_get_dataset_projects_404_is_dataset_not_found(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(
        f"{API}/v2/datasets/ds1/projects",
        status_code=404,
        headers={"Content-Type": "application/problem+json"},
        json={},
    )
    with pytest.raises(DatasetNotFoundError):
        client.get_dataset_projects("ds1")
