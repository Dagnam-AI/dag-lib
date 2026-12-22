"""Downloads through the redirect to storage, and resuming them."""

from pathlib import Path

import pytest
from tests.typing_helpers import RequestsMocker

from dagnam._core.aio.base import parse_content_disposition_filename as _parse_async_filename
from dagnam._core.client import DagnamClient
from dagnam._core.client.base import parse_content_disposition_filename
from dagnam._core.exceptions import APIError

API = "https://api.test"
ROUTE = f"{API}/v2/datasets/ds1/download"
STORE = "https://signed.test/file?X-Amz-Signature=abc"


def _disposition(name: str = "data.csv") -> dict[str, str]:
    return {"Content-Disposition": f'attachment; filename="{name}"'}


def _redirect(rmock: RequestsMocker) -> None:
    rmock.get(ROUTE, status_code=302, headers={"Location": STORE})


def _client() -> DagnamClient:
    return DagnamClient(API, "secret")


class TestSignedDownload:
    def test_a_caller_supplied_url_gets_no_credential(
        self, requests_mock: RequestsMocker, tmp_path: Path
    ) -> None:
        requests_mock.get(STORE, content=b"hello", headers=_disposition())
        path = _client().download_dataset("ds1", tmp_path, download_url=STORE)
        assert path.read_bytes() == b"hello"
        assert requests_mock.call_count == 1
        assert requests_mock.last_request.url == STORE
        assert "Authorization" not in requests_mock.last_request.headers

    def test_the_api_request_carries_the_credential_and_storage_does_not(
        self, requests_mock: RequestsMocker, tmp_path: Path
    ) -> None:
        _redirect(requests_mock)
        requests_mock.get(STORE, content=b"hello", headers=_disposition())
        _client().download_dataset("ds1", tmp_path)
        assert "Authorization" in requests_mock.request_history[0].headers
        assert "Authorization" not in requests_mock.request_history[1].headers

    def test_a_redirect_that_is_not_https_is_refused(
        self, requests_mock: RequestsMocker, tmp_path: Path
    ) -> None:
        requests_mock.get(ROUTE, status_code=302, headers={"Location": "http://signed.test/f"})
        with pytest.raises(APIError, match="Unsafe download target"):
            _client().download_dataset("ds1", tmp_path)
        assert requests_mock.call_count == 1

    def test_a_second_redirect_is_refused(
        self, requests_mock: RequestsMocker, tmp_path: Path
    ) -> None:
        _redirect(requests_mock)
        requests_mock.get(STORE, status_code=302, headers={"Location": "https://other.test/f"})
        with pytest.raises(APIError, match="Download refused"):
            _client().download_dataset("ds1", tmp_path)
        assert requests_mock.call_count == 2


class TestResumableDownload:
    def test_a_resume_appends_the_range_storage_sends(
        self, requests_mock: RequestsMocker, tmp_path: Path
    ) -> None:
        (tmp_path / "data.csv.part").write_bytes(b"hello ")
        _redirect(requests_mock)
        requests_mock.get(
            STORE, status_code=206, headers={"Content-Range": "bytes 6-10/11"}, content=b"world"
        )
        path = _client().download_dataset("ds1", tmp_path, filename="data.csv")
        assert path.read_bytes() == b"hello world"
        assert requests_mock.last_request.headers["Range"] == "bytes=6-"
        assert "Range" not in requests_mock.request_history[0].headers

    @pytest.mark.parametrize(
        ("status", "headers"),
        [(206, {"Content-Range": "bytes 0-10/11"}), (206, {}), (416, {})],
        ids=["wrong_start", "no_content_range", "range_not_satisfiable"],
    )
    def test_an_unusable_partial_is_downloaded_again(
        self,
        requests_mock: RequestsMocker,
        tmp_path: Path,
        status: int,
        headers: dict[str, str],
    ) -> None:
        (tmp_path / "data.csv.part").write_bytes(b"hello ")
        _redirect(requests_mock)
        requests_mock.get(
            STORE,
            [
                {"status_code": status, "headers": headers, "content": b"hello world"},
                {"status_code": 200, "content": b"hello world"},
            ],
        )
        path = _client().download_dataset("ds1", tmp_path, filename="data.csv")
        assert path.read_bytes() == b"hello world"
        assert requests_mock.call_count == 4
        assert "Range" not in requests_mock.last_request.headers

    @pytest.mark.parametrize("resume", [True, False], ids=["answered_200", "resume_off"])
    def test_a_full_answer_replaces_the_partial(
        self, requests_mock: RequestsMocker, tmp_path: Path, resume: bool
    ) -> None:
        part = tmp_path / "data.csv.part"
        part.write_bytes(b"old partial data")
        _redirect(requests_mock)
        requests_mock.get(STORE, content=b"fresh")
        path = _client().download_dataset("ds1", tmp_path, filename="data.csv", resume=resume)
        assert path.read_bytes() == b"fresh"
        assert not part.exists()
        assert ("Range" in requests_mock.last_request.headers) is resume

    def test_the_name_comes_from_content_disposition(
        self, requests_mock: RequestsMocker, tmp_path: Path
    ) -> None:
        _redirect(requests_mock)
        requests_mock.get(STORE, content=b"hello", headers=_disposition("my_data.csv"))
        assert _client().download_dataset("ds1", tmp_path).name == "my_data.csv"
        assert "Range" not in requests_mock.last_request.headers

    def test_a_traversing_server_filename_is_rejected(
        self, requests_mock: RequestsMocker, tmp_path: Path
    ) -> None:
        _redirect(requests_mock)
        requests_mock.get(STORE, content=b"hello", headers=_disposition("../../../escape.txt"))
        with pytest.raises(ValueError, match="Unsafe filename"):
            _client().download_dataset("ds1", tmp_path)
        assert not (tmp_path.parent / "escape.txt").exists()


class TestContentDispositionFilename:
    def test_rejects_empty_dot_and_parent_names(self) -> None:
        for value in ('attachment; filename=""', "attachment; filename=.", "filename=.."):
            with pytest.raises(ValueError, match="Unsafe filename"):
                parse_content_disposition_filename(value)

    def test_rejects_slash_and_backslash_paths(self) -> None:
        for value in ('attachment; filename="../x.csv"', 'attachment; filename="..\\x.csv"'):
            with pytest.raises(ValueError, match="Unsafe filename"):
                parse_content_disposition_filename(value)

    def test_rejects_windows_special_paths(self) -> None:
        for value in (
            'attachment; filename="C:escape.txt"',
            'attachment; filename="file.txt:ads"',
            'attachment; filename="CON"',
            'attachment; filename="nul.txt"',
        ):
            with pytest.raises(ValueError, match="Unsafe filename"):
                parse_content_disposition_filename(value)

    def test_async_parser_rejects_windows_special_paths(self) -> None:
        for value in (
            'attachment; filename="C:escape.txt"',
            'attachment; filename="file.txt:ads"',
            'attachment; filename="CON"',
            'attachment; filename="nul.txt"',
        ):
            with pytest.raises(ValueError, match="Unsafe filename"):
                _parse_async_filename(value)
