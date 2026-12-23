"""Tests for the dagnam.resources.models push/download/cache surface."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests_mock as rm_module

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    ChecksumError,
    ModelNotFoundError,
)
from dagnam.data.cache import get_cache_dir, touch_cache
from dagnam.resources import models


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fake_download(body: bytes):
    """Return a ``download_model_artifact_stream`` side_effect writing *body*."""
    sha = _sha256(body)

    def _side_effect(version_id: str, artifact_id: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return dest

    return _side_effect, sha


@pytest.fixture
def model_cache(tmp_path: Path) -> Path:
    d = tmp_path / "models"
    d.mkdir()
    return d


class TestResolve:
    def test_delegates_to_client(self) -> None:
        client = MagicMock(spec=DagnamClient)
        client.get_model_version.return_value = {"id": "v1", "status": "ready"}

        result = models.resolve("v1", client=client)

        assert result == {"id": "v1", "status": "ready"}
        client.get_model_version.assert_called_once_with("v1")


class TestGetLineage:
    def test_delegates_to_client(self) -> None:
        client = MagicMock(spec=DagnamClient)
        client.get_model_version_lineage.return_value = {"parents": []}

        result = models.get_lineage("v1", client=client)

        assert result == {"parents": []}
        client.get_model_version_lineage.assert_called_once_with("v1")


class TestListArtifacts:
    def test_delegates_to_client(self) -> None:
        client = MagicMock(spec=DagnamClient)
        artifacts = {"items": [{"id": "a1", "logical_key": "weights/model.safetensors"}]}
        client.list_model_version_artifacts.return_value = artifacts

        result = models.list_artifacts("v1", client=client)

        assert result == artifacts
        client.list_model_version_artifacts.assert_called_once_with("v1")


class TestGetTaskContract:
    def test_delegates_to_client(self) -> None:
        client = MagicMock(spec=DagnamClient)
        client.get_task_contract.return_value = {"key": "chat", "version": "1.0"}

        result = models.get_task_contract("chat", "1.0", client=client)

        assert result == {"key": "chat", "version": "1.0"}
        client.get_task_contract.assert_called_once_with("chat", "1.0")


class TestDownload:
    def test_fresh_download_writes_verifies_and_caches(self, model_cache: Path) -> None:
        body = b"weights-bytes"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path == model_cache / "v1" / "a1.bin"
        assert path.read_bytes() == body
        assert not (model_cache / "v1" / "a1.bin.partial").exists()

    def test_cache_hit_skips_stream_download(self, model_cache: Path) -> None:
        body = b"already-cached"
        sha = _sha256(body)
        cached = model_cache / "v1" / "a1.bin"
        cached.parent.mkdir(parents=True)
        cached.write_bytes(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path == cached
        client.download_model_artifact_stream.assert_not_called()

    def test_stale_local_file_triggers_redownload(self, model_cache: Path) -> None:
        stale = model_cache / "v1" / "a1.bin"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"stale-wrong-bytes")
        body = b"fresh-correct-bytes"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.read_bytes() == body
        client.download_model_artifact_stream.assert_called_once()

    def test_peer_finishes_while_waiting_for_lock(
        self, model_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body = b"peer-downloaded-this"
        sha = _sha256(body)
        dest = model_cache / "v1" / "a1.bin"

        class _FakeLock:
            def __enter__(self) -> _FakeLock:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body)
                return self

            def __exit__(self, *exc_info: object) -> bool:
                return False

        monkeypatch.setattr(models, "dataset_lock", lambda *a, **k: _FakeLock())
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path == dest
        client.download_model_artifact_stream.assert_not_called()

    def test_artifact_not_found_raises(self, model_cache: Path) -> None:
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {
            "items": [{"id": "other", "sha256": "x"}]
        }

        with pytest.raises(ModelNotFoundError):
            models.download("v1", "missing", client=client, cache_dir=model_cache)

    @pytest.mark.parametrize("row", [{"id": "a1"}, {"id": "a1", "sha256": 12345}])
    def test_a_missing_checksum_is_refused_before_the_download(
        self, model_cache: Path, row: dict[str, object]
    ) -> None:
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [row]}

        with pytest.raises(ChecksumError, match="no server-reported checksum"):
            models.download("v1", "a1", client=client, cache_dir=model_cache)

        client.download_model_artifact_stream.assert_not_called()

    def test_checksum_mismatch_raises_and_cleans_up(self, model_cache: Path) -> None:
        def side_effect(version_id: str, artifact_id: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"actual-bytes")
            return dest

        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {
            "items": [{"id": "a1", "sha256": "wrong" * 12}]
        }
        client.download_model_artifact_stream.side_effect = side_effect

        with pytest.raises(ChecksumError, match="checksum mismatch"):
            models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert not (model_cache / "v1" / "a1.bin").exists()
        assert not (model_cache / "v1" / "a1.bin.partial").exists()

    def test_authenticated_metadata_rejects_substituted_redirect_body_and_header(
        self, model_cache: Path
    ) -> None:
        """A matching body/header from object storage cannot override registry metadata."""
        trusted_sha = _sha256(b"trusted-weights")
        substituted = b"substituted-weights"
        substituted_sha = _sha256(substituted)
        api = "https://api.test"
        presigned = "https://bucket.s3.example.com/a1?sig=untrusted"
        client = DagnamClient(api, "key")

        with rm_module.Mocker() as mock:
            mock.get(
                f"{api}/v2/registry/versions/v1/artifacts",
                json={"items": [{"id": "a1", "sha256": trusted_sha}]},
            )
            mock.get(
                f"{api}/v2/registry/versions/v1/artifacts/a1/content",
                status_code=302,
                headers={"Location": presigned},
            )
            mock.get(
                presigned,
                content=substituted,
                headers={"X-Checksum-SHA256": substituted_sha},
            )

            with pytest.raises(ChecksumError, match="checksum"):
                models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert not (model_cache / "v1" / "a1.bin").exists()
        assert not (model_cache / "v1" / "a1.bin.partial").exists()

    def test_eviction_failure_is_logged_not_raised(
        self,
        model_cache: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        body = b"weights"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        # Open the eviction gate (a budget must be explicitly configured)
        # so the eviction attempt below is actually reached.
        monkeypatch.setattr(
            models, "load_config", lambda: {"max_model_cache_size": 1024}, raising=False
        )

        def _boom(*_a: object, **_kw: object) -> list[str]:
            raise OSError("disk full")

        monkeypatch.setattr(models, "evict_lru_locked", _boom)

        with caplog.at_level(logging.WARNING):
            path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.read_bytes() == body
        assert any("eviction" in record.message.lower() for record in caplog.records)

    def test_real_eviction_never_deletes_the_just_written_entry(
        self, model_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A REAL (unmocked) eviction sweep must never delete the
        artifact ``download()`` just returned, even when that artifact alone
        exceeds the configured budget -- only a stale, older entry is fair
        game.

        Without the fix, ``download()`` called ``evict_lru_locked(base_dir=...)``
        with no ``max_size_bytes``, which falls back inside ``evict_lru`` to
        the DATASET budget key (``max_cache_size``) and evicts oldest-first
        including the entry it just wrote, if that entry alone busts the
        budget. This must FAIL on unfixed code: the just-downloaded artifact
        (200 bytes) is deleted along with the stale one once the 100-byte
        budget is applied, so ``path.exists()`` is False afterward.
        """
        # A pre-existing, stale cache entry for a DIFFERENT version, sized
        # above the budget on its own so it is guaranteed eviction fodder.
        old_dir = get_cache_dir("old-version", base_dir=model_cache)
        (old_dir / "stale.bin").write_bytes(b"0" * 150)
        touch_cache("old-version", base_dir=model_cache)
        # Force it to sort before the fresh download regardless of wall-clock
        # timing (touch_cache always stamps "now").
        (old_dir / ".last_access").write_text("1")

        monkeypatch.setattr(
            models, "load_config", lambda: {"max_model_cache_size": 100}, raising=False
        )

        body = b"1" * 200  # bigger than the 100-byte budget on its own
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.exists(), "the just-downloaded artifact must survive its own eviction sweep"
        assert path.read_bytes() == body
        assert not old_dir.exists(), "the stale entry should have been evicted"

    def test_shared_model_cache_budget_is_used_when_primary_is_absent(
        self, model_cache: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        old_dir = get_cache_dir("old-version", base_dir=model_cache)
        (old_dir / "stale.bin").write_bytes(b"0" * 150)
        touch_cache("old-version", base_dir=model_cache)
        (old_dir / ".last_access").write_text("1")
        monkeypatch.setattr(models, "load_config", lambda: {"max_cache_size": 1}, raising=False)

        body = b"1" * 200
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.exists()
        assert not old_dir.exists(), "the shared budget applies when the primary key is absent"

    @pytest.mark.parametrize("invalid_budget", [-1, 0, True, "100"])
    def test_invalid_model_cache_budget_skips_real_eviction(
        self,
        invalid_budget: object,
        model_cache: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Invalid model-specific budgets disable eviction, including explicit zero."""
        old_dir = get_cache_dir("old-version", base_dir=model_cache)
        (old_dir / "stale.bin").write_bytes(b"0" * 150)
        touch_cache("old-version", base_dir=model_cache)
        (old_dir / ".last_access").write_text("1")

        config = {"max_model_cache_size": invalid_budget, "max_cache_size": 1}
        monkeypatch.setattr(models, "load_config", lambda: config, raising=False)

        body = b"1" * 200
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.exists()
        assert old_dir.exists(), "invalid budget must not trigger an eviction sweep"

    def test_lru_marker_lands_in_the_same_dir_as_the_artifact(self, model_cache: Path) -> None:
        """A slug-shaped id (containing "/") is percent-encoded once for
        its cache directory; the LRU marker must land in that SAME directory,
        not a double-encoded phantom sibling.
        """
        version_id = "org/tiny-chat@v2"
        body = b"weights"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        path = models.download(version_id, "a1", client=client, cache_dir=model_cache)

        assert (path.parent / ".last_access").exists()
        # No phantom double-encoded sibling: the artifact's directory and its ``<dir>%2Fa1.lock``
        # marker, which filelock 4 leaves behind, are all the cache holds.
        expected = {path.parent.name, f"{path.parent.name}%2Fa1.lock"}
        assert {p.name for p in model_cache.iterdir()} == expected

        # Re-download (now a cache hit) exercises the OTHER touch_cache call
        # site -- the marker must still land in the same directory.
        client.download_model_artifact_stream.reset_mock()
        path_again = models.download(version_id, "a1", client=client, cache_dir=model_cache)
        assert path_again == path
        client.download_model_artifact_stream.assert_not_called()
        assert (path.parent / ".last_access").exists()
        assert {p.name for p in model_cache.iterdir()} == expected

    def test_uses_default_cache_dir_when_omitted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        default_root = tmp_path / "models"
        monkeypatch.setattr(models, "DEFAULT_MODEL_CACHE_DIR", default_root)
        body = b"weights"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {"items": [{"id": "a1", "sha256": sha}]}
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client)

        assert path == default_root / "v1" / "a1.bin"


class TestDownloadArtifactFilename:
    """The local filename comes from the artifact's real name, not always
    ``{artifact_id}.bin`` -- so a HuggingFace-shaped multi-file release stays
    reconstructable under its real filenames.
    """

    def test_prefers_filename_field(self, model_cache: Path) -> None:
        body = b"weights"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {
            "items": [{"id": "a1", "sha256": sha, "filename": "adapter_model.safetensors"}]
        }
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.name == "adapter_model.safetensors"

    def test_falls_back_to_logical_key_last_segment(self, model_cache: Path) -> None:
        body = b"{}"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {
            "items": [{"id": "a1", "sha256": sha, "logical_key": "architecture_config/config.json"}]
        }
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.name == "config.json"

    def test_hostile_filename_is_sanitized_to_a_bare_basename(self, model_cache: Path) -> None:
        body = b"weights"
        side, sha = _fake_download(body)
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {
            "items": [{"id": "a1", "sha256": sha, "filename": "../../etc/passwd"}]
        }
        client.download_model_artifact_stream.side_effect = side

        path = models.download("v1", "a1", client=client, cache_dir=model_cache)

        assert path.parent == model_cache / "v1"
        assert path.name == "passwd"

    def test_huggingface_shaped_set_lands_under_real_names_in_one_dir(
        self, model_cache: Path
    ) -> None:
        # config.json, tokenizer.json, adapter_model.safetensors must each get
        # their own real name inside the SAME version dir -- reconstructable
        # as a real HF-shaped local directory, not all colliding on <id>.bin.
        specs = [
            ("a-config", "config.json", b"{}"),
            ("a-tok", "tokenizer.json", b'{"vocab": []}'),
            ("a-weights", "adapter_model.safetensors", b"weights"),
        ]
        client = MagicMock(spec=DagnamClient)
        client.list_model_version_artifacts.return_value = {
            "items": [
                {"id": artifact_id, "sha256": _sha256(body), "filename": filename}
                for artifact_id, filename, body in specs
            ]
        }

        paths: dict[str, Path] = {}
        for artifact_id, filename, body in specs:
            side, _ = _fake_download(body)
            client.download_model_artifact_stream.side_effect = side
            paths[filename] = models.download(
                "v1", artifact_id, client=client, cache_dir=model_cache
            )

        assert {p.name for p in paths.values()} == {
            "config.json",
            "tokenizer.json",
            "adapter_model.safetensors",
        }
        assert len({p.parent for p in paths.values()}) == 1  # one shared version dir
        bodies = {filename: body for _artifact_id, filename, body in specs}
        for filename, path in paths.items():
            assert path.read_bytes() == bodies[filename]
