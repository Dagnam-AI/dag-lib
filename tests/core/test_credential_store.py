import os
from unittest.mock import Mock, patch

import pytest

from dagnam._core import config, credential_store as store
from dagnam._core.credential_store import backend as detect_backend
from dagnam._core.exceptions import AuthError, DagnamError


def test_the_store_falls_back_to_a_0600_file_written_atomically() -> None:
    assert store.load() is None
    store.save("key", "old")
    path = config.CONFIG_DIR / "credentials.json"
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
    with patch("os.replace", side_effect=OSError), pytest.raises(OSError):
        store.save("key", "new")
    assert store.load() == ("key", "old")
    assert list(config.CONFIG_DIR.iterdir()) == [path]
    store.clear()
    assert store.load() is None


def test_keychain_round_trip_and_failure() -> None:
    backend = Mock()
    backend.get_password.return_value = None
    with patch.object(store, "backend", return_value=backend):
        assert store.load() is None
        store.save("key", "value")
        backend.get_password.return_value = backend.set_password.call_args.args[-1]
        assert store.load() == ("key", "value")
        assert not (config.CONFIG_DIR / "credentials.json").exists()
        store.clear()
        backend.delete_password.assert_called_once()
        backend.set_password.side_effect = RuntimeError("private")
        assert store.save("key", "secret") is True  # the 0600 file takes it
        backend.get_password.side_effect = RuntimeError("private")
        assert store.load() == ("key", "secret")
        with pytest.raises(AuthError, match="keychain"):
            store.clear()
        assert not (config.CONFIG_DIR / "credentials.json").exists()


def test_a_rewrite_stays_in_the_file_it_was_read_from() -> None:
    store.save("session", "old")
    ring = Mock()
    with patch.object(store, "backend", return_value=ring):
        store.update("session", "new")
    ring.set_password.assert_not_called()
    assert store.load() == ("session", "new")


def test_a_rewrite_stays_in_the_keychain_it_was_read_from() -> None:
    ring = Mock()
    with patch.object(store, "backend", return_value=ring):
        store.update("session", "new")
    ring.set_password.assert_called_once()
    assert not (config.CONFIG_DIR / "credentials.json").exists()


@pytest.mark.parametrize("refusal", ["set", "no-backend"])
def test_a_rewrite_the_keychain_refuses_is_kept_in_the_file(refusal: str) -> None:
    ring = Mock()
    ring.set_password.side_effect = RuntimeError("private")
    with patch.object(store, "backend", return_value=ring if refusal == "set" else None):
        store.update("session", "rotated")
        assert store.load() == ("session", "rotated")


def test_a_file_held_open_for_a_moment_is_replaced_on_retry() -> None:
    real = os.replace
    attempts: list[str] = []

    def replace(src: str, dst: str) -> None:
        attempts.append(src)
        if len(attempts) == 1:
            raise PermissionError
        real(src, dst)

    with patch("os.replace", replace), patch("time.sleep"):
        store.save("key", "value")
    assert store.load() == ("key", "value")
    with patch("os.replace", side_effect=PermissionError), patch("time.sleep"):
        with pytest.raises(PermissionError):
            store.save("key", "other")


@pytest.mark.parametrize("text", ["{}", "null", "bad", '["unknown","x"]', '["key",null]'])
def test_invalid_store(text: str) -> None:
    config.CONFIG_DIR.mkdir(exist_ok=True)
    (config.CONFIG_DIR / "credentials.json").write_text(text)
    with pytest.raises(AuthError):
        store.load()


def test_windows_lock_branch() -> None:
    locking = Mock()
    with (
        patch.object(store, "windows", True),
        patch.object(store, "import_module", return_value=locking),
        store.lock(),
    ):
        assert locking.locking.call_count == 1
    assert locking.locking.call_count == 2


def test_backend_detection_does_not_require_keyring() -> None:
    with patch.object(store, "import_module", side_effect=ImportError):
        assert detect_backend() is None
    with patch.object(store, "import_module") as load:
        load.return_value.get_keyring.return_value.priority = 0.5
        assert detect_backend() is None
        load.return_value.get_keyring.return_value.priority = 1
        assert detect_backend() is load.return_value


def test_refuses_symlinked_storage() -> None:
    with patch("os.path.islink", return_value=True), pytest.raises(DagnamError):
        store.save("key", "value")


def test_undecodable_store_is_private() -> None:
    config.CONFIG_DIR.mkdir(exist_ok=True)
    (config.CONFIG_DIR / "credentials.json").write_bytes(b"\xffsecret")
    with pytest.raises(AuthError) as exc:
        store.load()
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("failures", [1, 6])
def test_windows_lock_waits_then_gives_up(failures: int) -> None:
    api = Mock()
    api.locking.side_effect = [OSError] * failures + [None, None]
    with (
        patch.object(store, "windows", True),
        patch.object(store, "import_module", return_value=api),
    ):
        if failures == 6:
            with pytest.raises(OSError), store.lock():
                pass
        else:
            with store.lock():
                pass
            assert api.locking.call_count == 3
