"""One local login, shared by the CLI and library."""

from collections.abc import Generator
from contextlib import contextmanager
from importlib import import_module
import json
import os
from types import ModuleType

from dagnam._core import config
from dagnam._core.exceptions import AuthError

_SERVICE = "dagnam"
_ACCOUNT = "login"
windows = os.name == "nt"


def backend() -> ModuleType | None:
    try:
        keyring = import_module("keyring")
    except ImportError:
        return None
    return keyring if keyring.get_keyring().priority > 0 else None


@contextmanager
def _keychain() -> Generator[ModuleType | None, None, None]:
    try:
        yield backend()
    except Exception:
        raise AuthError("Cannot access the system keychain.") from None


def save(kind: str, secret_blob: str) -> None:
    payload = json.dumps([kind, secret_blob])
    path = config.CONFIG_DIR / "credentials.json"
    with _keychain() as ring:
        if ring is not None:
            ring.set_password(_SERVICE, _ACCOUNT, payload)
            path.unlink(missing_ok=True)
            return
    config.atomic_write(path, payload)


def load() -> tuple[str, str] | None:
    path = config.CONFIG_DIR / "credentials.json"
    try:
        if path.exists():
            # Refuse a foreign or symlinked directory before trusting what is in it.
            config.prepare_directory()
            raw = path.read_text(encoding="utf-8")
        else:
            with _keychain() as ring:
                raw = ring.get_password(_SERVICE, _ACCOUNT) if ring is not None else None
        if raw is None:
            return None
        match json.loads(raw):
            case [("key" | "session") as kind, str(blob)] if blob:
                return kind, blob
            case _:
                pass
    except ValueError:
        pass
    raise AuthError("Invalid stored credential. Run dagnam login again.")


def clear() -> None:
    with _keychain() as ring:
        if ring is not None and ring.get_password(_SERVICE, _ACCOUNT) is not None:
            ring.delete_password(_SERVICE, _ACCOUNT)
    (config.CONFIG_DIR / "credentials.json").unlink(missing_ok=True)


@contextmanager
def lock() -> Generator[None, None, None]:
    """Closing the descriptor releases either platform's exclusive lock."""
    config.prepare_directory()
    fd = os.open(
        config.CONFIG_DIR / "session.lock",
        os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(fd, "r+b") as stream:
        if windows:
            api = import_module("msvcrt")
            # LK_LOCK gives up after ten seconds; a token request may hold the lock longer.
            for attempt in range(6):
                try:
                    api.locking(fd, api.LK_LOCK, 1)
                    break
                except OSError:
                    if attempt == 5:
                        raise
            try:
                yield
            finally:
                api.locking(fd, api.LK_UNLCK, 1)
        else:
            api = import_module("fcntl")
            api.flock(stream, api.LOCK_EX)
            yield
