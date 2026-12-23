"""One local login, shared by the CLI and library."""

from collections.abc import Generator
from contextlib import contextmanager
from importlib import import_module
import json
import logging
import os
from pathlib import Path
from types import ModuleType

from dagnam._core import config
from dagnam._core.exceptions import AuthError

_logger = logging.getLogger(__name__)
_SERVICE = "dagnam"
_ACCOUNT = "login"
windows = os.name == "nt"


def backend() -> ModuleType | None:
    try:
        keyring = import_module("keyring")
    except ImportError:
        return None
    # Below 1 is not a recommended backend: some of those keep the secret in clear text.
    return keyring if keyring.get_keyring().priority >= 1 else None


@contextmanager
def _keychain() -> Generator[ModuleType | None, None, None]:
    try:
        yield backend()
    except Exception:
        raise AuthError("Cannot access the system keychain.") from None


def _path() -> Path:
    return config.CONFIG_DIR / "credentials.json"


def save(kind: str, secret_blob: str) -> bool:
    """Store a new login. True when the keychain refused it and the file holds it instead."""
    payload = json.dumps([kind, secret_blob])
    refused = False
    try:
        with _keychain() as ring:
            if ring is not None:
                ring.set_password(_SERVICE, _ACCOUNT, payload)
                _path().unlink(missing_ok=True)
                return False
    except AuthError:
        refused = True
    config.atomic_write(_path(), payload)
    return refused


def update(kind: str, secret_blob: str) -> None:
    """Rewrite the login where :func:`load` found it.

    A keychain that refuses the write leaves it in the file, which :func:`load` reads
    first: losing a rotated refresh token would end the session.
    """
    payload = json.dumps([kind, secret_blob])
    if not _path().exists():
        try:
            with _keychain() as ring:
                if ring is not None:
                    ring.set_password(_SERVICE, _ACCOUNT, payload)
                    return
        except AuthError:
            pass
        _logger.warning("The system keychain refused the login; it is saved in %s", _path())
    config.atomic_write(_path(), payload)


def load() -> tuple[str, str] | None:
    path = _path()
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
    # The file first: a keychain that cannot be reached must not keep the file alive.
    _path().unlink(missing_ok=True)
    with _keychain() as ring:
        if ring is not None and ring.get_password(_SERVICE, _ACCOUNT) is not None:
            ring.delete_password(_SERVICE, _ACCOUNT)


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
            attempt = 0
            while True:
                try:
                    api.locking(fd, api.LK_LOCK, 1)
                    break
                except OSError:
                    attempt += 1
                    if attempt == 6:
                        raise
            try:
                yield
            finally:
                api.locking(fd, api.LK_UNLCK, 1)
        else:
            api = import_module("fcntl")
            api.flock(stream, api.LOCK_EX)
            yield
