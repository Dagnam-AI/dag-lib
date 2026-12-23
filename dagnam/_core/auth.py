"""Authentication resolution for the dagnam library.

Resolves API key and API URL using a three-tier priority chain:
  override parameter → module-level inline state → environment variable → config file → default/error
"""

import logging
import os
from typing import Optional
from urllib.parse import urlparse

from dagnam._core import credential_store, signin
from dagnam._core.config import get_config_value
from dagnam._core.exceptions import AuthError

_logger = logging.getLogger(__name__)

_DEFAULT_API_URL = "https://api.dagnam.ai"

# Module-level inline state, set via configure()
_web_url: str | None = None
_api_key: Optional[str] = None
_api_url: Optional[str] = None

# Warn-once-per-process guard for the api_url trust check. Process-global by
# design: the check is warn-only and must not spam every request.
_api_url_warned = False
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _warn_if_untrusted_api_url(url: str) -> None:
    """Warn once when the credential target is non-default or cleartext http.

    A poisoned config file or ``DAGNAM_API_URL`` can redirect the
    ``Authorization: Bearer <key>`` header to an attacker-controlled host, and
    a non-local ``http://`` target sends the key in cleartext. Only the
    tamperable sources (env/config) are checked; an explicit ``override=`` or
    an inline ``configure(api_url=…)`` is a deliberate caller choice and stays
    silent. Warn-only — the request is never blocked.
    """
    global _api_url_warned
    if _api_url_warned:
        return
    parsed = urlparse(url)
    host = parsed.hostname or ""
    non_default = host != urlparse(_DEFAULT_API_URL).hostname
    cleartext = parsed.scheme == "http" and host not in _LOCAL_HOSTS
    if non_default or cleartext:
        _api_url_warned = True
        _logger.warning(
            "Dagnam credentials will be sent to %s%s. If you did not configure this, "
            "your ~/.dagnam/config.json or DAGNAM_API_URL may have been tampered with.",
            url,
            " over cleartext http" if cleartext else "",
        )


def web_url_from_api_url(api_url: str) -> str:
    """The website that goes with an API base URL, or "" when it cannot be guessed.

    The one place the SDK turns the configured API host into a link a person
    can open -- ``dagnam login``'s "sign in at ..." and the audit's "watch it
    at ..." both read it here, so they can never point at different sites.

    Matched on the parsed host and scheme, never on a prefix of the URL:
    ``http://localhost:8000@evil.example/`` is a URL whose host is
    ``evil.example``, and a lookalike domain is the same trick the other way
    round. A host with no known site -- a private deployment -- gets "".
    """
    parsed = urlparse(api_url)
    host = parsed.hostname or ""
    if parsed.scheme == "https" and host == urlparse(_DEFAULT_API_URL).hostname:
        return "https://dagnam.ai"
    if parsed.scheme == "http" and host in {"localhost", "127.0.0.1"}:
        return "http://localhost:5173"
    return ""


def configure(
    api_key: Optional[str] = None, api_url: Optional[str] = None, *, web_url: str | None = None
) -> None:
    """Store inline credentials in module-level state."""
    global _api_key, _api_url, _web_url
    _web_url = web_url
    _api_key = api_key
    _api_url = api_url


def get_web_url(api_url: str | None = None) -> str:
    """The website to sign in on; "" when ``api_url`` names a platform with no known one."""
    explicit = _web_url or os.environ.get("DAGNAM_WEB_URL")
    guessed = "https://dagnam.ai" if api_url is None else web_url_from_api_url(api_url)
    return (explicit or guessed).rstrip("/")


def get_api_key(override: Optional[str] = None) -> str:
    """Resolve a bearer from override, inline key, environment, saved login or legacy config.

    Raises AuthError if no key found in object source.
    """
    if override is not None:
        return override

    if _api_key is not None:
        return _api_key

    env_key = os.environ.get("DAGNAM_API_KEY")
    if env_key is not None:
        return env_key

    try:
        saved = credential_store.load()
    except AuthError:
        # A locked or unreachable keychain must not cost a key saved by an earlier release.
        legacy = get_config_value("api_key")
        if isinstance(legacy, str):
            return legacy
        raise
    if saved is not None:
        kind, blob = saved
        if kind == "session":
            return signin.AccessToken.of(signin.Session.load(blob))
        return signin.BoundKey.load(blob)
    config_key = get_config_value("api_key")
    if isinstance(config_key, str):
        return config_key

    raise AuthError(
        "No API key found. Set DAGNAM_API_KEY environment variable, "
        "run 'dagnam login', or call dagnam.configure(api_key='...')"
    )


def get_api_url(override: Optional[str] = None) -> str:
    """Resolve API URL: override → inline → DAGNAM_API_URL env var → config file → default.

    Warns (once per process) when the resolved URL comes from the tamperable
    sources (``DAGNAM_API_URL`` or the config file) and targets a non-default
    or cleartext host; ``override`` and inline ``configure()`` values are
    deliberate caller choices and stay silent.
    """
    if override is not None:
        return override

    if _api_url is not None:
        return _api_url

    env_url = os.environ.get("DAGNAM_API_URL")
    if env_url is not None:
        _warn_if_untrusted_api_url(env_url)
        return env_url

    config_url = get_config_value("api_url")
    if isinstance(config_url, str):
        _warn_if_untrusted_api_url(config_url)
        return config_url

    return _DEFAULT_API_URL
