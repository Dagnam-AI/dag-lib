"""Browser authorization, single-use loopback callback and device token rotation."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import platform
import secrets
import socket
import time
from types import ModuleType
from typing import override
from urllib.parse import parse_qs, urlencode

import requests

from dagnam._core import credential_store, dpop
from dagnam._core.exceptions import APIError, AuthError

CLIENT_ID = "dagnam-lib"
# How long one connection to the loopback port may take before the next one is heard.
_CONNECTION_SECONDS = 5.0
# A token this close to its end is rotated instead of sent.
_EXPIRY_MARGIN = 60
PROOF_REFUSED = "The sign-in proof was refused. Check this computer's clock, then try again."


@dataclass(frozen=True, repr=False)
class Session:
    access_token: str
    refresh_token: str
    expires_at: float
    key: dpop.PrivateKey
    api_url: str = "https://api.dagnam.ai"

    def dump(self) -> str:
        return json.dumps(
            {
                "access_token": self.access_token,
                "refresh_token": self.refresh_token,
                "expires_at": self.expires_at,
                "key": dpop.export(self.key),
                "api_url": self.api_url,
            }
        )

    @classmethod
    def load(cls, blob: str) -> Session:
        try:
            match json.loads(blob):
                case {
                    "access_token": str(access),
                    "refresh_token": str(refresh_token),
                    "expires_at": int() | float() as expiry,
                    "key": str(pem),
                    "api_url": str(api),
                }:
                    return cls(access, refresh_token, expiry, dpop.restore(pem), api)
                case _:
                    pass
        except (TypeError, ValueError):
            pass
        raise AuthError("Invalid saved session. Run dagnam login again.")


class BoundKey(str):
    """A stored credential with the API it was issued for: it is never sent to another one."""

    issuer: str

    def __new__(cls, value: str, issuer: str = "") -> BoundKey:
        key = super().__new__(cls, value)
        key.issuer = issuer
        return key

    def dump(self) -> str:
        return json.dumps({"key": str(self), "api_url": self.issuer})

    @classmethod
    def load(cls, blob: str) -> BoundKey:
        try:
            match json.loads(blob):
                case {"key": str(key), "api_url": str(api)} if key and api:
                    return cls(key, api)
                case _:
                    pass
        except ValueError:
            pass
        raise AuthError("Invalid saved key. Run dagnam login again.")


class AccessToken(BoundKey):
    """Identify a stored session across client construction without retaining its private key."""

    thumbprint: str
    expires_at: float

    # The defaults let pickle and copy rebuild the string before restoring the attributes.
    def __new__(
        cls, value: str, issuer: str = "", thumbprint: str = "", expires_at: float = 0
    ) -> AccessToken:
        token = str.__new__(cls, value)
        token.issuer = issuer
        token.thumbprint = thumbprint
        token.expires_at = expires_at
        return token

    @classmethod
    def of(cls, session: Session) -> AccessToken:
        return cls(
            session.access_token,
            session.api_url,
            dpop.thumbprint(session.key),
            session.expires_at,
        )

    @override
    def __repr__(self) -> str:
        return "<access token>"


def check_issuer(token: str, url: str) -> None:
    if isinstance(token, BoundKey) and token.issuer != url:
        raise AuthError("Stored login belongs to another API URL. Run dagnam login again.")


@dataclass(frozen=True, repr=False)
class Pending:
    api_url: str
    authorize_url: str
    redirect_uri: str
    state: str
    verifier: str
    key: dpop.PrivateKey
    listener: socket.socket


def system_name() -> str:
    """This computer's platform, as the service names it."""
    system = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(platform.system())
    if system is None:
        raise AuthError("Unsupported system. Please use an API key.")
    return system


def begin(api_url: str, web_url: str, *, device_name: str) -> Pending:
    system = system_name()
    key = dpop.new_key()
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    listener = socket.create_server(("127.0.0.1", 0), backlog=8)
    try:
        redirect = f"http://127.0.0.1:{listener.getsockname()[1]}/callback"
        query = urlencode(
            {
                "client_id": CLIENT_ID,
                "redirect_uri": redirect,
                "code_challenge": dpop.b64(hashlib.sha256(verifier.encode()).digest()),
                "code_challenge_method": "S256",
                "dpop_jkt": dpop.thumbprint(key),
                "state": state,
                "device_name": device_name,
                "platform": system,
            }
        )
        return Pending(
            api_url.rstrip("/"),
            web_url.rstrip("/") + "/oauth/authorize?" + query,
            redirect,
            state,
            verifier,
            key,
            listener,
        )
    except BaseException:
        listener.close()
        raise


def _read_query(conn: socket.socket, seconds: float) -> dict[str, list[str]] | None:
    """The query of one ``GET /callback``; None for a stray, silent or broken connection."""
    end = time.monotonic() + seconds
    request = bytearray()
    try:
        while b"\r\n\r\n" not in request:
            conn.settimeout(max(0, end - time.monotonic()))
            chunk = conn.recv(4096)
            if not chunk or len(request) + len(chunk) > 16384:
                return None
            request.extend(chunk)
        method, target, version = request.split(b"\r\n", 1)[0].decode("ascii").split(" ")
        path, _, query = target.partition("?")
        if method != "GET" or path != "/callback" or version not in ("HTTP/1.0", "HTTP/1.1"):
            return None
        return parse_qs(query, keep_blank_values=True, strict_parsing=True)
    except (OSError, ValueError):
        return None


def _reply(conn: socket.socket, *, ok: bool) -> None:
    status = b"200 OK" if ok else b"400 Bad Request"
    # A browser that already left must not cost the code it delivered.
    with suppress(OSError):
        conn.sendall(
            b"HTTP/1.1 "
            + status
            + b"\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\n"
            + b"Connection: close\r\n\r\nReturn to your terminal."
        )


def _callback(pending: Pending, timeout: float) -> str:
    """Listen until a callback carries this attempt's ``state``; anything else is turned away."""
    deadline = time.monotonic() + timeout
    if pending.listener.fileno() == -1:  # already used
        raise AuthError("Sign-in callback missing or invalid.")
    with pending.listener as listener:
        while (left := deadline - time.monotonic()) > 0:
            listener.settimeout(left)
            try:
                conn, _ = listener.accept()
            except OSError:  # a probe that reset, or the deadline: only the deadline ends this
                time.sleep(0.05)
                continue
            with conn:
                fields = _read_query(conn, min(_CONNECTION_SECONDS, left)) or {}
                state = fields.get("state", [])
                if len(state) != 1 or not secrets.compare_digest(
                    state[0].encode(), pending.state.encode()
                ):
                    _reply(conn, ok=False)
                    continue
                cancelled = fields.get("error") == ["access_denied"]
                code = fields.get("code", [""])
                valid = (
                    "error" not in fields
                    and fields.get("iss") == [pending.api_url]
                    and len(code) == 1
                    and bool(code[0])
                )
                _reply(conn, ok=valid or cancelled)
                if cancelled:
                    raise AuthError("Sign-in was cancelled.")
                if not valid:
                    raise AuthError("Sign-in callback rejected.")
                return code[0]
    raise AuthError("Sign-in callback missing or invalid.")


def _no_netrc(request: requests.PreparedRequest) -> requests.PreparedRequest:
    """An explicit no-op auth keeps a netrc entry from adding an Authorization header."""
    return request


def _send(url: str, form: dict[str, str], headers: dict[str, str]) -> requests.Response:
    """One form post to the sign-in service, whatever it answers."""
    try:
        with requests.Session() as http:
            response = http.post(
                url,
                data=form,
                headers=headers,
                auth=_no_netrc,
                allow_redirects=False,
                timeout=30,
            )
    except requests.RequestException:
        raise APIError(0, "Could not reach the sign-in service.") from None
    return response


def _accepted(response: requests.Response) -> requests.Response:
    if response.status_code == 429 or response.status_code >= 500:
        raise APIError(
            response.status_code,
            f"The sign-in service is unavailable (HTTP {response.status_code}). Try again.",
        )
    if response.status_code != 200:
        # Only the fixed code is matched; the server's own text is never repeated.
        if "invalid_dpop_proof" in response.text:
            raise AuthError(PROOF_REFUSED)
        raise AuthError("Authorization refused. Run dagnam login again.")
    return response


def post(url: str, form: dict[str, str], headers: dict[str, str]) -> requests.Response:
    return _accepted(_send(url, form, headers))


def token_request(api_url: str, key: dpop.PrivateKey, form: dict[str, str]) -> requests.Response:
    """A token endpoint post with a new proof of ``key``; the caller reads the answer."""
    url = api_url + "/v2/oauth/token"
    proof = dpop.proof(
        key, method="POST", url=url, jti=secrets.token_urlsafe(32), iat=int(time.time())
    )
    return _send(url, form, {"DPoP": proof})


def session_of(response: requests.Response, key: dpop.PrivateKey, api_url: str) -> Session:
    try:
        match response.json():
            case {
                "access_token": str(access),
                "refresh_token": str(rotated),
                "expires_in": int(seconds),
            } if access and rotated and seconds > 0:
                return Session(access, rotated, time.time() + seconds, key, api_url)
            case _:
                pass
    except ValueError:
        pass
    raise AuthError("Invalid token response.")


def _token(api_url: str, key: dpop.PrivateKey, form: dict[str, str]) -> Session:
    return session_of(_accepted(token_request(api_url, key, form)), key, api_url)


def finish(pending: Pending, *, timeout: float = 300) -> Session:
    code = _callback(pending, timeout)
    return _token(
        pending.api_url,
        pending.key,
        {
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": code,
            "redirect_uri": pending.redirect_uri,
            "code_verifier": pending.verifier,
        },
    )


def refresh(session: Session | AccessToken, store: ModuleType = credential_store) -> Session:
    """Never present an already rotated refresh token, even across processes."""
    with store.lock():
        saved = store.load()
        if not saved or saved[0] != "session":
            raise AuthError("Session ended. Run dagnam login again.")
        current = Session.load(saved[1])
        token = AccessToken.of(session) if isinstance(session, Session) else session
        check_issuer(token, current.api_url)
        if token.thumbprint != dpop.thumbprint(current.key):
            raise AuthError("Session changed. Create a new client.")
        if isinstance(session, Session):
            rotated = session.refresh_token != current.refresh_token
        else:
            rotated = token != current.access_token
        if rotated and current.expires_at > time.time() + _EXPIRY_MARGIN:
            return current
        new = _token(
            current.api_url,
            current.key,
            {"grant_type": "refresh_token", "refresh_token": current.refresh_token},
        )
        store.update("session", new.dump())
        return new


def expiring(token: str) -> bool:
    """Whether :func:`current` would rotate the session before sending it."""
    return isinstance(token, AccessToken) and time.time() > token.expires_at - _EXPIRY_MARGIN


def current(token: str) -> str:
    """The bearer to send now: a stored session is rotated just before it expires."""
    if isinstance(token, AccessToken) and expiring(token):
        try:
            return AccessToken.of(refresh(token))
        except APIError:
            # A short outage must not fail a call whose stored token is still good.
            if time.time() >= token.expires_at:
                raise
    return token


def revoke(session: Session) -> None:
    post(session.api_url + "/v2/oauth/revoke", {"token": session.refresh_token}, {})
