"""Browser authorization, single-use loopback callback and device token rotation."""

from __future__ import annotations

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
from dagnam._core.exceptions import AuthError

CLIENT_ID = "dagnam-lib"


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


class AccessToken(str):
    """Identify a stored session across client construction without retaining its private key."""

    issuer: str
    thumbprint: str
    expires_at: float

    # The defaults let pickle and copy rebuild the string before restoring the attributes.
    def __new__(
        cls, value: str, issuer: str = "", thumbprint: str = "", expires_at: float = 0
    ) -> AccessToken:
        token = super().__new__(cls, value)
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
    if isinstance(token, AccessToken) and token.issuer != url:
        raise AuthError("Stored session belongs to another API URL. Run dagnam login again.")


@dataclass(frozen=True, repr=False)
class Pending:
    api_url: str
    authorize_url: str
    redirect_uri: str
    state: str
    verifier: str
    key: dpop.PrivateKey
    listener: socket.socket


def begin(api_url: str, web_url: str, *, device_name: str) -> Pending:
    system = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(platform.system())
    if system is None:
        raise AuthError("Unsupported system. Please use an API key.")
    key = dpop.new_key()
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    listener = socket.create_server(("127.0.0.1", 0), backlog=1)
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


def _callback(pending: Pending, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    with pending.listener as listener:
        listener.settimeout(timeout)
        conn, _ = listener.accept()
    with conn:
        request = bytearray()
        while b"\r\n\r\n" not in request:
            conn.settimeout(max(0, deadline - time.monotonic()))
            chunk = conn.recv(4096)
            if not chunk or len(request) + len(chunk) > 16384:
                raise AuthError("Invalid sign-in callback.")
            request.extend(chunk)
        method, target, version = request.split(b"\r\n", 1)[0].decode("ascii").split(" ")
        path, _, query = target.partition("?")
        fields = parse_qs(query, keep_blank_values=True, strict_parsing=True)
        valid = (
            method == "GET"
            and path == "/callback"
            and version in ("HTTP/1.0", "HTTP/1.1")
            and len(fields["state"]) == 1
            and secrets.compare_digest(fields["state"][0].encode(), pending.state.encode())
            and fields["iss"] == [pending.api_url]
            and len(fields["code"]) == 1
            and bool(fields["code"][0])
            and "error" not in fields
        )
        status = b"200 OK" if valid else b"400 Bad Request"
        conn.sendall(
            b"HTTP/1.1 "
            + status
            + b"\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\nConnection: close\r\n\r\nReturn to your terminal."
        )
        if not valid:
            raise AuthError("Sign-in callback rejected.")
        return fields["code"][0]


def _no_netrc(request: requests.PreparedRequest) -> requests.PreparedRequest:
    """An explicit no-op auth keeps a netrc entry from adding an Authorization header."""
    return request


def _post(url: str, form: dict[str, str], headers: dict[str, str]) -> requests.Response:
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
        raise AuthError("Could not reach the sign-in service.") from None
    if response.status_code == 429 or response.status_code >= 500:
        raise AuthError(
            f"The sign-in service is unavailable (HTTP {response.status_code}). Try again."
        )
    if response.status_code != 200:
        raise AuthError("Authorization refused. Run dagnam login again.")
    return response


def _token(api_url: str, key: dpop.PrivateKey, form: dict[str, str]) -> Session:
    url = api_url + "/v2/oauth/token"
    proof = dpop.proof(
        key, method="POST", url=url, jti=secrets.token_urlsafe(32), iat=int(time.time())
    )
    response = _post(url, form, {"DPoP": proof})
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


def finish(pending: Pending, *, timeout: float = 300) -> Session:
    try:
        code = _callback(pending, timeout)
    except (OSError, ValueError, KeyError):
        raise AuthError("Sign-in callback missing or invalid.") from None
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
        if rotated:
            return current
        new = _token(
            current.api_url,
            current.key,
            {"grant_type": "refresh_token", "refresh_token": current.refresh_token},
        )
        store.save("session", new.dump())
        return new


def current(token: str) -> str:
    """The bearer to send now: a stored session is rotated just before it expires."""
    if isinstance(token, AccessToken) and time.time() > token.expires_at - 60:
        return AccessToken.of(refresh(token))
    return token


def revoke(session: Session) -> None:
    _post(session.api_url + "/v2/oauth/revoke", {"token": session.refresh_token}, {})
