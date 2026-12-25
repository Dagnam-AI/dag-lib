"""Sign-in by a code typed in another browser (RFC 8628), for a computer that cannot open one."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING

from dagnam._core import dpop, signin
from dagnam._core.exceptions import APIError, AuthError

if TYPE_CHECKING:
    from requests import Response

_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
# Seconds added to the wait each time the service asks, or cannot answer (RFC 8628 section 3.5).
_SLOWER = 5


@dataclass(frozen=True, repr=False)
class Pending:
    api_url: str
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int
    key: dpop.PrivateKey


def _shown(text: str) -> bool:
    """Whether a server's text is safe to print: not empty, no terminal control characters."""
    return bool(text) and text.isprintable()


def begin(api_url: str, *, device_name: str) -> Pending:
    """Ask for a code pair, bound to a new device key."""
    api_url = api_url.rstrip("/")
    key = dpop.new_key()
    response = signin.post(
        api_url + "/v2/oauth/device",
        {
            "client_id": signin.CLIENT_ID,
            "dpop_jkt": dpop.thumbprint(key),
            "device_name": device_name,
            "platform": signin.system_name(),
        },
        {},
    )
    try:
        match response.json():
            case {
                "device_code": str(device_code),
                "user_code": str(user_code),
                "verification_uri": str(address),
                "expires_in": int(seconds),
                "interval": int(interval),
            } if (
                device_code
                and _shown(user_code)
                and _shown(address)
                and address.startswith(("https://", "http://"))
                and seconds > 0
                and interval > 0
            ):
                return Pending(api_url, device_code, user_code, address, seconds, interval, key)
            case _:
                pass
    except ValueError:
        pass
    raise AuthError("Invalid device sign-in response.")


def _refusal(response: Response) -> str:
    """The OAuth error code of a refused poll; "" when there is none."""
    try:
        match response.json():
            case {"error": str(code)}:
                return code
            case _:
                return ""
    except ValueError:
        return ""


def finish(pending: Pending) -> signin.Session:
    """Poll until the person decides or the code's life ends."""
    form = {
        "grant_type": _GRANT,
        "device_code": pending.device_code,
        "client_id": signin.CLIENT_ID,
    }
    deadline = time.monotonic() + pending.expires_in
    wait = pending.interval
    while time.monotonic() + wait < deadline:
        time.sleep(wait)
        try:
            response = signin.token_request(pending.api_url, pending.key, form)
        except APIError:  # unreachable for now: the code still stands
            wait += _SLOWER
            continue
        if response.status_code == 200:
            return signin.session_of(response, pending.key, pending.api_url)
        if response.status_code == 429 or response.status_code >= 500:
            wait += _SLOWER
            continue
        match _refusal(response):
            case "authorization_pending":
                pass
            case "slow_down":
                wait += _SLOWER
            case "access_denied":
                raise AuthError("Sign-in was refused in the browser.")
            case "expired_token":
                break
            case "invalid_dpop_proof":
                raise AuthError(signin.PROOF_REFUSED)
            case _:
                raise AuthError("Authorization refused. Run dagnam login --device again.")
    raise AuthError("The code expired before it was approved. Run dagnam login --device again.")
