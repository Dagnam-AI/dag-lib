"""Sign-in by a code typed in another browser (RFC 8628), for a computer that cannot open one."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from dagnam._core import dpop, signin
from dagnam._core.exceptions import APIError, AuthError

if TYPE_CHECKING:
    from requests import Response

_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
# Seconds added to the wait each time the service asks, or cannot answer (RFC 8628 section 3.5).
_SLOWER = 5
# The service's codes are two groups of four capital letters: nothing else is printed for one.
_USER_CODE = re.compile(r"[A-Z]{4}-[A-Z]{4}")
_REFUSED = "Authorization refused. Run dagnam login --device again."
_EXPIRED = "The code expired before it was approved. Run dagnam login --device again."
_MAYBE_APPROVED = (
    "The sign-in may have been approved. Check your sessions in Settings, "
    "then run dagnam login --device again."
)


@dataclass(frozen=True, repr=False)
class Pending:
    api_url: str
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int
    key: dpop.PrivateKey


def _on_website(address: str, web_url: str) -> bool:
    """Whether the server's address is safe to print and is a page of ``web_url`` itself.

    The person types their password there, so an API must not be able to choose the site.
    """
    given, own = urlsplit(address), urlsplit(web_url)
    return (
        address.isprintable()
        and " " not in address
        and given.scheme in ("https", "http")
        # The whole authority, so user info or another port is another site.
        and (given.scheme, given.netloc) == (own.scheme, own.netloc)
    )


def begin(api_url: str, web_url: str, *, device_name: str) -> Pending:
    """Ask for a code pair, bound to a new device key, to be typed on ``web_url``."""
    api_url = api_url.rstrip("/")
    key = dpop.new_key()
    form = {
        "client_id": signin.CLIENT_ID,
        "dpop_jkt": dpop.thumbprint(key),
        "device_name": device_name,
        "platform": signin.system_name(),
    }
    try:
        response = signin.post(api_url + "/v2/oauth/device", form, {})
    except AuthError:
        raise AuthError(_REFUSED) from None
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
                and _USER_CODE.fullmatch(user_code)
                and _on_website(address, web_url)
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
    # A poll got no usable answer, and nothing since shows that the code is still unspent.
    lost = False
    while time.monotonic() + wait < deadline:
        time.sleep(wait)
        try:
            response = signin.token_request(pending.api_url, pending.key, form)
        except APIError:  # no answer: the service may still have acted on the poll
            lost = True
            wait += _SLOWER
            continue
        if response.status_code == 200:
            return signin.session_of(response, pending.key, pending.api_url)
        if response.status_code == 429 or response.status_code >= 500:
            lost = lost or response.status_code >= 500
            wait += _SLOWER
            continue
        match _refusal(response):
            case "authorization_pending":
                lost = False
            case "slow_down":
                lost = False
                wait += _SLOWER
            case "access_denied":
                raise AuthError("Sign-in was refused in the browser.")
            case "expired_token":
                break
            case "invalid_grant" if lost:
                break
            case "invalid_dpop_proof":
                raise AuthError(signin.PROOF_REFUSED)
            case _:
                raise AuthError(_REFUSED)
    raise AuthError(_MAYBE_APPROVED if lost else _EXPIRED)
