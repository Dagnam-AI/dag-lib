"""Account and usage requests."""

from dagnam._core.auth import get_web_url
from dagnam._core.client.base import DEFAULT_TIMEOUT, APIError, requests
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import raise_for_generic, response_json_object
from dagnam._core.client.rejections import annotate_api_error
from dagnam._core.client.workspaces import WorkspacesMixin
from dagnam._core.wire import v2
from dagnam._types import JsonObject, ResponseLike

SIGNUP_PLACE_REQUIRED = (
    "Could not start the sign-up from here. Create your account at dagnam.ai,"
    " then sign in with `dagnam login`."
)


def place_url(api_url: str) -> str | None:
    """Where the website says where a sign-up comes from; None with no known website."""
    web = get_web_url(api_url)
    return f"{web}/place" if web else None


def place_of(body: object) -> str | None:
    """The signed place in the website's answer, or None when it holds none."""
    place = body.get("place") if isinstance(body, dict) else None
    return place if isinstance(place, str) else None


def raise_for_register(resp: ResponseLike) -> None:
    """``raise_for_generic``, saying what to do when the platform needs a place it was not sent."""
    try:
        raise_for_generic(resp)
    except APIError as exc:
        annotate_api_error(exc, resp)
        if exc.code != "place_confirmation_required":
            raise
        raise APIError(
            exc.status_code, SIGNUP_PLACE_REQUIRED, code=exc.code, request_id=exc.request_id
        ) from exc


def _signup_place(api_url: str) -> str | None:
    url = place_url(api_url)
    if url is None:
        return None
    try:
        resp = requests.get(url, timeout=DEFAULT_TIMEOUT, allow_redirects=ALLOW_REDIRECTS)
        return place_of(resp.json()) if resp.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def storage_quota(snapshot: JsonObject) -> JsonObject:
    """``used_bytes`` is all the limit counts: datasets, checkpoints, models and the rest."""
    limits = snapshot.get("limits")
    if isinstance(limits, list):
        for row in limits:
            if isinstance(row, dict) and row.get("key") == "storage.bytes":
                return {"used_bytes": row["current"], "limit_bytes": row["limit"]}
    raise ValueError("Missing storage.bytes limit")


def query_params(**values: str | int | None) -> dict[str, str]:
    """The query parameters that were given."""
    return {name.rstrip("_"): str(value) for name, value in values.items() if value is not None}


def redirected_path(location: str, api_url: str) -> str:
    """The path of a renamed handle's profile, on this platform only."""
    path = location.removeprefix(api_url)
    if not path.startswith("/v2/users/"):
        raise APIError(308, "The profile moved to an unexpected address.")
    return path


def raise_for_profile(resp: ResponseLike) -> None:
    if resp.status_code != 308:
        raise_for_generic(resp)


class AccountClientMixin(WorkspacesMixin):
    def register(self, email: str, password: str, *, age_16_or_older: bool) -> JsonObject:
        """Create an account without sending a credential.

        ``age_16_or_older`` is the person's own confirmation; the platform refuses without it.
        The platform may refuse a sign-up by country.
        """
        url = f"{self.api_url}/v2/auth/register"
        body: JsonObject = {
            "email": email,
            "password": password,
            "age_16_or_older": age_16_or_older,
        }
        place = _signup_place(self.api_url)
        if place is not None:
            body["place"] = place
        try:
            resp = requests.request(
                "POST",
                url,
                json=body,
                timeout=DEFAULT_TIMEOUT,
                allow_redirects=ALLOW_REDIRECTS,
            )
        except requests.ConnectionError as exc:
            raise APIError(0, f"Connection failed: {exc}") from exc
        except requests.Timeout as exc:
            raise APIError(0, f"Request timed out: {exc}") from exc

        raise_for_register(resp)
        return response_json_object(resp)

    def _account_get(self, path: str, params: dict[str, str] | None = None) -> JsonObject:
        return response_json_object(
            self._request(
                "GET", path, params=params, raise_for=raise_for_generic, allow_redirects=False
            )
        )

    def get_usage(
        self,
        from_: str | None = None,
        to: str | None = None,
        meter: str | None = None,
        *,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> JsonObject:
        return self._account_get(
            "/v2/entitlements/usage",
            query_params(from_=from_, to=to, meter=meter, cursor=cursor, limit=limit),
        )

    def get_storage_quota(self) -> JsonObject:
        return storage_quota(self.get_entitlements())

    def get_credit_balance(self) -> int:
        """Keep the scalar balance for callers tracking a change in spend."""
        body = self.get_credits()
        balance = body.get("balance")
        if not isinstance(balance, int) or isinstance(balance, bool):
            raise TypeError("Credit balance response did not include a 'balance' integer")
        return balance

    def get_me(self) -> JsonObject:
        return self._account_get("/v2/auth/me")

    def get_credits(self) -> JsonObject:
        return self._account_get("/v2/entitlements/credits")

    def get_credit_history(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        return self._account_get(
            "/v2/entitlements/credits/history", query_params(cursor=cursor, limit=limit)
        )

    def get_entitlements(self) -> JsonObject:
        return self._account_get("/v2/entitlements/me")

    def get_account_standing(self) -> JsonObject:
        """Answers any valid credential, whatever its scopes."""
        return self._account_get("/v2/entitlements/standing")

    def get_api_key_usage(self, key_id: str) -> JsonObject:
        return self._account_get(v2("/users/me/api-keys/{key_id}/usage", key_id=key_id))

    def get_public_profile(self, username: str) -> JsonObject:
        resp = self._request(
            "GET",
            v2("/users/{username}/profile", username=username),
            raise_for=raise_for_profile,
            allow_redirects=False,
        )
        if resp.status_code == 308:
            return self._account_get(
                redirected_path(resp.headers.get("Location", ""), self.api_url)
            )
        return response_json_object(resp)
