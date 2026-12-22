"""Account and usage requests."""

from dagnam._core.client.base import DEFAULT_TIMEOUT, APIError, requests
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import quote_path_segment, raise_for_generic, response_json_object
from dagnam._core.client.workspaces import WorkspacesMixin
from dagnam._types import JsonObject, ensure_json_object


def storage_quota(snapshot: JsonObject) -> JsonObject:
    storage = ensure_json_object(snapshot.get("storage"))
    limits = snapshot.get("limits")
    if isinstance(limits, list):
        for row in limits:
            if isinstance(row, dict) and row.get("key") == "storage.bytes":
                return {"used_bytes": storage["datasets"], "limit_bytes": row["limit"]}
    raise ValueError("Missing storage.bytes limit")


class AccountClientMixin(WorkspacesMixin):
    def register(self, email: str, password: str) -> JsonObject:
        """Create an account without sending a credential."""
        url = f"{self.api_url}/v2/auth/register"
        try:
            resp = requests.request(
                "POST",
                url,
                json={"email": email, "password": password},
                timeout=DEFAULT_TIMEOUT,
                allow_redirects=ALLOW_REDIRECTS,
            )
        except requests.ConnectionError as exc:
            raise APIError(0, f"Connection failed: {exc}") from exc
        except requests.Timeout as exc:
            raise APIError(0, f"Request timed out: {exc}") from exc

        raise_for_generic(resp)
        return response_json_object(resp)

    def _account_get(self, path: str, params: dict[str, str] | None = None) -> JsonObject:
        return response_json_object(
            self._request(
                "GET", path, params=params, raise_for=raise_for_generic, allow_redirects=False
            )
        )

    def get_usage(self, from_: str, to: str, meter: str) -> JsonObject:
        return self._account_get(
            "/v2/entitlements/usage", {"from": from_, "to": to, "meter": meter}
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

    def get_credit_history(self) -> JsonObject:
        return self._account_get("/v2/entitlements/credits/history")

    def get_entitlements(self) -> JsonObject:
        return self._account_get("/v2/entitlements/me")

    def get_api_key_usage(self, key_id: str) -> JsonObject:
        return self._account_get(f"/v2/users/me/api-keys/{quote_path_segment(key_id)}/usage")

    def get_public_profile(self, username: str) -> JsonObject:
        return self._account_get(f"/v2/users/{quote_path_segment(username)}/profile")
