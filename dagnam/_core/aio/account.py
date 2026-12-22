"""Account and usage requests."""

from dagnam._core.aio.workspaces import WorkspacesMixin
from dagnam._core.client.account import storage_quota
from dagnam._core.client.common import quote_path_segment, raise_for_generic, response_json_object
from dagnam._types import JsonObject


class AsyncAccountMixin(WorkspacesMixin):
    async def register(self, email: str, password: str) -> JsonObject:
        return response_json_object(
            await self._request(
                "POST",
                "/v2/auth/register",
                json={"email": email, "password": password},
                headers={"Accept": "application/json"},
                raise_for=raise_for_generic,
            )
        )

    async def _account_get(self, path: str, params: dict[str, str] | None = None) -> JsonObject:
        return response_json_object(
            await self._request("GET", path, params=params, raise_for=raise_for_generic)
        )

    async def get_usage(self, from_: str, to: str, meter: str) -> JsonObject:
        return await self._account_get(
            "/v2/entitlements/usage", {"from": from_, "to": to, "meter": meter}
        )

    async def get_storage_quota(self) -> JsonObject:
        return storage_quota(await self.get_entitlements())

    async def get_credit_balance(self) -> int:
        """Keep the scalar balance for callers tracking a change in spend."""
        body = await self.get_credits()
        balance = body.get("balance")
        if not isinstance(balance, int) or isinstance(balance, bool):
            raise TypeError("Credit balance response did not include a 'balance' integer")
        return balance

    async def get_me(self) -> JsonObject:
        return await self._account_get("/v2/auth/me")

    async def get_credits(self) -> JsonObject:
        return await self._account_get("/v2/entitlements/credits")

    async def get_credit_history(self) -> JsonObject:
        return await self._account_get("/v2/entitlements/credits/history")

    async def get_entitlements(self) -> JsonObject:
        return await self._account_get("/v2/entitlements/me")

    async def get_api_key_usage(self, key_id: str) -> JsonObject:
        return await self._account_get(f"/v2/users/me/api-keys/{quote_path_segment(key_id)}/usage")

    async def get_public_profile(self, username: str) -> JsonObject:
        return await self._account_get(f"/v2/users/{quote_path_segment(username)}/profile")

    async def get_platform_build(self) -> JsonObject:
        return await self._account_get("/health/build")
