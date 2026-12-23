"""Account and usage requests."""

from dagnam._core.aio.workspaces import WorkspacesMixin
from dagnam._core.client.account import (
    query_params,
    raise_for_profile,
    redirected_path,
    storage_quota,
)
from dagnam._core.client.common import raise_for_generic, response_json_object
from dagnam._core.wire import v2
from dagnam._types import JsonObject


class AsyncAccountMixin(WorkspacesMixin):
    async def register(self, email: str, password: str, *, age_16_or_older: bool) -> JsonObject:
        """Create an account; ``age_16_or_older`` is the person's own confirmation."""
        return response_json_object(
            await self._request(
                "POST",
                "/v2/auth/register",
                json={"email": email, "password": password, "age_16_or_older": age_16_or_older},
                headers={"Accept": "application/json"},
                raise_for=raise_for_generic,
            )
        )

    async def _account_get(self, path: str, params: dict[str, str] | None = None) -> JsonObject:
        return response_json_object(
            await self._request("GET", path, params=params, raise_for=raise_for_generic)
        )

    async def get_usage(
        self,
        from_: str | None = None,
        to: str | None = None,
        meter: str | None = None,
        *,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> JsonObject:
        return await self._account_get(
            "/v2/entitlements/usage",
            query_params(from_=from_, to=to, meter=meter, cursor=cursor, limit=limit),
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

    async def get_credit_history(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        return await self._account_get(
            "/v2/entitlements/credits/history", query_params(cursor=cursor, limit=limit)
        )

    async def get_entitlements(self) -> JsonObject:
        return await self._account_get("/v2/entitlements/me")

    async def get_account_standing(self) -> JsonObject:
        """Answers any valid credential, whatever its scopes."""
        return await self._account_get("/v2/entitlements/standing")

    async def get_api_key_usage(self, key_id: str) -> JsonObject:
        return await self._account_get(v2("/users/me/api-keys/{key_id}/usage", key_id=key_id))

    async def get_public_profile(self, username: str) -> JsonObject:
        resp = await self._request(
            "GET",
            v2("/users/{username}/profile", username=username),
            raise_for=raise_for_profile,
        )
        if resp.status_code == 308:
            return await self._account_get(
                redirected_path(resp.headers.get("Location", ""), self.api_url)
            )
        return response_json_object(resp)

    async def get_platform_build(self) -> JsonObject:
        return await self._account_get("/health/build")
