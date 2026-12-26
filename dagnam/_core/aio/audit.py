"""Async workload-audit publish client methods.

Async mirror of ``dagnam._core.client.audit.AuditClientMixin``: the same
routes, the same bodies, the same uniform 404 for a key without the ``write``
scope. The shared ``_request`` transport wraps connect/timeout failures into
``APIError``, so this mixin only maps the response body.

It publishes; it does NOT tear an audit down. ``cancel_audit`` and ``delete_audit`` exist on the
sync client only, because a teardown is the platform's one walk plus what the caller does with
its receipt (the walk timeout, the single send, the local files, the exit status), all of which
live in the CLI and in :mod:`dagnam.audit.cleanup`. An async caller that wants one calls the sync
client; there is no second, subtly different copy of the rules here. Likewise no preflight and
no resumable creates: there is no async ``audit run``.
"""

from __future__ import annotations

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client.audit import AUDITS_PATH, raise_for_audit
from dagnam._core.exceptions import ResponseError
from dagnam._core.wire import v2
from dagnam._types import JsonArray, JsonObject, ensure_json_object


class AsyncAuditMixin(BaseAsyncDagnamClient):
    """Async workload-audit publish methods for AsyncDagnamClient."""

    async def _audit_req(
        self,
        method: str,
        path: str,
        json_body: JsonObject | None = None,
        *,
        idempotent: bool = False,
    ) -> JsonObject:
        resp = await self._request(
            method, path, json=json_body, raise_for=raise_for_audit, idempotent=idempotent
        )
        return ensure_json_object(resp.json())

    async def create_audit(self, payload: JsonObject) -> JsonObject:
        """``POST /v2/audits`` with an ``Idempotency-Key`` (see the sync twin)."""
        return await self._audit_req("POST", AUDITS_PATH, payload, idempotent=True)

    async def claim_audit_resources(self, audit_id: str, entries: JsonArray) -> JsonObject:
        """``POST /v2/audits/{id}/claims`` (see the sync twin)."""
        return await self._audit_req(
            "POST", v2("/audits/{a}/claims", a=audit_id), {"entries": entries}
        )

    async def create_audit_candidate(self, audit_id: str, payload: JsonObject) -> JsonObject:
        """``POST /v2/audits/{id}/candidates`` (idempotent per workload x kind)."""
        return await self._audit_req("POST", v2("/audits/{a}/candidates", a=audit_id), payload)

    async def patch_audit_candidate(
        self, audit_id: str, candidate_id: str, payload: JsonObject
    ) -> JsonObject:
        """``PATCH /v2/audits/{id}/candidates/{cid}``: record one step of a candidate."""
        path = v2("/audits/{a}/candidates/{c}", a=audit_id, c=candidate_id)
        return await self._audit_req("PATCH", path, payload)

    async def get_audit(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}``: the audit with its status."""
        return await self._audit_req("GET", v2("/audits/{a}", a=audit_id))

    async def resume_audit(self, audit_id: str) -> JsonObject:
        """``POST /v2/audits/{id}/resume``: un-halt the audit."""
        return await self._audit_req("POST", v2("/audits/{a}/resume", a=audit_id))

    async def halt_audit(self, audit_id: str, reason: str) -> JsonObject:
        """``POST /v2/audits/{id}/halt``: the run stopped short, and why."""
        return await self._audit_req("POST", v2("/audits/{a}/halt", a=audit_id), {"reason": reason})

    async def get_audit_report(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}/report`` (see the sync twin)."""
        return await self._audit_req("GET", v2("/audits/{a}/report", a=audit_id))

    async def keep_audit_candidate(self, audit_id: str, candidate_id: str) -> JsonObject:
        """``POST .../candidates/{cid}/keep`` (see the sync twin)."""
        path = v2("/audits/{a}/candidates/{c}/keep", a=audit_id, c=candidate_id)
        return await self._audit_req("POST", path)

    async def list_audit_sources(self) -> JsonArray:
        """``GET /v2/audits/sources`` (see the sync twin)."""
        resp = await self._request("GET", v2("/audits/sources"), raise_for=raise_for_audit)
        found = resp.json()
        if not isinstance(found, list):
            raise ResponseError(resp.status_code, "the audit sources were not a list")
        return found


__all__ = ["AsyncAuditMixin"]
