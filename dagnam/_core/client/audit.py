"""Synchronous workload-audit publish client methods.

The routes ``dagnam audit run`` uses to mirror a local audit into the
account: the scan header with its workloads, a candidate per workload x kind,
one PATCH per step, the read and the resume a run starts with, and the three
that end a run -- halt, cancel, delete (the last two answer at once and finish in
the background; their receipt is read). Also the platform's own reads of an audit
(report, sources) and the upload of an export the platform scans. Every write
needs an API key with the ``write`` scope; a key without it is refused with a
403, and an audit belonging to somebody else is a 404.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from dagnam._core._resume import confirmed_by, created_body, gone
from dagnam._core.client.base import DEFAULT_TIMEOUT, BaseDagnamClient
from dagnam._core.client.base_download import ALLOW_REDIRECTS
from dagnam._core.client.common import (
    UNPARSEABLE_BODY,
    raise_for_generic,
    response_json_object,
    response_json_value,
    short_error_text,
)
from dagnam._core.client.dataset_upload import FileSource
from dagnam._core.client.projects import no_parts
from dagnam._core.exceptions import (
    APIError,
    DagnamError,
    EndpointsServingError,
    ResponseError,
    TeardownInProgressError,
)
from dagnam._core.transfer import parse_ticket, send
from dagnam._core.wire import v2
from dagnam._types import JsonArray, JsonObject

if TYPE_CHECKING:
    from dagnam._types import JsonResponseLike

AUDITS_PATH = v2("/audits")
WALK_TIMEOUT = (10.0, 300.0)
"""(connect, read) for the account's own cancel and delete: sent once, so given time to answer."""
BUILD_PATH = "/health/build"
"""Which build the platform runs; unversioned and unauthenticated, on the API base."""


TEARDOWN_BUSY = "teardown_in_progress"
"""The ``code`` of a 409 while another cancel or delete of the same audit runs."""
ENDPOINTS_SERVING = "endpoints_serving"
"""The ``code`` of a 409 when the delete stopped because an endpoint of the audit is serving."""
AUDIT_HALTED_CODE = "audit_halted"
"""The ``code`` of a 409 refusing a publish without ``resume`` to a halted audit."""
REFUSED_STEP_CODES = frozenset({AUDIT_HALTED_CODE, "invalid_transition"})
"""409 codes of an audit write that stay ``APIError``: the generic table would read
``invalid_transition`` as a deployment's state, and the publisher drops a refused step by status."""
SERVING_TEXT_MAX = 8192
"""The longest refusal sentence kept: it names up to five endpoints, whose names can be long."""


def raise_for_audit(resp: JsonResponseLike) -> None:
    """``raise_for_generic``, except that the platform's refusals to go on are typed.

    The 409 "a teardown is running" is an "ask again shortly" answer and the 409 "endpoints are
    serving" is a refusal a person must act on; both carry their problem ``code``.
    """
    if resp.status_code == 409:
        try:
            data = resp.json()
        except UNPARSEABLE_BODY:
            data = None
        if isinstance(data, dict):
            code = data.get("code")
            words = str(data.get("detail") or code)
            if code == TEARDOWN_BUSY:
                raise TeardownInProgressError(
                    409,
                    short_error_text(words),
                    code=code,
                    retry_after_header=resp.headers.get("Retry-After"),
                )
            if code == ENDPOINTS_SERVING:
                listed = data.get("endpoints")
                raise EndpointsServingError(
                    words[:SERVING_TEXT_MAX],
                    [e for e in listed if isinstance(e, dict)] if isinstance(listed, list) else [],
                )
            if code in REFUSED_STEP_CODES:
                raise APIError(409, short_error_text(words), code=str(code))
    raise_for_generic(resp)


class AuditClientMixin(BaseDagnamClient):
    """Workload-audit publish methods for DagnamClient."""

    def _audit_request(
        self,
        method: str,
        path: str,
        json_body: JsonObject | None = None,
        *,
        idempotent: bool = False,
        resumable: bool = False,
        resume_nonce: str | None = None,
        walk: bool = False,
        params: dict[str, str] | None = None,
    ) -> JsonObject:
        resp = self._request(
            method,
            f"{self.api_url}{path}",
            raise_for=raise_for_audit,
            json=json_body,
            params=params,
            timeout=WALK_TIMEOUT if walk else DEFAULT_TIMEOUT,
            allow_redirects=ALLOW_REDIRECTS,
            idempotent=idempotent,
            resumable=resumable,
            resume_salt=resume_nonce,
            confirm=confirmed_by(self.get_audit, gone()) if resumable else None,
            retry=not walk,
        )
        body = response_json_object(resp)
        # A replay that dropped its body points at the audit it made: read it.
        return created_body(resp, body, self.get_audit) if resumable else body

    def create_audit(self, payload: JsonObject, *, resume_nonce: str | None = None) -> JsonObject:
        """``POST /v2/audits``: the scan header and every workload it found.

        Sends an ``Idempotency-Key`` the platform deduplicates on, so a transient
        failure retries into the first answer instead of opening a second audit.
        Resumable (``resume_creates``): the body names the audit's own project,
        and ``resume_nonce`` -- a value the caller saved before asking -- keeps
        one directory's audit from replaying another's.
        """
        return self._audit_request(
            "POST", AUDITS_PATH, payload, idempotent=True, resumable=True, resume_nonce=resume_nonce
        )

    def create_audit_candidate(self, audit_id: str, payload: JsonObject) -> JsonObject:
        """``POST /v2/audits/{id}/candidates`` (idempotent per workload x kind)."""
        return self._audit_request("POST", v2("/audits/{a}/candidates", a=audit_id), payload)

    def patch_audit_candidate(
        self, audit_id: str, candidate_id: str, payload: JsonObject
    ) -> JsonObject:
        """``PATCH /v2/audits/{id}/candidates/{cid}``: record one step of a candidate."""
        path = v2("/audits/{a}/candidates/{c}", a=audit_id, c=candidate_id)
        return self._audit_request("PATCH", path, payload)

    def get_audit(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}``: the audit with its status; a uniform 404 once it is gone."""
        return self._audit_request("GET", v2("/audits/{a}", a=audit_id))

    def resume_audit(self, audit_id: str) -> JsonObject:
        """``POST /v2/audits/{id}/resume``: un-halt the audit for a run starting again."""
        return self._audit_request("POST", v2("/audits/{a}/resume", a=audit_id))

    def halt_audit(self, audit_id: str, reason: str) -> JsonObject:
        """``POST /v2/audits/{id}/halt``: the run stopped short, and why."""
        return self._audit_request("POST", v2("/audits/{a}/halt", a=audit_id), {"reason": reason})

    def cancel_audit(self, audit_id: str) -> JsonObject:
        """``POST /v2/audits/{id}/cancel``: pause deployments, cancel runs, delete nothing.

        The platform answers ``{"audit_id", "audit_status", "job_id"}`` (202) and walks the
        artifacts in the background; :meth:`get_audit_receipt` reads what it did. Sent once: a
        failure is the caller's to handle, and asking again is safe.
        """
        return self._audit_request("POST", v2("/audits/{a}/cancel", a=audit_id), walk=True)

    def delete_audit(self, audit_id: str, *, include_endpoints: bool = False) -> JsonObject:
        """``DELETE /v2/audits/{id}``: delete every artifact it published.

        Answers like :meth:`cancel_audit` (202, then the receipt), or with the stored receipt (200)
        for an audit already deleted. While an endpoint of the audit is serving the platform
        deletes nothing and answers ``409 endpoints_serving``, raised as
        :class:`~dagnam.audit.EndpointsServingError`; ``include_endpoints=True`` deletes those
        endpoints too, and apps calling them start getting errors.
        """
        return self._audit_request(
            "DELETE",
            v2("/audits/{a}", a=audit_id),
            walk=True,
            params={"include_endpoints": "true"} if include_endpoints else None,
        )

    def get_audit_receipt(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}/receipt``: the latest cancel or delete receipt; 404 until one exists."""
        return self._audit_request("GET", v2("/audits/{a}/receipt", a=audit_id))

    def get_audit_report(self, audit_id: str) -> JsonObject:
        """``GET /v2/audits/{id}/report``: the report the platform builds from the published audit."""
        return self._audit_request("GET", v2("/audits/{a}/report", a=audit_id))

    def keep_audit_candidate(self, audit_id: str, candidate_id: str) -> JsonObject:
        """``POST .../candidates/{cid}/keep``: the audit's cancel and delete spare its endpoint."""
        path = v2("/audits/{a}/candidates/{c}/keep", a=audit_id, c=candidate_id)
        return self._audit_request("POST", path)

    def list_audit_sources(self) -> JsonArray:
        """``GET /v2/audits/sources``: the export readers the platform's scan has."""
        resp = self._request(
            "GET",
            f"{self.api_url}{v2('/audits/sources')}",
            raise_for=raise_for_audit,
            allow_redirects=ALLOW_REDIRECTS,
        )
        found = response_json_value(resp)
        if not isinstance(found, list):
            raise ResponseError(resp.status_code, "the audit sources were not a list")
        return found

    def upload_audit_scan(
        self,
        file_path: str | Path,
        *,
        name: str,
        source: str,
        consent_version: str,
        column_map: JsonObject | None = None,
        window_days: int | None = None,
    ) -> JsonObject:
        """Upload a trace export for the platform to scan: reserve, PUT to storage, complete.

        ``consent_version`` is the consent text the caller has agreed to, sent as given. Returns
        ``{"audit_id", "status": "scanning"}``; read the audit to follow the scan. An error after
        the reservation carries its ``audit_id`` (and says how to recover in a note).
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        data = FileSource(path.resolve())
        payload: JsonObject = {
            "name": name,
            "source": source,
            "consent_version": consent_version,
            "filename": path.name,
            "size_bytes": len(data),
        }
        if column_map is not None:
            payload["column_map"] = column_map
        if window_days is not None:
            payload["window_days"] = window_days
        reserved = self._audit_request("POST", v2("/audits/scans"), payload, idempotent=True)
        upload = reserved.get("upload")
        audit_id = reserved.get("audit_id")
        if not isinstance(upload, dict) or not isinstance(audit_id, str):
            raise ResponseError(201, "the scan reservation had no audit or upload")
        try:
            send(parse_ticket(upload), data, api_url=self.api_url, request_parts=no_parts)
            return self.complete_audit_scan(audit_id)
        except BaseException as exc:
            exc.add_note(
                f"audit {audit_id} was reserved for this scan: if the file was uploaded, call"
                f" complete_audit_scan('{audit_id}'); otherwise delete_audit('{audit_id}')"
            )
            if isinstance(exc, DagnamError):
                exc.audit_id = audit_id
            raise

    def complete_audit_scan(self, audit_id: str) -> JsonObject:
        """``POST /v2/audits/{id}/scan/complete``: say the export is uploaded. Safe to repeat."""
        return self._audit_request("POST", v2("/audits/{a}/scan/complete", a=audit_id))

    def claim_audit_resources(self, audit_id: str, entries: JsonArray) -> JsonObject:
        """``POST /v2/audits/{id}/claims``: ask the platform to take ids this caller created.

        ``entries`` are ``{"kind", "id"}`` (kinds ``dataset``, ``training_job``, ``deployment``,
        ``project``; at most 200). The answer is ``{"results": [{"kind", "id", "result",
        "code"}]}`` in request order, ``result`` being ``claimed`` (also for one already the
        audit's) or ``refused``.
        """
        return self._audit_request(
            "POST", v2("/audits/{a}/claims", a=audit_id), {"entries": entries}
        )

    def get_platform_build(self) -> JsonObject:
        """``GET /health/build``: the running build, with the contract version it installed.

        ``contracts`` is the platform's ``dagnam-contracts`` version; a platform
        that predates the key answers without it, and one that predates the
        route with a 404. ``dagnam audit run`` reads it before its first upload.
        """
        return self._audit_request("GET", BUILD_PATH)


__all__ = ["AUDITS_PATH", "BUILD_PATH", "AuditClientMixin"]
