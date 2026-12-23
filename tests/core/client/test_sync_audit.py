"""Wire-level coverage for the sync workload-audit publish client mixin."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.client.audit import WALK_TIMEOUT
from dagnam._core.client.base import DEFAULT_TIMEOUT
from dagnam._core.exceptions import (
    APIError,
    AuthError,
    DagnamError,
    EndpointsServingError,
    TeardownInProgressError,
)
from dagnam._types import JsonArray, JsonObject

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
AUDITS = f"{API}/v2/audits"
PROBLEM = {"Content-Type": "application/problem+json"}
RECEIPT = {"schema": "dagnam.audit.deleted/1", "deleted_at": "2026-09-07T10:00:00Z", "entries": []}


def test_create_audit(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(AUDITS, json={"id": "a1"}, status_code=201)
    assert client.create_audit({"project_id": "p1"}) == {"id": "a1"}
    assert rmock.last_request.json() == {"project_id": "p1"}


def test_create_audit_candidate(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{AUDITS}/a1/candidates", json={"id": "c1"}, status_code=201)
    assert client.create_audit_candidate("a1", {"kind": "head_tune"}) == {"id": "c1"}
    assert rmock.last_request.json() == {"kind": "head_tune"}


def test_patch_audit_candidate(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.patch(f"{AUDITS}/a1/candidates/c1", json={"id": "c1", "status": "scored"})
    body: JsonObject = {"step": "replay_and_score", "status": "scored"}
    assert client.patch_audit_candidate("a1", "c1", body)["status"] == "scored"
    assert rmock.last_request.json() == body


def test_halt_audit(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{AUDITS}/a1/halt", json={"id": "a1", "status": "halted"})
    assert client.halt_audit("a1", "budget")["status"] == "halted"
    assert rmock.last_request.json() == {"reason": "budget"}


def test_claim_audit_resources_posts_the_ids_and_returns_the_answer(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    answer = {"entries": [{"kind": "dataset", "id": "ds-1", "status": "claimed"}]}
    rmock.post(f"{AUDITS}/a1/claims", json=answer)
    entries: list[JsonObject] = [{"kind": "dataset", "id": "ds-1"}]
    assert client.claim_audit_resources("a1", [*entries]) == answer
    assert rmock.last_request.json() == {"entries": entries}


def test_a_409_saying_a_teardown_is_running_is_typed_with_its_retry_after(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.delete(
        f"{AUDITS}/a1",
        json={"code": "teardown_in_progress", "detail": "another walk"},
        status_code=409,
        headers={**PROBLEM, "Retry-After": "7"},
    )
    with pytest.raises(TeardownInProgressError) as exc:
        client.delete_audit("a1")
    assert exc.value.retry_after_header == "7"
    assert "another walk" in str(exc.value)


@pytest.mark.parametrize("code", ["audit_halted", "invalid_transition"])
def test_a_refused_publish_stays_an_api_error_with_its_code(
    client: DagnamClient, rmock: RequestsMocker, code: str
) -> None:
    rmock.patch(
        f"{AUDITS}/a1/candidates/c1",
        json={"code": code, "detail": "no"},
        status_code=409,
        headers=PROBLEM,
    )
    with pytest.raises(APIError) as exc:
        client.patch_audit_candidate("a1", "c1", {})
    assert (exc.value.status_code, exc.value.code) == (409, code)


@pytest.mark.parametrize(
    "code",
    [
        "scan_already_running",
        "scan_queue_full",
        "scan_unavailable",
        "scan_audit_limit",
        "scan_not_resumable",
    ],
)
def test_a_scan_refusal_carries_the_platforms_code_and_detail(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, code: str
) -> None:
    client._sleep = lambda _s: None
    export = tmp_path / "export.jsonl"
    export.write_text("{}\n", encoding="utf-8")
    status = 503 if code in {"scan_queue_full", "scan_unavailable"} else 409
    rmock.post(
        f"{AUDITS}/scans",
        json={"code": code, "title": "why not", "detail": "why not"},
        status_code=status,
        headers=PROBLEM,
    )
    with pytest.raises(APIError) as exc:
        client.upload_audit_scan(export, name="n", source="jsonl", consent_version="1")
    assert exc.value.code == code
    assert "why not" in exc.value.message


def test_scan_upload_is_three_calls(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path
) -> None:
    export = tmp_path / "export.jsonl"
    export.write_text("{}\n", encoding="utf-8")
    storage = "https://storage.test/put"
    rmock.post(
        f"{AUDITS}/scans",
        status_code=201,
        json={
            "audit_id": "a1",
            "status": "scanning",
            "upload": {
                "upload": {"id": "u1"},
                "put": {"method": "PUT", "url": storage, "headers": {}},
            },
        },
    )
    rmock.put(storage)
    rmock.post(f"{AUDITS}/a1/scan/complete", status_code=202, json={"audit_id": "a1"})

    client.upload_audit_scan(export, name="n", source="jsonl", consent_version="1")

    assert [r.method for r in rmock.request_history] == ["POST", "PUT", "POST"]
    first = rmock.request_history[0]
    assert first.json()["size_bytes"] == 3
    assert first.headers["Idempotency-Key"]


def test_report_and_keep_candidate(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{AUDITS}/a1/report", json={"report": 1})
    rmock.post(f"{AUDITS}/a1/candidates/c1/keep", json={"id": "c1"})
    rmock.get(f"{AUDITS}/sources", json=[{"key": "jsonl"}])
    rmock.get(f"{AUDITS}/a1/receipt", json=RECEIPT)
    assert client.get_audit_report("a1") == {"report": 1}
    assert client.keep_audit_candidate("a1", "c1") == {"id": "c1"}
    assert client.list_audit_sources() == [{"key": "jsonl"}]
    assert client.get_audit_receipt("a1") == RECEIPT


SERVING_SENTENCE = (
    "Nothing was deleted: this audit still has 2 serving endpoints: tickets-ft-small "
    "(3f2a0c1e-0000-4000-8000-000000000001), tickets-ft-base (9b1c0c1e-0000-4000-8000-000000000002). "
    "Deleting the audit would delete them, and any app calling them would start getting errors. "
    "Stop them first with `dagnam audit cancel <audit-dir>`, or Pause on each one's page under "
    "Deployments in the Studio, then delete again. "
    "To delete them anyway, send include_endpoints=true "
    "(`dagnam audit delete <audit-dir> --include-endpoints`, dagnam 0.18.0 or later). "
    "An endpoint that is resuming cannot be paused until it is running; "
    "wait for it to finish, then stop it. "
    "If it is stuck deploying, delete that endpoint from its own page under Deployments, "
    "then delete the audit again."
)
SERVING_ENDPOINTS: JsonArray = [
    {
        "id": "3f2a0c1e-0000-4000-8000-000000000001",
        "name": "tickets-ft-small",
        "status": "running",
        "last_request_at": "2026-10-07T14:03:11Z",
    },
    {
        "id": "9b1c0c1e-0000-4000-8000-000000000002",
        "name": "tickets-ft-base",
        "status": "deploying",
        "last_request_at": None,
    },
]
SERVING_BODY: JsonObject = {
    "code": "endpoints_serving",
    "detail": SERVING_SENTENCE,
    "endpoints": SERVING_ENDPOINTS,
}


def test_a_409_saying_endpoints_are_serving_is_typed_with_the_endpoints_it_names(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.delete(f"{AUDITS}/a1", json=SERVING_BODY, status_code=409, headers=PROBLEM)
    with pytest.raises(EndpointsServingError) as exc:
        client.delete_audit("a1")
    assert exc.value.status_code == 409
    assert exc.value.message == SERVING_SENTENCE
    assert exc.value.endpoints == SERVING_ENDPOINTS
    assert len(rmock.request_history) == 1  # a refusal is never retried


def test_an_endpoints_list_that_is_not_a_list_of_objects_is_read_as_far_as_it_goes(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    body: JsonObject = {"code": "endpoints_serving", "detail": "x", "endpoints": "none"}
    rmock.delete(f"{AUDITS}/a1", json=body, status_code=409, headers=PROBLEM)
    with pytest.raises(EndpointsServingError) as exc:
        client.delete_audit("a1")
    assert exc.value.endpoints == []


def test_include_endpoints_is_sent_as_a_query_parameter_only_when_asked_for(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.delete(f"{AUDITS}/a1", json=RECEIPT)
    client.delete_audit("a1")
    assert rmock.last_request.qs == {}
    client.delete_audit("a1", include_endpoints=True)
    assert rmock.last_request.qs == {"include_endpoints": ["true"]}
    client.delete_audit("a1", include_endpoints=False)
    assert rmock.last_request.qs == {}


def test_cancel_and_delete_audit_return_the_receipt(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{AUDITS}/a1/cancel", json=RECEIPT)
    rmock.delete(f"{AUDITS}/a1", json=RECEIPT)
    assert client.cancel_audit("a1") == RECEIPT
    assert client.delete_audit("a1") == RECEIPT


def test_an_id_with_a_slash_cannot_escape_its_path(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{AUDITS}/a%2F..%2Fx/halt", json={"id": "a1"})
    client.halt_audit("a/../x", "error")
    assert rmock.last_request.path.lower() == "/v2/audits/a%2f..%2fx/halt"


def test_a_key_without_the_write_scope_is_a_uniform_404(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(AUDITS, status_code=404, json={"detail": "Audit not found"})
    with pytest.raises(APIError) as exc:
        client.create_audit({})
    assert exc.value.status_code == 404


def test_an_expired_key_is_an_auth_error(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(f"{AUDITS}/a1", status_code=401, json={"detail": "nope"})
    with pytest.raises(AuthError):
        client.delete_audit("a1")


def test_create_audit_retries_a_blip_into_the_same_idempotency_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    """A read timeout after the server created the audit must not open a second one."""
    client._sleep = lambda _s: None
    rmock.post(
        AUDITS, [{"status_code": 503, "json": {}}, {"json": {"id": "a1"}, "status_code": 201}]
    )
    assert client.create_audit({"project_id": "p1"}) == {"id": "a1"}
    keys = [r.headers.get("Idempotency-Key") for r in rmock.request_history]
    assert len(keys) == 2
    assert keys[0] is not None
    assert keys[0] == keys[1]


def test_the_other_audit_routes_carry_no_idempotency_key(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{AUDITS}/a1/candidates", json={"id": "c1"}, status_code=201)
    client.create_audit_candidate("a1", {"kind": "head_tune"})
    assert "Idempotency-Key" not in rmock.last_request.headers


def test_resume_and_read_an_audit(client: DagnamClient, rmock: RequestsMocker) -> None:
    """A run un-halts its audit once, up front; a read settles what a uniform 404 meant."""
    rmock.post(f"{AUDITS}/a1/resume", json={"id": "a1", "status": "running"})
    rmock.get(f"{AUDITS}/a1", json={"id": "a1", "status": "halted"})
    assert client.resume_audit("a1")["status"] == "running"
    assert client.get_audit("a1")["status"] == "halted"


def test_get_platform_build_reads_the_unversioned_health_route(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    """The route sits on the API base, beside the versioned ones, and is read as it arrives."""
    rmock.get(f"{API}/health/build", json={"revision": "abc", "version": "1", "contracts": "0.4.0"})
    assert client.get_platform_build() == {"revision": "abc", "version": "1", "contracts": "0.4.0"}
    assert rmock.last_request.path == "/health/build"


def test_get_platform_build_on_a_platform_without_the_route_is_a_404(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{API}/health/build", status_code=404, json={"detail": "Not Found"})
    with pytest.raises(APIError) as exc:
        client.get_platform_build()
    assert exc.value.status_code == 404


@pytest.mark.parametrize(
    ("call", "method", "path"),
    [
        (lambda c: c.cancel_audit("a1"), "post", "/v2/audits/a1/cancel"),
        (lambda c: c.delete_audit("a1"), "delete", "/v2/audits/a1"),
    ],
)
def test_the_accounts_walk_is_sent_once_with_a_long_read_timeout(
    client: DagnamClient,
    rmock: RequestsMocker,
    call: Callable[[DagnamClient], JsonObject],
    method: str,
    path: str,
) -> None:
    """The walk is one synchronous request over every artifact: it is not retried into a second.

    A retry of a DELETE that timed out would start a second walk while the first may still be
    running; a failure is the caller's to handle, and asking again is what finishes it.
    """
    getattr(rmock, method)(f"{API}{path}", status_code=503, json={"detail": "down"})

    with pytest.raises(APIError) as exc:
        call(client)

    assert exc.value.status_code == 503
    assert rmock.call_count == 1
    assert rmock.last_request.timeout == WALK_TIMEOUT
    assert WALK_TIMEOUT[1] >= 120  # the walk can outlast an ordinary request's 30 seconds


def test_the_other_audit_routes_keep_the_ordinary_timeout_and_retries(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{AUDITS}/a1", [{"status_code": 503}, {"json": {"id": "a1"}}])
    assert client.get_audit("a1") == {"id": "a1"}
    assert rmock.call_count == 2
    assert rmock.last_request.timeout == DEFAULT_TIMEOUT


def test_create_audit_with_a_nonce_replays_for_that_nonce_and_is_read_back(
    rmock: RequestsMocker,
) -> None:
    """The body of an audit is keyed with the directory's nonce, and a replay is read back."""
    created: JsonObject = {"id": "a1"}
    seen: list[str | None] = []

    def create(request: Any, context: Any) -> JsonObject:
        key = request.headers.get("Idempotency-Key")
        if key in seen:
            context.headers["Idempotency-Replayed"] = "true"
        seen.append(key)
        return created

    rmock.post(AUDITS, json=create)
    rmock.get(f"{AUDITS}/a1", json={"id": "a1", "status": "running"})
    first, second = DagnamClient(API, "k"), DagnamClient(API, "k")
    first.resume_creates = second.resume_creates = True

    first.create_audit({"project_id": "p1"}, resume_nonce="nonce-a")
    again = second.create_audit({"project_id": "p1"}, resume_nonce="nonce-a")
    other = second.create_audit({"project_id": "p1"}, resume_nonce="nonce-b")

    assert again == other == created
    assert seen[0] == seen[1] != seen[2]  # the same nonce is the same key, another nonce is not
    assert [r.path for r in rmock.request_history if r.method == "GET"] == ["/v2/audits/a1"]


def test_a_long_refusal_sentence_is_not_cut_at_the_generic_error_cap(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.delete(
        f"{AUDITS}/a1",
        json={"code": "endpoints_serving", "detail": "y" * 20000},
        status_code=409,
        headers=PROBLEM,
    )
    with pytest.raises(EndpointsServingError) as huge:
        client.delete_audit("a1")
    assert len(huge.value.message) == 8192


@pytest.mark.parametrize("failing", ["put", "complete"])
def test_a_failed_scan_upload_names_the_reserved_audit(
    client: DagnamClient, rmock: RequestsMocker, tmp_path: Path, failing: str
) -> None:
    export = tmp_path / "export.jsonl"
    export.write_text("{}\n", encoding="utf-8")
    storage = "https://storage.test/put"
    upload = {"upload": {"id": "u1"}, "put": {"method": "PUT", "url": storage, "headers": {}}}
    rmock.post(f"{AUDITS}/scans", status_code=201, json={"audit_id": "a1", "upload": upload})
    rmock.put(storage, status_code=403 if failing == "put" else 200)
    rmock.post(f"{AUDITS}/a1/scan/complete", status_code=503, json={"code": "scan_queue_full"})

    with pytest.raises(DagnamError) as exc:
        client.upload_audit_scan(export, name="n", source="jsonl", consent_version="1")

    assert exc.value.audit_id == "a1"
    assert "complete_audit_scan('a1')" in exc.value.__notes__[0]
