"""An in-memory platform the orchestration tests drive instead of the network.

``FakePlatform`` implements exactly :class:`dagnam.audit.steps.PlatformClient`
with a scripted state machine (upload -> ids; run polls -> completed;
revision polls -> active) and a ``call_log`` of every method name, so a test
can assert a second run made zero platform calls. The chat endpoint is a
``requests_mock`` route served by :func:`serve_chat`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any

from tests.audit._platform_cancel import cancel_walk, endpoint_status

from dagnam._core.exceptions import APIError, DeploymentStateError
from dagnam._types import JsonArray, JsonObject, JsonValue
from dagnam.audit.steps import PlatformClient


class PublishLeak(BaseException):
    """An audit route reached under ``--local-only``.

    A ``BaseException`` on purpose: the publisher swallows every ``Exception``
    so that a publish failure can never end a run, which would swallow this
    tripwire too and let a leak pass as a green test.
    """


BASES: list[JsonObject] = [
    {"id": "bert-big", "family": "bert", "parameter_count": 340_000_000, "gated": False},
    {
        "id": "bert-small",
        "display_name": "BERT small",
        "family": "bert",
        "parameter_count": 110_000_000,
    },
    {"id": "bert-gated", "family": "bert", "parameter_count": 10, "gated": True},
    {"id": "bert-unsized", "family": "bert", "parameter_count": None},
    {"id": "qwen-7b", "family": "qwen2", "parameter_count": 7_000_000_000},
    {"id": "qwen-05b", "family": "qwen2", "parameter_count": 500_000_000},
    {"id": "llama-1b", "family": "llama", "parameter_count": 1_000_000_000},
]


class FakePlatform:
    """The scripted platform; every knob is a plain attribute a test sets before running."""

    api_url = "https://x"

    def __init__(self) -> None:
        self.call_log: list[str] = []
        self.resume_creates = False
        """Set by the run, as the real client's is."""
        self.contracts: JsonValue = version("dagnam-contracts")
        """What ``/health/build`` reports as ``contracts``; a string, or a non-string the platform got wrong.

        The installed distribution's, so the platform is never "too old" by default; a test of
        the old-platform refusal sets an explicit older version."""
        self.build_error: BaseException | None = None
        self.project_nonces: list[str | None] = []
        self.audit_nonces: list[str | None] = []
        self.dataset_rows: dict[str, tuple[str, str]] = {}
        """Dataset id -> (name, description) it was uploaded with, for ``list_datasets`` to search."""
        self.dataset_tags: dict[str, str | None] = {}
        """Dataset id -> the audit id a claim tagged it with."""
        self.owner_id = "owner-1"
        """The account the audit and every upload belong to."""
        self.omit_provenance = False
        """The platform's rows and projects carry no ``owner_id``."""
        self.other_datasets: list[JsonObject] = []
        """Rows the listing always holds beside this run's: another audit's, another account's public."""
        self.dataset_sizes: dict[str, int] = {}
        self.claims: list[tuple[str, list[JsonObject]]] = []
        """``(audit_id, entries)`` per ``claim_audit_resources``."""
        self.claim_answer: JsonObject | None = None
        """What a claim answers; ``None`` claims every entry."""
        self.lost_uploads = 0
        """How many uploads commit on the platform and then fail on the client (a lost answer)."""
        """The nonce each ``create_project`` was asked under, in order."""
        self.submits = 0
        self.submitted: list[JsonObject] = []
        self.credits_estimate_max: int | None = 100
        self.credit_balance = 1000
        self.replay_charge = 4
        """Credits the balance drops between the two reads that bracket one replay."""
        self.credit_errors: list[BaseException | None] = []
        """Per-read overrides: the i-th balance read raises ``credit_errors[i]`` when set."""
        self.balance_reads = 0
        self.submit_errors: list[BaseException] = []
        self.run_polls = 2
        self.run_final_status = "completed"
        self.run_error: str | None = None
        self.run_extra: JsonObject = {}
        self.pushes_version = True
        self.version_polls = 1
        self.split_result: JsonObject | None = None
        self.pii_counts: dict[str, JsonObject] = {}
        """Residual server findings keyed by dataset id (``"ds-1"``); absent means clean."""
        self.pii_pass_list: list[str] = [
            "PII_EMAIL",
            "PII_PHONE",
            "PII_PAYMENT_CARD",
            "PII_NATIONAL_ID",
        ]
        self.bases: JsonArray = list(BASES)
        self.deployment_key: str | None = "dk-secret"
        self.revision_polls = 2
        self.revision_final = "active"
        self.uploads: dict[str, str] = {}
        self.analysis: JsonObject = {"analysis_status": "completed", "analysis_error": None}
        """The dataset row's processing state, as ``get_dataset`` reports it."""
        self.deployments: list[JsonObject] = []
        self.paused: list[str] = []
        self.made: set[str] = set()
        self.deleted: list[str] = []
        self.cancelled_jobs: list[str] = []
        self.kept: set[str] = set()
        self.audit_jobs: list[str] = []
        self.audits: list[dict[str, Any]] = []
        """``create_audit`` payloads, in order."""
        self.candidates: list[tuple[str, dict[str, Any]]] = []
        """``(audit_id, payload)`` per ``create_audit_candidate``."""
        self.patches: list[tuple[str, dict[str, Any]]] = []
        """``(candidate_id, payload)`` per ``patch_audit_candidate``."""
        self.halts: list[tuple[str, str]] = []
        self.resumes: list[tuple[str, bool]] = []
        """(route, ``resume`` flag) per audit create / candidate / patch, in order."""
        self.audit_halted = False
        """The account shows the audit halted (a website cancel, or a halt a run published).

        A ``resume: false`` publish is then a 409, and ``get_audit`` says ``halted``.
        """
        self.audit_deleted = False
        """The audit was deleted in the account: every audit route answers the uniform 404."""
        self.resume_route = True
        """The platform has ``POST /audits/{id}/resume``; ``False`` is an older one (404)."""
        self.publish_errors: dict[str, list[BaseException]] = {}
        """Per method name: the exception the next call raises, popped in order."""
        self.forbid_publishing = False
        """``--local-only``: any audit route is a test failure, not a recorded call."""
        self.forbidden_attempts: list[str] = []
        """Audit routes reached while ``forbid_publishing``; a leak, recorded before it raises."""
        self._polls: Counter[str] = Counter()
        self._ids: Counter[str] = Counter()

    def _log(self, name: str) -> None:
        self.call_log.append(name)

    def _next(self, prefix: str) -> str:
        self._ids[prefix] += 1
        return f"{prefix}-{self._ids[prefix]}"

    def grant_credits(self, credits: int) -> None:
        """The owner tops the account up: every balance read from now on is ``credits`` higher."""
        self.credit_balance += credits

    def get_credit_balance(self) -> int:
        """The metered balance: it drops by ``replay_charge`` on every second read."""
        self._log("get_credit_balance")
        self.balance_reads += 1
        error = (
            self.credit_errors[self.balance_reads - 1]
            if self.balance_reads <= len(self.credit_errors)
            else None
        )
        if error is not None:
            raise error
        return self.credit_balance - self.replay_charge * (self.balance_reads // 2)

    # -- projects / datasets ------------------------------------------------

    def get_platform_build(self) -> JsonObject:
        self._log("get_platform_build")
        if self.build_error is not None:
            raise self.build_error
        return {"contracts": self.contracts}

    def list_datasets(self, *, search: str | None = None, cursor: str | None = None) -> JsonObject:
        self._log("list_datasets")
        own: list[JsonValue] = [
            {
                "id": dataset_id,
                "name": name,
                "description": description,
                "size_bytes": self.dataset_sizes.get(dataset_id, 0),
                "num_samples": 0,
                **({} if self.omit_provenance else {"owner_id": self.owner_id}),
            }
            for dataset_id, (name, description) in reversed(self.dataset_rows.items())
            if search is None or search in description
        ]
        return {"items": [*own, *self.other_datasets], "next_cursor": None}

    def get_project(self, project_id: str) -> JsonObject:
        self._log("get_project")
        owner: JsonObject = {} if self.omit_provenance else {"owner_id": self.owner_id}
        return {"id": project_id, **owner}

    def create_project(self, payload: JsonObject, *, resume_nonce: str | None = None) -> JsonObject:
        self._log("create_project")
        self.project_nonces.append(resume_nonce)
        return {"id": self._next("proj"), "title": payload["title"]}

    def upload_dataset(
        self,
        file_path: str | Path,
        name: str,
        dataset_type: str,
        format: str,
        description: str | None = None,
        visibility: str = "private",
        license: str | None = None,
        progress_cb: object = None,
    ) -> JsonObject:
        self._log("upload_dataset")
        first = json.loads(Path(file_path).read_text(encoding="utf-8").splitlines()[0])
        dataset_id = self._next("ds")
        self.uploads[dataset_id] = "labeled-example" if "label" in first else "chat-messages"
        self.dataset_rows[dataset_id] = (name, description or "")
        self.dataset_sizes[dataset_id] = Path(file_path).stat().st_size
        if self.lost_uploads:
            self.lost_uploads -= 1
            raise APIError(0, "Request timed out")  # committed, and the answer never arrived
        return {"id": dataset_id, "name": name, "format": format, "dataset_type": dataset_type}

    def get_dataset(self, dataset_id: str) -> JsonObject:
        self._log("get_dataset")
        return {"id": dataset_id, **self.analysis}

    def list_dataset_versions(self, dataset_id: str) -> JsonObject:
        self._log("list_dataset_versions")
        self._polls[dataset_id] += 1
        if self._polls[dataset_id] < self.version_polls:
            return {"items": [{"id": f"{dataset_id}-v1", "version_number": 1}]}
        return {
            "items": [
                {
                    "id": f"{dataset_id}-v0",
                    "version_number": 0,
                    "num_samples": 1,
                    "data_format": "x",
                },
                {
                    "id": f"{dataset_id}-v1",
                    "version_number": 1,
                    "num_samples": 20,
                    "data_format": self.uploads[dataset_id],
                },
            ]
        }

    def create_explicit_splits(
        self, dataset_id: str, version_id: str, memberships: Mapping[str, Sequence[int]]
    ) -> JsonObject:
        self._log("create_explicit_splits")
        self.memberships = {name: list(rows) for name, rows in memberships.items()}
        return {"id": self._next(f"split:{dataset_id}"), "status": "queued"}

    def scan_pii(
        self, dataset_id: str, version_id: str, policy: Mapping[str, str] | None = None
    ) -> JsonObject:
        self._log("scan_pii")
        self.pii_version = version_id
        return {"id": self._next(f"pii:{dataset_id}"), "status": "queued"}

    def get_dataset_operation(self, dataset_id: str, operation_id: str) -> JsonObject:
        self._log("get_dataset_operation")
        self._polls[operation_id] += 1
        if self._polls[operation_id] < 2:
            return {"id": operation_id, "status": "running"}
        if operation_id.startswith("split:"):
            done: JsonObject = self.split_result or {
                "status": "succeeded",
                "derived_version_id": f"{dataset_id}-v2",
                "result": {"splits": {n: len(r) for n, r in self.memberships.items()}},
            }
            return {"id": operation_id, **done}
        return {
            "id": operation_id,
            "status": "succeeded",
            "result": {
                "counts_by_code": dict(self.pii_counts.get(dataset_id, {})),
                "pass_list": list(self.pii_pass_list),
            },
        }

    # -- foundation runs ------------------------------------------------------

    def list_foundation_catalog(
        self, *, cursor: str | None = None, limit: int | None = None
    ) -> JsonObject:
        self._log("list_foundation_catalog")
        return {"items": list(self.bases), "next_cursor": None}

    def create_foundation_run(self, payload: JsonObject) -> JsonObject:
        self._log("create_foundation_run")
        if self.submit_errors:
            raise self.submit_errors.pop(0)
        self.submits += 1
        self.submitted.append(payload)
        run_id = self._next("run")
        if "audit_id" in payload:
            self.audit_jobs.append(run_id.replace("run", "job"))
        return {
            "run_id": run_id,
            "training_job_id": run_id.replace("run", "job"),
            "status": "queued",
            "credits_estimate_max": self.credits_estimate_max,
        }

    def get_foundation_run(self, run_id: str) -> JsonObject:
        """The run read: a completed run names the version it pushed, unless it pushed none."""
        self._log("get_foundation_run")
        self._polls[run_id] += 1
        if self._polls[run_id] <= self.run_polls:
            return {"run_id": run_id, "status": "running"}
        return {
            "run_id": run_id,
            "status": self.run_final_status,
            "error_message": self.run_error,
            "created_at": "2026-09-06T10:00:00Z",
            "credits_estimate_max": self.credits_estimate_max,
            **({"model_version_id": "mv-pushed"} if self.pushes_version else {}),
            **self.run_extra,
        }

    # -- deployments ------------------------------------------------------------

    def deploy_model_version(
        self,
        model_version_id: str,
        *,
        name: str,
        project_id: str,
        idempotency_key: str | None = None,
    ) -> JsonObject:
        self._log("deploy_model_version")
        self.deployments.append(
            {
                "model_version_id": model_version_id,
                "name": name,
                "project_id": project_id,
                "key": idempotency_key,
            }
        )
        record: JsonObject = {"id": self._next("dep"), "status": "deploying"}
        self.made.add(str(record["id"]))
        if self.deployment_key is not None:
            record["api_key"] = self.deployment_key
        return record

    def get_deployment_revisions(
        self, deployment_id: str, *, limit: int | None = None, cursor: str | None = None
    ) -> JsonObject:
        self._log("get_deployment_revisions")
        self._polls[f"rev:{deployment_id}"] += 1
        if self._polls[f"rev:{deployment_id}"] < self.revision_polls:
            return {"items": [{"id": "rev-1", "status": "deploying", "is_active": False}]}
        if self.revision_final == "active":
            return {"items": [{"id": "rev-1", "status": "active", "is_active": True}]}
        if self.revision_final == "failed":
            return {"items": [{"id": "rev-1", "status": "failed", "failure_reason": "no gpu"}]}
        return {"items": [{"id": "rev-1", "status": "deploying", "is_active": False}]}

    def rolled_out(self, deployment_id: str) -> bool:
        return self._polls[f"rev:{deployment_id}"] >= self.revision_polls

    def status(self, deployment_id: str) -> str:
        return endpoint_status(self, deployment_id)

    def get_deployment(self, deployment_id: str) -> JsonObject:
        self._log("get_deployment")
        return {"id": deployment_id, "status": self.status(deployment_id)}

    def delete_deployment(self, deployment_id: str) -> None:
        self._log("delete_deployment")
        self.deleted.append(deployment_id)

    def rotate_deployment_key(self, deployment_id: str) -> JsonObject:
        self._log("rotate_deployment_key")
        return {"api_key": "dk-rotated"}

    def cancel_training_job(self, job_id: str) -> JsonObject:
        self._log("cancel_training_job")
        self.cancelled_jobs.append(job_id)
        return {"id": job_id, "status": "cancelling"}

    def pause_deployment(self, deployment_id: str) -> JsonObject:
        self._log("pause_deployment")
        if self.status(deployment_id) != "running":
            raise DeploymentStateError("the deployment is not running")
        self.paused.append(deployment_id)
        return {"id": deployment_id, "status": "paused"}

    # -- publishing the audit ----------------------------------------------------

    def _publish(self, name: str) -> None:
        """Log one audit route, refusing it outright under ``forbid_publishing``.

        The attempt is recorded BEFORE it raises, so a test can see a leak the
        publisher caught and discarded rather than only one that escaped.
        """
        if self.forbid_publishing:
            self.forbidden_attempts.append(name)
            raise PublishLeak(f"{name} must not be called")
        self._log(name)
        errors = self.publish_errors.get(name)
        if errors:
            raise errors.pop(0)

    def _resume(self, name: str, payload: JsonObject) -> None:
        """Every publish says whether it resumes; only a resuming one gets past a halt."""
        self._gone()
        resume = bool(payload.pop("resume"))
        self.resumes.append((name, resume))
        if self.audit_halted and not resume:
            raise APIError(409, "The audit is halted.", code="audit_halted")
        self.audit_halted = False

    def _gone(self) -> None:
        if self.audit_deleted:
            raise APIError(404, "Audit not found")

    def get_audit(self, audit_id: str) -> JsonObject:
        self._publish("get_audit")
        self._gone()
        owner: JsonObject = {} if self.omit_provenance else {"owner_id": self.owner_id}
        halted: JsonObject = {"status": "running"}
        if self.audit_halted:
            halted = {
                "status": "halted",
                "halted_reason": (self.halts or [("", "cancelled")])[-1][1],
            }
        return {"id": audit_id, **halted, **owner}

    def cancel_audit(self, audit_id: str) -> JsonObject:
        self._publish("cancel_audit")
        self._gone()
        self.audit_halted = True
        return cancel_walk(self)

    def get_audit_receipt(self, audit_id: str) -> JsonObject:
        raise APIError(404, "no receipt yet")

    def resume_audit(self, audit_id: str) -> JsonObject:
        """Un-halt the audit; an older platform has no such route."""
        self._publish("resume_audit")
        if not self.resume_route:
            raise APIError(404, "Not Found")
        self._gone()
        self.audit_halted = False
        return {"id": audit_id, "status": "running"}

    def create_audit(self, payload: JsonObject, *, resume_nonce: str | None = None) -> JsonObject:
        self._publish("create_audit")
        self.audit_nonces.append(resume_nonce)
        self._resume("create_audit", payload)
        self.audits.append(payload)
        return {"id": self._next("audit")}

    def create_audit_candidate(self, audit_id: str, payload: JsonObject) -> JsonObject:
        self._publish("create_audit_candidate")
        self._resume("create_audit_candidate", payload)
        self.candidates.append((audit_id, payload))
        return {"id": self._next("cand")}

    def patch_audit_candidate(
        self, audit_id: str, candidate_id: str, payload: JsonObject
    ) -> JsonObject:
        self._publish("patch_audit_candidate")
        self._resume("patch_audit_candidate", payload)
        self.patches.append((candidate_id, payload))
        return {"id": candidate_id, "status": payload["status"]}

    def halt_audit(self, audit_id: str, reason: str) -> JsonObject:
        self._publish("halt_audit")
        self._gone()
        self.halts.append((audit_id, reason))
        self.audit_halted = True
        return {"id": audit_id, "status": "halted", "halted_reason": reason}

    def claim_audit_resources(self, audit_id: str, entries: JsonArray) -> JsonObject:
        self._publish("claim_audit_resources")
        rows = [entry for entry in entries if isinstance(entry, dict)]
        self.claims.append((audit_id, rows))
        if self.claim_answer is None:
            self.dataset_tags.update(
                {str(r["id"]): audit_id for r in rows if r["kind"] == "dataset"}
            )
        if self.claim_answer is not None:
            return dict(self.claim_answer)
        return {"results": [{**row, "result": "claimed", "code": "claimed"} for row in rows]}


def as_client(platform: FakePlatform) -> PlatformClient:
    """The fake, typed as the protocol the orchestrator takes (a static conformance check)."""
    return platform
