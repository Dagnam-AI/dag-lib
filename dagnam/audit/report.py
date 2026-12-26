"""The audit report: ``audit-report.json`` (the contract) and ``audit-report.md`` (a view of it).

:func:`build_audit_report` is the scan report plus, per audited workload, the
candidates the run produced, the frontier's winner and the switch values. The
verdict a customer reads -- REPLACE, NOT YET, KEEP -- is a view over
``verdict.status`` and ``winner`` that the markdown renders from the JSON,
never a second computation. A candidate that stopped carries its whole
recorded reason (``error``), not only the code its ``status`` is: the reason
is what names the cause and what to do about it. The derived blocks
themselves -- the winner, the switch, the snippet -- come from
``dagnam_contracts.audit.report``, so the platform renders the same report
from the same candidates: a candidate flagged ``unreliable`` never wins, and
each is held to the floor its agreement records. A workload's
``verdict.savings_usd_month`` counts a REPLACE only, never below zero. A
deployment key never appears: the switch names a ``key_ref``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

from dagnam_contracts.audit.report import (
    DEFAULT_BASE_URL,
    REPORT_SCHEMA,
    render_switch_snippet,
    switch_block,
    winner_of,
)

from dagnam.audit.candidates import CANDIDATES, CandidateKind, CandidateSpec
from dagnam.audit.cleanup import DEPLOY_DELETED, DEPLOY_PAUSED
from dagnam.audit.economics import customer_verdict
from dagnam.audit.orchestrate import FLOOR_BY_STRUCTURE
from dagnam.audit.prices import PriceTable
from dagnam.audit.publish_body import number, student_cost
from dagnam.audit.readers.messages import TOOL_CALL_NOTE
from dagnam.audit.state import AuditState, StepState
from dagnam.audit.steps import error_code
from dagnam.audit.steps_serve import DEPLOY_RUNNING
from dagnam.audit.structure import StructureClass
from dagnam.audit.thresholds import (
    DAYS_PER_MONTH,
    FLOOR_JSON,
    FLOOR_LABEL,
    MAINTENANCE_USD_MONTH,
    MIN_HOLDOUT,
    MIN_TRACES_PER_WORKLOAD,
    RATIO_CANDIDATE,
    RATIO_NOT_WORTH_IT,
)
from dagnam.audit.workspace import write_atomic

SCHEMA = REPORT_SCHEMA
"""The ``schema`` value of ``audit-report.json``."""
UNTESTED = "untested"
TOOL_CALL = "tool_call"
"""A scan entry's ``response_mode`` when the workload answers with tool calls."""
UNRELIABLE = "unreliable"
"""The error code of a replay where more than 10% of calls failed: shown, never a winner."""


def _hosted_floor(entry: Mapping[str, Any], table: PriceTable) -> tuple[str | None, float | None]:
    """The cheaper hosted variant of the workload's one model and its monthly cost."""
    models = entry.get("models") or []
    row = table.row(str(models[0])) if len(models) == 1 else None
    variant = row.cheaper_variant if row is not None else None
    if variant is None:
        return None, None
    tokens = entry["tokens"]
    window_cost = table.cost(variant, int(tokens["prompt"]), int(tokens["completion"]))
    if window_cost is None:
        return variant, None
    window_days = entry["calls"] / entry["calls_per_day"]
    return variant, window_cost * DAYS_PER_MONTH / window_days


def candidate_status(spec: CandidateSpec, step: StepState) -> str:
    """One word for where a candidate got to: its error code, else its furthest step."""
    if spec.recipe_key is None:
        return UNTESTED
    code = error_code(step)
    if code is not None:
        return code
    if step.scored:
        return "scored"
    if step.deploy_status is not None:
        # `running`, `paused` and `deleted` are where a deployment *is*; every
        # other value is a revision still on its way up. A paused endpoint
        # reported as `deploying` reads as "any moment now" for one
        # deliberately stopped.
        settled = {DEPLOY_RUNNING, DEPLOY_PAUSED, DEPLOY_DELETED}
        return step.deploy_status if step.deploy_status in settled else "deploying"
    if step.run_status is not None:
        return step.run_status
    return "uploaded" if step.dataset_id is not None else "pending"


def _candidate(
    spec: CandidateSpec, step: StepState, entry: Mapping[str, Any], table: PriceTable
) -> dict[str, Any]:
    if spec.serving_rate_key is None:  # the hosted floor: priced from the table, never run
        base, cost = _hosted_floor(entry, table)
    else:
        base, cost = step.base, student_cost(spec.serving_rate_key, entry)
    latency = step.latency or {}
    return {
        "kind": spec.kind.value,
        "base": base,
        "run_id": step.run_id,
        "model_version_id": step.model_version_id,
        "deployment_id": step.deployment_id,
        "agreement": step.agreement,
        "latency_ms": {
            "p50": latency.get("p50"),
            "p95": latency.get("p95"),
            "source": "measured" if step.latency else "untested",
        },
        "serving_cost_usd_month": {"value": cost, "basis": "estimated"},
        "training_cost_credits": step.training_cost_credits,
        "replay_cost_credits": step.replay_cost_credits,
        "status": candidate_status(spec, step),
        # The whole recorded reason behind an error status: the code says that a
        # candidate stopped, this says why and what to do. `None` when it did not.
        "error": step.error,
        # The account-side row this candidate was published to (`None` for a
        # `--local-only` run): `winner_of` passes it through, which is what
        # lets the audit page link a winner to the candidate the run published.
        "candidate_id": step.published_candidate_id,
        # What `winner_of` skips -- more than 10% of the replay failed.
        "unreliable": error_code(step) == UNRELIABLE,
    }


def _winner(candidates: list[dict[str, Any]], default_floor: float) -> dict[str, Any] | None:
    """The contract's ``winner`` block over this workload's candidate dicts."""
    return winner_of(candidates, floor=default_floor)


def _savings(entry: Mapping[str, Any], winner: Mapping[str, Any] | None) -> float:
    """What replacing the workload saves a month: a REPLACE only, and never below zero.

    Spend, less the winner's serving, less maintenance. A KEEP that still has a
    winner (too few samples, say) and a workload with no winner save nothing,
    and one that would cost more to replace does not net off another's saving.
    """
    if winner is None or customer_verdict(entry["verdict"]["status"], winner=True) != "REPLACE":
        return 0.0
    spend = number(entry.get("cost_usd_month")) or 0.0
    return max(0.0, spend - winner["cost_usd_month"] - MAINTENANCE_USD_MONTH)


def build_audit_report(
    state: AuditState,
    scan: Mapping[str, Any],
    *,
    price_table: PriceTable,
    base_url: str = DEFAULT_BASE_URL,
) -> dict[str, Any]:
    """The ``audit-report.json`` object: ``scan`` plus candidates, winner and switch per workload."""
    workloads: list[dict[str, Any]] = []
    for entry in scan["workloads"]:
        steps = state.workloads.get(str(entry["id"]))
        if steps is None:
            workloads.append(
                {
                    **entry,
                    "verdict": {**entry["verdict"], "savings_usd_month": 0.0},
                    "candidates": [],
                    "winner": None,
                    "switch": None,
                }
            )
            continue
        cls = StructureClass(str(entry["structure_class"]))
        candidates = [
            _candidate(spec, steps.get(spec.kind, StepState()), entry, price_table)
            for spec in CANDIDATES[cls]
        ]
        winner = _winner(candidates, FLOOR_BY_STRUCTURE[cls])
        key_ref = None if winner is None else steps[CandidateKind(winner["kind"])].key_ref
        switch = switch_block(winner, key_ref, base_url=base_url)
        workloads.append(
            {
                **entry,
                "verdict": {**entry["verdict"], "savings_usd_month": _savings(entry, winner)},
                "candidates": candidates,
                "winner": winner,
                "switch": switch,
            }
        )
    return {
        **scan,
        "schema": SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "scan_generated_at": scan["generated_at"],
        "project_id": state.project_id,
        "halted": state.halted,
        "workloads": workloads,
    }


def write_audit_report(report: Mapping[str, Any], out_dir: Path) -> None:
    """Write ``audit-report.json`` and ``audit-report.md`` (rendered from the JSON) into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    write_atomic(out_dir / "audit-report.json", text)
    write_atomic(out_dir / "audit-report.md", render_markdown(json.loads(text)))


def _usd(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.2f}"


def _label(w: Mapping[str, Any]) -> str:
    return customer_verdict(w["verdict"]["status"], winner=w["winner"] is not None)


def _keep_row(w: Mapping[str, Any]) -> str:
    verdict = w["verdict"]
    ratio = "-" if verdict["ratio"] is None else f"{verdict['ratio']:.1f}x"
    return (
        f"| {w['id']} | {w['structure_class']} | {w['calls_per_day']:,.1f}"
        f" | {_usd(w['cost_usd_month'])} | {ratio} | {verdict['status']}: {verdict['reason']} |"
    )


def _agreement(c: Mapping[str, Any]) -> str:
    a = c["agreement"]
    if a is None:
        return "-"
    return f"{a['value']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] n={a['n']}"


def _candidate_row(c: Mapping[str, Any], winner: Mapping[str, Any] | None) -> str:
    lat = c["latency_ms"]
    p95 = "-" if lat["p95"] is None else f"{lat['p95']:.0f} ({lat['source']})"
    train, replay = c["training_cost_credits"], c["replay_cost_credits"]
    credits = "-" if train is None and replay is None else f"{(train or 0.0) + (replay or 0.0):g}"
    cost = c["serving_cost_usd_month"]
    priced = "-" if cost["value"] is None else f"{cost['value']:.2f} ({cost['basis']})"
    mark = " (winner)" if winner is not None and winner["kind"] == c["kind"] else ""
    return (
        f"| {c['kind']}{mark} | {c['base'] or '-'} | {_agreement(c)} | {p95} | {priced}"
        f" | {credits} | {c['status']} |"
    )


_CANDIDATE_HEAD = (
    "| candidate | base | agreement [ci95] | p95 ms | serving $/month"
    " | credits (train + replay) | status |",
    "|---|---|---|---|---|---|---|",
)


def _candidate_section(w: Mapping[str, Any]) -> list[str]:
    lines = [f"### {w['id']} - {_label(w)}", "", f"- {w['verdict']['reason']}"]
    if w["dataset"] is not None:
        d = w["dataset"]
        lines.append(
            f"- dataset: {d['rows']} rows, {d['redactions']} redactions,"
            f" {d['dedup_removed']} duplicates removed, {d['truncated']} truncated;"
            f" split {d['split']}"
        )
    lines += ["", *_CANDIDATE_HEAD, *(_candidate_row(c, w["winner"]) for c in w["candidates"]), ""]
    stopped = [f"- {c['kind']}: {c['error']}" for c in w["candidates"] if c.get("error")]
    if stopped:
        # The table's status column holds the code; this is the sentence behind it.
        lines += [*stopped, ""]
    if w["winner"] is None:
        lines += [no_winner_reason(w), ""]
    return lines


def no_winner_reason(w: Mapping[str, Any]) -> str:
    """Why a workload has no winner, in one sentence: nothing measured yet, or nothing cleared.

    A candidate that failed to deploy, or is still training, measured nothing,
    so it did not "miss the floor"; and one that did clear it is named when its
    replay was unreliable, since that is why it earned no switch.
    """
    tried = [c for c in w["candidates"] if c["status"] != UNTESTED]
    measured = [c for c in tried if c["agreement"] is not None]
    if not measured:
        states = ", ".join(f"{c['kind']}: {c['status']}" for c in tried)
        return f"No candidate was measured in this audit ({states})."
    return "No candidate cleared the floor in this audit; retested on the next one." + "".join(
        f" {c['kind']} is unreliable: more than 10% of its replay calls failed."
        for c in measured
        if c["unreliable"]
    )


def _artifacts(w: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for c in w["candidates"]:
        if c["run_id"] is None and c["model_version_id"] is None:
            continue
        lines.append(
            f"- {w['id']}/{c['kind']}: run {c['run_id'] or '-'}, model version"
            f" {c['model_version_id'] or '-'}, deployment {c['deployment_id'] or '-'}"
        )
        if c["model_version_id"] is not None:
            lines.append(f"  - export: `dagnam models download {c['model_version_id']} <artifact>`")
    return lines


def render_markdown(js: Mapping[str, Any]) -> str:
    """Render ``audit-report.md`` from the ``audit-report.json`` object; KEEP rows come first."""
    keep = [w for w in js["workloads"] if _label(w) == "KEEP"]
    audited = [w for w in js["workloads"] if w not in keep]
    lines = [
        "# Workload audit",
        "",
        f"- generated: {js['generated_at']} (scan {js['scan_generated_at']})",
        f"- source: {js['source']}",
        f"- price table: {js['price_table_version']}",
        f"- project: {js['project_id'] or '-'}",
    ]
    if js["halted"] is not None:
        lines.append(f"- halted: {js['halted']}")
    lines += ["", "## Not worth replacing", ""]
    lines += [
        "| workload | class | calls/day | $/month | ratio | why |",
        "|---|---|---|---|---|---|",
    ]
    lines += [*(_keep_row(w) for w in keep), "", "## Candidates", ""]
    for w in audited:
        lines += _candidate_section(w)
    lines += ["## Switch", ""]
    for w in audited:
        if w["switch"] is not None:
            snippet = render_switch_snippet(
                w["switch"]["model"],
                w["switch"]["key_ref"] or "-",
                base_url=w["switch"]["base_url"],
            )
            lines += [f"### {w['id']}", "", "```python", snippet, "```", ""]
            if w.get("response_mode") == TOOL_CALL:
                lines += [TOOL_CALL_NOTE, ""]
    lines += ["## Artifacts", ""]
    for w in audited:
        lines += _artifacts(w)
    lines += ["- datasets: `dagnam dataset download <dataset id>`", ""]
    window = js["window"]
    counts = ", ".join(f"{k}: {v}" for k, v in js["pii"]["counts"].items()) or "none found"
    lines += [
        "## Method",
        "",
        f"- window: {window['start']} to {window['end']} ({window['days']:g} days)",
        f"- thresholds: ratio < {RATIO_NOT_WORTH_IT:g}x is not worth it, >= {RATIO_CANDIDATE:g}x is"
        f" a candidate; maintenance ${MAINTENANCE_USD_MONTH:g}/month; floors"
        f" {FLOOR_LABEL} (labels) / {FLOOR_JSON} (JSON) on the agreement lower bound;"
        f" at least {MIN_TRACES_PER_WORKLOAD:,} traces and {MIN_HOLDOUT} holdout rows",
        f"- PII scanned for: {', '.join(js['pii']['pass_list'])}; found: {counts}",
        "- serving costs are estimated from the platform's rate card; latency is measured"
        " through each candidate's endpoint; the hosted floor is untested",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "DEFAULT_BASE_URL",
    "SCHEMA",
    "build_audit_report",
    "candidate_status",
    "no_winner_reason",
    "render_markdown",
    "render_switch_snippet",
    "write_audit_report",
]
