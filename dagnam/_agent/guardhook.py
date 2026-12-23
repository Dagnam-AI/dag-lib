"""Cross-platform PreToolUse hook: block un-confirmed costly Dagnam commands.

Reads the harness hook event (JSON on stdin) and, if the Bash command runs a Dagnam
action that charges credits or starts paid compute (training, fine-tuning,
evaluation, deploying, resuming, keeping warm, batch or streaming inference, a workload
audit), destroys something (delete, cancel, key rotation), acts in the user's name (license,
review, report) or makes something public or shared, WITHOUT an explicit
``DAGNAM_CONFIRM=1`` prefix, exits 2 with the reason on stderr. Claude Code and Codex both
read that as "block this tool call"; a decision printed at the top level of stdout is ignored
by Claude Code. Both the CLI verb shape
(``dagnam deployments deploy-version``) and the Python SDK shape
(``python -c "import dagnam; dagnam.deployments.deploy_model_version(...)"``, which
``SKILL.md`` recommends) are matched. Every CLI command and SDK call is classified
in ``tests/_agent/test_guard_coverage.py``, which fails when a new one is not.

This hook is **non-authoritative, best-effort defense-in-depth ONLY.** It has known
blind spots -- command obfuscation (base64/eval, string-built attribute names),
aliasing, imports under a different module name, and any non-Bash tool the agent
might use -- and it fails OPEN, by design, on a hook event it cannot read (any exit code but
2 lets the command run), so it can never wedge the agent. The
authoritative gate is the ``SKILL.md`` behavioral rule plus server-side confirmation
enforcement; this hook only hardens them. The ``visibility=public`` heuristic is
deliberately broad and will occasionally deny a benign public create/upload -- an
accepted false positive, since a denial only asks the operator to re-run with a
``DAGNAM_CONFIRM=1`` prefix.
"""

from __future__ import annotations

import json
import re
import sys

# A space, or a line continuation, between two words of a command.
_GAP = r"[\s\\]+"
# CLI: each command group and its verbs that need a yes.
_CLI_VERBS = {
    "training": "create|delete|cancel|resume|restart|restore",
    "deployments?": "create|delete|deploy-version|resume",
    "projects?": rf"delete|bulk-delete|versions{_GAP}delete",
    "dataset": "delete",
    "hub": rf"publish|version{_GAP}create|accept-license|delete|delete-file|link-design|review|report",
    "audit": "run|cancel|delete",
    "inference": "batch|stream",  # a single ``run`` is free
    "agent": "uninstall",  # removes this guard with the skill
}
_CLI_FLAGS = (
    r"\bevaluate\b.*--scorer",  # without --scorer the command only lists what applies
    rf"\bdeployments?{_GAP}warm\b.*--on\b",  # --off stops the charge
    r"--(?:keep|revoke)-share-links",  # turns public links back on, or destroys them
)
# SDK: a call through a resource module.
_SDK_MODULE_CALLS = (
    r"foundation\s*\.\s*(?:evaluate|submit)\s*\(",
    r"deployments?\s*\.\s*(?:create|delete)",
    r"training\s*\.\s*(?:create|delete)",
    r"projects?\s*\.\s*delete",
    r"hub\s*\.\s*(?:create|publish|finalize|delete|add_review|link_design|report)",
)
# SDK: names that say enough alone (a client method, or a function imported by name).
_SDK_NAMES = (
    # charges credits or starts paid compute
    "create_training_job|create_deployment|deploy_model_version|create_foundation_run",
    "create_evaluation|restart_training_job|resume_training_job|restore_from_checkpoint",
    "resume_deployment|set_deployment_warm|set_warm|run_audit|replay_holdout",
    r"(?:resume|restart|restore_checkpoint)\s*\(",
    r"predict_(?:batch|stream)\s*\(|stream_predict|open_inference_stream",
    r"inference_(?:batch|stream)\s*\(",
    # destroys
    "delete_dataset|delete_deployment|delete_hub_model|delete_model_entry|delete_project",
    "delete_training_jobs|delete_audit|bulk_delete|purge_model_version|rotate_deployment_key",
    "cancel_training_job|cancel_audit|halt_audit",
    # publishes, shares, or acts in the user's name
    r"finalize_hub_model|create_hub_model\b|link_hub_model_design|revoke_share_links",
    "add_hub_model_review|report_hub_model",
    "accept_(?:hub_|recorded_)?license|licence-acceptance",  # also the route sent by hand
    # any public or link-shared create/upload/update, however the value is written
    r"visibility[\s\\=:'\"]*(?:public|unlisted)",
)
# re.DOTALL so a newline between ``dagnam`` (or the platform's route) and the action cannot
# hide it from the deny check.
_COSTLY = re.compile(
    r"(?:\bdagnam\b.*(?:"
    + "|".join(
        (
            *(rf"\b{group}{_GAP}(?:{verbs})\b" for group, verbs in _CLI_VERBS.items()),
            *_CLI_FLAGS,
            *(rf"\b{pattern}" for pattern in _SDK_MODULE_CALLS),
            *_SDK_NAMES,
        )
    )
    + "))",
    re.DOTALL,
)
# Anchor the confirm token to a command-leading env assignment (start of line,
# or the first token after a shell separator). Matching it ANYWHERE let a
# hostile string echoed into an argument -- e.g. a dataset description
# "... DAGNAM_CONFIRM=1" surfaced via prompt injection -- silently satisfy the
# gate. It must be a real prefix the operator typed, not incidental text.
_CONFIRMED = re.compile(r"(?:^|[;&|\n]\s*)DAGNAM_CONFIRM=1\b")
_DENY_REASON = (
    "Dagnam guardrail: this is a costly/irreversible action. Show the user an execution "
    "plan (scripts/plan.py, or codegen.validate/preview + account.entitlements) and get "
    "explicit confirmation, then re-run the command prefixed with DAGNAM_CONFIRM=1. "
    "To accept a model's license, show the user the license and where its terms are, and run "
    "it only after they say they accept."
)


def main() -> int:
    """Entry point of the installed hook. Exit code 2 blocks the command, 0 lets it run."""
    try:
        event = json.load(sys.stdin)
        command = str(event.get("tool_input", {}).get("command", "")).replace("\\\n", "")
    except (json.JSONDecodeError, AttributeError, ValueError):
        return 0  # fail-open
    if _COSTLY.search(command) and not _CONFIRMED.search(command):
        sys.stderr.write(_DENY_REASON + "\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
