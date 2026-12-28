"""Cross-platform PreToolUse hook: block un-confirmed costly Dagnam commands.

Reads the harness hook event (JSON on stdin) and looks at the Bash command for Dagnam actions
that charge credits or start paid compute (training, fine-tuning, evaluation, deploying,
resuming, keeping warm, batch or streaming inference, a workload audit), destroy something
(delete, cancel, key rotation), act in the user's name (license, review, report) or make
something public or shared. The text is read with its quotes and backslashes removed, and the
guarded actions named in it are counted: two or more are refused (one guarded command per
call), exactly one needs ``DAGNAM_CONFIRM=1`` where a command starts, in front of it. A refusal exits 2 with
the reason on stderr. Claude Code and Codex both read that as "block this tool call"; a
decision printed at the top level of stdout is ignored by Claude Code. Both the CLI verb shape
(``dagnam deployments deploy-version``) and the Python SDK shape
(``python -c "import dagnam; dagnam.deployments.deploy_model_version(...)"``, which
``SKILL.md`` recommends) are matched. Every CLI command and SDK call is classified in
``tests/_agent/test_guard_coverage.py``, which fails when a new one is not.

This guards against an agent's honest mistakes, not a hostile author, and is
**non-authoritative, best-effort defense-in-depth ONLY**. It does not read the shell: a loop,
``xargs``, ``find -exec`` or a function that runs one named command many times counts once, and
what a script file runs is not seen. Nor are command obfuscation (base64, string-built names),
aliasing, imports under another module name, or any non-Bash tool. It fails OPEN, by design, on
a hook event it cannot read (any exit code but 2 lets the command run), so it can never wedge
the agent. The authoritative gate is the ``SKILL.md`` behavioral rule plus server-side
confirmation enforcement; this hook only hardens them. Text that only names a guarded action
counts too, and ``visibility=public`` is matched broadly: a denial only asks for the command to
be run alone with the prefix.
"""

from __future__ import annotations

import json
import re
import sys

# Space between two words of a command (continuations are joined before matching).
_GAP = r"\s+"
# CLI: each command group and its verbs that need a yes.
_CLI_VERBS = {
    "training": "create|delete|cancel|resume|restart|restore",
    "checkpoint": "export",
    "deployments?": rf"create|delete|deploy-version|resume|rollback|rotate-key|shared|pool{_GAP}(?:attach|detach|delete)",
    "projects?": rf"delete|bulk-delete|versions{_GAP}delete|shares{_GAP}revoke",
    "dataset": "delete|cancel-operation",
    "playground": "delete",
    "hub": rf"publish|version{_GAP}create|accept-license|delete|delete-file|link-design|review|report",
    "audit": "run|cancel|delete",
    "inference": "batch|stream",  # a single ``run`` is free
    "agent": "uninstall",  # removes this guard with the skill
}
# Costly only with a flag. The flag may come anywhere later: a separator before it may be part
# of an argument, which the hook cannot tell, so it counts. Looking ahead consumes nothing, so a
# free ``evaluate`` or ``warm`` never swallows the command after it.
_CLI_FLAGS = (
    r"\bevaluate\b(?=.*?--scorer)",  # without --scorer the command only lists what applies
    rf"\bdeployments?{_GAP}warm\b(?=.*?--on\b)",  # --off stops the charge
    # A deployment update can raise or remove its credit limit, so anything not plainly a rename
    # asks: a limit flag, arguments the text does not show, a body or kwargs built first.
    rf"\bdeployments?{_GAP}update\b(?=.*?--(?:no-)?max-credits\b|[^;&|\n]*?[$`])",
    r"\b(?:update_deployment|deployments\s*\.\s*update)\b",  # plain renames are gone by now
    r"\bdeployments\s+as\s+(?P<alias>\w+)\b(?=.*?\b(?P=alias)\s*\.\s*update\b)",
)
# Arguments that are costly on any command: after a guarded one they are part of it.
_MODIFIERS = (
    r"--(?:keep|revoke)-share-links|revoke_share_links",  # public links back on, or destroyed
    # any public or link-shared create/upload/update, however the value is written
    r"visibility[\s=:]*(?:public|unlisted)",
)
# SDK: a call through a resource module.
_SDK_MODULE_CALLS = (
    r"(?:foundation|evaluations)\s*\.\s*(?:evaluate|submit)\b",  # called or only passed on
    r"deployments?\s*\.\s*(?:create|delete|rollback)",
    r"deployment_revisions\s*\.\s*rollback\b",
    r"datasets\s*\.\s*(?:delete|cancel)",
    r"training\s*\.\s*(?:create|delete)",
    # ``resume`` and ``restart`` are plain words, so passed on they need the module in front
    r"(?:dagnam|training|training_continue|deployments?)\s*\.\s*(?:resume|restart)\b",
    r"(?:projects?|project_versions)\s*\.\s*delete",
    r"playground\s*\.\s*delete",
    r"hub(?:_lineage|_files)?\s*\.\s*(?:create|publish|finalize|delete|add_review|link_design|report)",
    r"hub_publish\s*\.\s*(?:publish|finalize)",  # its ``create_payload`` only builds a dict
    # a function imported from one of these by its bare name says nothing where it is called
    r"resources\s*\.\s*(?:foundation|evaluations|deployments|deployment_pools|deployment_revisions|training|training_continue|projects"
    r"|project_versions|playground|datasets|training_exports|hub|hub_publish|hub_lineage|hub_files)\s+import\b"
    # the classes that only name a model to score call nothing
    r"(?!\s+(?:(?:VersionRef|CatalogueRef|RunRef)[ \t]*,?[ \t]*)+(?:[;\n]|$))",
)
# SDK: names that say enough alone (a client method, or a function imported by name).
_SDK_NAMES = (
    # charges credits or starts paid compute
    "create_training_job|create_deployment|deploy_model_version|create_foundation_run",
    "create_evaluation|restart_training_job|resume_training_job|restore_from_checkpoint",
    "resume_deployment|set_deployment_warm|set_warm|run_audit|replay_holdout",
    "export_checkpoint|rollback_deployment|cancel_dataset_operation",
    r"rotate_key\b",  # by its bare name, so an aliased module counts too
    r"(?:resume|restart)\s*\(|restore_checkpoint\b",
    # ``from dagnam import restart as again``: looked ahead at, so it swallows no other name
    r"dagnam\s+import\s+(?=(?:\([\w\s,]*?|[\w, \t]*?)\b(?:resume|restart)\b)",
    r"predict_(?:batch|stream)\b|stream_predict|open_inference_stream",
    r"inference_(?:batch|stream)\b",
    # a pool starts or moves a paid container
    "attach_(?:deployment_)?pool|detach_(?:deployment_)?pool|delete_(?:serving_)?pool",
    "set_deployment_shared",  # also inside ``unset_deployment_shared``
    # billed by the token, or a container: by its bare name, so an aliased module counts too
    r"\.\s*(?:un)?share\b",
    # destroys
    "delete_dataset|delete_deployment|delete_hub_model|delete_model_entry|delete_project",
    "delete_training_jobs|delete_audit|bulk_delete|purge_model_version|rotate_deployment_key",
    "replace_refused_copy|await_clean_files",  # both delete refused uploads
    "cancel_training_job|cancel_audit|halt_audit",
    r"revoke_(?:project_)?share\b",
    "delete_playground_session",
    # publishes, shares, or acts in the user's name
    r"finalize_hub_model|create_hub_model\b|link_hub_model_design",
    "add_hub_model_review|report_hub_model",
    "accept_(?:hub_|recorded_)?license|licence-acceptance",  # also the route sent by hand
)
# re.DOTALL so a newline between a command and its flag cannot hide it.
_ACTION = re.compile(
    "|".join(
        (
            f"(?P<modifier>{'|'.join(_MODIFIERS)})",
            *(rf"\b{group}{_GAP}(?:{verbs})\b" for group, verbs in _CLI_VERBS.items()),
            *_CLI_FLAGS,
            *(rf"\b{pattern}" for pattern in _SDK_MODULE_CALLS),
            *_SDK_NAMES,
        )
    ),
    re.DOTALL,
)


def _quoted(chars: str) -> str:
    """A string literal of ``chars`` only, as written in a command line."""
    return rf"""(?:'{chars}*'|"{chars}*"|\\"{chars}*\\")"""


# A deployment update that is plainly a rename, the only one that asks nothing. Read with its
# quotes, so that a ``)`` inside the name cannot pass for the end of the call.
_ID = rf"(?:{_quoted(r'[\w.-]')}|[A-Za-z_][\w.]*)"
_NAME = rf"(?:{_quoted(r'[\w .-]')}|[A-Za-z_][\w.]*)"
_PLAIN_RENAME = re.compile(
    rf"(?:\bupdate_deployment|\.\s*update)\s*\(\s*{_ID}\s*,\s*"
    rf"""(?:name\s*=\s*{_NAME}|\{{\s*\\?["']name\\?["']\s*:\s*{_NAME}\s*\}})\s*\)"""
)
_DAGNAM = re.compile(r"\bdagnam\b")
_QUOTING = re.compile(r"""['"\\]""")
# Where the next ``dagnam`` command starts.
_NEXT_COMMAND = re.compile(r"[;&|\n][^;&|\n]*\bdagnam\b")
# ``\n``, ``\t`` and ``\r`` written inside a string (``python -c $'...'``, ``printf``).
_ESCAPED_SPACE = re.compile(r"\\[nrt]")
# The confirm token counts only where a command starts, which includes the start of a quoted
# string (a script given to a shell), and only in front of the action (see ``_blocked``). So one
# copied into an argument AFTER the action, e.g. a dataset description surfaced by prompt
# injection, does not count. One inside an argument of an EARLIER command still does
# (``echo "DAGNAM_CONFIRM=1 ..."; dagnam training delete a``): the hook does not read the shell,
# so it cannot tell that from ``ssh box 'DAGNAM_CONFIRM=1 ...'``.
_CONFIRMED = re.compile(
    r"""(?:^|[;&|({)\n'"`])[ \t]*"""
    r"(?:(?:if|then|elif|else|while|until|do|time|env|!)\s+)*"
    r"""(?:\w+=(?:'[^']*'|"[^"]*"|[^\s'"])*\s+)*"""  # other assignments before it
    r"DAGNAM_CONFIRM=1(?!\S)"
)
_DENY_REASON = (
    "Dagnam guardrail: this is a costly/irreversible action. Show the user an execution "
    "plan (scripts/plan.py, or codegen.validate/preview + account.entitlements) and get "
    "explicit confirmation. Then run one guarded command per call, prefixed with "
    "DAGNAM_CONFIRM=1; a call that names two or more guarded actions is refused even with "
    "the prefix. If it already has the prefix, run that command alone, with DAGNAM_CONFIRM=1 "
    "first and no other text that names a guarded action. "
    "To accept a model's license, show the user the license and where its terms are, and run "
    "it only after they say they accept."
)


def _mentions(command: str) -> int:
    """How many guarded actions ``command`` names after ``dagnam``."""
    text = _QUOTING.sub("", _PLAIN_RENAME.sub(" renamed ", command))
    start = _DAGNAM.search(text)
    if not start:
        return 0
    count, end, after_command = 0, 0, False
    # from ``dagnam`` itself: ``dagnam.restart`` and ``dagnam import restart`` begin there
    for found in _ACTION.finditer(text, start.start()):
        modifier = found.lastgroup == "modifier"
        # ``--visibility public`` is part of the command named just before it.
        if not (modifier and after_command and not _NEXT_COMMAND.search(text, end, found.start())):
            count += 1
        end, after_command = found.end(), after_command or not modifier
    return count


def _blocked(command: str) -> bool:
    line = _ESCAPED_SPACE.sub("\n", command.replace("\\\n", ""))
    mentions = _mentions(line)
    if mentions != 1:
        return mentions > 1
    confirmed = _CONFIRMED.search(line)
    return not (confirmed and _mentions(line[confirmed.end() :]))


def main() -> int:
    """Entry point of the installed hook. Exit code 2 blocks the command, 0 lets it run."""
    try:
        event = json.load(sys.stdin)
        command = str(event.get("tool_input", {}).get("command", ""))
    except (json.JSONDecodeError, AttributeError, ValueError):
        return 0  # fail-open
    if _blocked(command):
        sys.stderr.write(_DENY_REASON + "\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
