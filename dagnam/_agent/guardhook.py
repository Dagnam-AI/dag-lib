"""Cross-platform PreToolUse hook: block un-confirmed costly Dagnam commands.

Reads the harness hook event (JSON on stdin) and, if the Bash command runs a Dagnam
action that charges credits or starts paid compute (training, fine-tuning,
evaluation, deploying, resuming, keeping warm, batch or streaming inference, a workload
audit), destroys something (delete, cancel, key rotation), acts in the user's name (license,
review, report) or makes something public or shared, WITHOUT an explicit
``DAGNAM_CONFIRM=1`` prefix of its own, exits 2 with the reason on stderr. A line is split
into the simple commands a shell would run, so one confirmation never covers a second guarded
command; a line that cannot be split is refused. Claude Code and Codex both
read that as "block this tool call"; a decision printed at the top level of stdout is ignored
by Claude Code. Both the CLI verb shape
(``dagnam deployments deploy-version``) and the Python SDK shape
(``python -c "import dagnam; dagnam.deployments.deploy_model_version(...)"``, which
``SKILL.md`` recommends) are matched. Every CLI command and SDK call is classified
in ``tests/_agent/test_guard_coverage.py``, which fails when a new one is not.

This hook is **non-authoritative, best-effort defense-in-depth ONLY.** It has known
blind spots -- command obfuscation (base64/eval, string-built attribute names),
aliasing, imports under a different module name, any non-Bash tool the agent might use, and
everything one confirmed program or loop goes on to do -- and it fails OPEN, by design, on a
hook event it cannot read (any exit code but 2 lets the command run), so it can never wedge the
agent. The authoritative gate is the ``SKILL.md`` behavioral rule plus server-side confirmation
enforcement; this hook only hardens them. The ``visibility=public`` heuristic is
deliberately broad and will occasionally deny a benign public create/upload -- an
accepted false positive, since a denial only asks the operator to re-run with a
``DAGNAM_CONFIRM=1`` prefix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
_ACTIONS = "|".join(
    (
        *(rf"\b{group}{_GAP}(?:{verbs})\b" for group, verbs in _CLI_VERBS.items()),
        *_CLI_FLAGS,
        *(rf"\b{pattern}" for pattern in _SDK_MODULE_CALLS),
        *_SDK_NAMES,
    )
)
_ACTION = re.compile(_ACTIONS, re.DOTALL)
_COSTLY = re.compile(rf"\bdagnam\b.*(?:{_ACTIONS})", re.DOTALL)
# The confirm token counts only as an assignment leading the command it confirms. Matching it
# ANYWHERE let a hostile string echoed into an argument -- e.g. a dataset description
# "... DAGNAM_CONFIRM=1" surfaced via prompt injection -- silently satisfy the gate.
_CONFIRMED = re.compile(
    r"\s*(?:(?:if|then|elif|else|while|until|do|time|env|!|\{)\s+)*"
    r"""(?:\w+=(?:'[^']*'|"[^"]*"|[^\s'"])*\s+)*"""  # other assignments before it
    r"DAGNAM_CONFIRM=1(?!\S)"
)
# Programs that run a string as shell commands.
_SHELL = re.compile(r"(?<![\w.-])(?:(?:ba|z|da|k|fi)?sh|eval|ssh|su|watch)(?![\w.-])")
_HEREDOC = re.compile(
    r"""<<(-?)[ \t]*((?=[A-Za-z_'"\\])(?:\\.|'[^']*'|"[^"]*"|[^\s;&|<>()'"\\])+)"""
)
_DENY_REASON = (
    "Dagnam guardrail: this is a costly/irreversible action. Show the user an execution "
    "plan (scripts/plan.py, or codegen.validate/preview + account.entitlements) and get "
    "explicit confirmation, then re-run the command prefixed with DAGNAM_CONFIRM=1. "
    "Every such command on a line needs that prefix directly in front of it. "
    "To accept a model's license, show the user the license and where its terms are, and run "
    "it only after they say they accept."
)


@dataclass
class _Command:
    """One simple command, as a shell would run it."""

    text: list[str] = field(default_factory=list)  # as written, substitutions taken out
    bare: list[str] = field(default_factory=list)  # its unquoted characters
    strings: list[str] = field(default_factory=list)  # quoted words and here-documents
    expands: bool = False  # a here-document of its own runs substitutions


def _heredoc_bodies(
    line: str, start: int, pending: list[tuple[_Command, re.Match[str]]]
) -> int | None:
    """Give each waiting here-document its body; return where the commands go on."""
    for command, opened in pending:
        tabs, word = opened.groups()
        delimiter = re.sub(r"""['"\\]""", "", word)
        body: list[str] = []
        while True:
            if start >= len(line):
                return None  # never closed
            end = line.find("\n", start)
            end = len(line) if end < 0 else end
            text, start = line[start:end], end + 1
            if (text.lstrip("\t") if tabs else text) == delimiter:
                break
            body.append(text)
        joined = "\n".join(body)
        command.text.append("\n" + joined)
        command.strings.append(joined)
        command.expands |= delimiter == word and ("$(" in joined or "`" in joined)
    pending.clear()
    return start


def _split(line: str) -> list[_Command] | None:
    """The simple commands on ``line``, or None when it cannot be read."""
    current = _Command()
    commands = [current]
    # closer, then the enclosing command, quote and quoted string
    stack: list[tuple[str, _Command, str, list[str]]] = []
    pending: list[tuple[_Command, re.Match[str]]] = []
    quote, quoted = "", list[str]()
    word_start = True  # where ``#`` starts a comment
    braces = 0  # open ``${``, where it does not
    i = 0
    while i < len(line):
        char, two = line[i], line[i : i + 2]
        at_word_start, word_start = word_start, False
        if char == "\\" and quote != "'" and i + 1 < len(line):
            following = line[i + 1]
            if following == "\n":
                word_start = at_word_start
            else:
                current.text.append(two)
                if quote == "$'" and following == "n":
                    quoted.append("\n")
                elif quote:
                    quoted.append(following if following in "\"'\\$`" else two)
            i += 2
            continue
        if quote in ("'", "$'"):
            current.text.append(char)
            if char == "'":
                current.strings.append("".join(quoted))
                quote = ""
            else:
                quoted.append(char)
        elif stack and char == stack[-1][0] and not quote:
            _, current, quote, quoted = stack.pop()
        elif two == "$(" or char == "`" or (char == "(" and not quote):
            current.text.append("$()")  # stands for what runs inside
            stack.append(("`" if char == "`" else ")", current, quote, quoted))
            current, quote, quoted, word_start = _Command(), "", [], True
            commands.append(current)
            i += len(two) if two == "$(" else 1
            continue
        elif quote:
            current.text.append(char)
            if char == '"':
                current.strings.append("".join(quoted))
                quote = ""
            else:
                quoted.append(char)
        elif char in "'\"" or two == "$'":
            quote, quoted = (two if two == "$'" else char), []
            current.text.append(quote)
            i += len(quote)
            continue
        elif char == "#" and at_word_start and not braces:
            end = line.find("\n", i)
            i, word_start = len(line) if end < 0 else end, True
            continue
        elif two == "<<":
            opened = _HEREDOC.match(line, i)
            if opened and not line.startswith("<<<", i):
                pending.append((current, opened))
                end = opened.end()
            else:
                end = i + (3 if line.startswith("<<<", i) else 2)
            current.text.append(line[i:end])
            i = end
            continue
        elif (
            char in ";&|\n)"
            and not (  # not the ``&`` or ``|`` of a redirection
                (char == "&" and (line[i - 1 : i] in ("<", ">") or line[i + 1 : i + 2] == ">"))
                or (char == "|" and line[i - 1 : i] == ">")
            )
        ):
            current, word_start = _Command(), True
            commands.append(current)
            if char == "\n" and pending:
                resume = _heredoc_bodies(line, i + 1, pending)
                if resume is None:
                    return None
                i = resume
                continue
        else:
            braces += 1 if two == "${" else -1 if char == "}" and braces else 0
            current.text.append(char)
            current.bare.append(char)
            word_start = char in " \t<>"
        i += 1
    return None if quote or stack or pending else commands


def _uncovered(script: str) -> int:
    """How many guarded commands in ``script`` lack a confirmation of their own."""
    commands = _split(script)
    if commands is None:
        return 2 if _ACTION.search(script) else 0  # more than one prefix could cover
    shell = any(_SHELL.search("".join(command.bare)) for command in commands)
    total = 0
    for command in commands:
        text = "".join(command.text)
        inner = sum(map(_uncovered, command.strings)) if shell or command.expands else 0
        guarded = max(inner, 1 if _ACTION.search(text.replace("\\\n", "")) else 0)
        total += max(guarded - (1 if _CONFIRMED.match(text) else 0), 0)
    return total


def _blocked(command: str) -> bool:
    return bool(_COSTLY.search(command.replace("\\\n", "")) and _uncovered(command))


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
