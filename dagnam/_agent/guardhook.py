"""Cross-platform PreToolUse hook: block un-confirmed costly Dagnam commands.

Reads the harness hook event (JSON on stdin) and, if the Bash command runs a Dagnam
action that charges credits or starts paid compute (training, fine-tuning,
evaluation, deploying, resuming, keeping warm, batch or streaming inference, a workload
audit), destroys something (delete, cancel, key rotation), acts in the user's name (license,
review, report) or makes something public or shared, WITHOUT an explicit
``DAGNAM_CONFIRM=1`` prefix of its own, exits 2 with the reason on stderr. A line is split
into the simple commands a shell would run, so that one confirmation is meant to cover one
guarded command; a guarded line that cannot be read, or that has no confirmation anywhere, is
refused. Claude Code and Codex both read that as "block this tool call"; a decision printed at the top level of stdout is ignored
by Claude Code. Both the CLI verb shape
(``dagnam deployments deploy-version``) and the Python SDK shape
(``python -c "import dagnam; dagnam.deployments.deploy_model_version(...)"``, which
``SKILL.md`` recommends) are matched. Every CLI command and SDK call is classified
in ``tests/_agent/test_guard_coverage.py``, which fails when a new one is not.

This hook is **non-authoritative, best-effort defense-in-depth ONLY.** It has known
blind spots -- command obfuscation (base64/eval, string-built attribute names),
aliasing, imports under a different module name, any non-Bash tool the agent might use, a shell
the hook does not recognise by name (``"bash" -c``, ``$SHELL``, ``trap``), and everything one
confirmed program, loop or function goes on to do -- and it fails OPEN, by design, on a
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
from typing import NamedTuple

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
    r"\s*(?:[\w-]+\s*\(\)\s*(?=\{))?"  # the start of a one-line function
    r"(?:(?:if|then|elif|else|while|until|do|time|env|!|\{)\s+)*"
    r"""(?:\w+=(?:'[^']*'|"[^"]*"|[^\s'"])*\s+)*"""  # other assignments before it
    r"DAGNAM_CONFIRM=1(?!\S)"
)
# Programs that run a string as shell commands.
_SHELL = re.compile(r"(?<![\w.-])(?:(?:ba|z|da|k|fi)?sh|eval|ssh|su|watch)(?![\w.-])")
_CASE = re.compile(r"(?<![\w.-])case(?![\w.-])")
_HEREDOC = re.compile(
    r"""<<(-?)[ \t]*((?=[A-Za-z_'"\\])(?:\\.|'[^']*'|"[^"]*"|[^\s;&|<>()'"\\])+)"""
)
_QUOTED_WORD = re.compile(r"""'([^']*)'|"([^"]*)"|\\(.)""")
_HIDES_NOTHING = re.compile(r"""['"#<]""")  # what an expanding here-document does not honour
_MAX_DEPTH = 8  # strings inside strings; deeper is not read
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
    around: list[str] = field(default_factory=list)  # ``text`` without what is quoted
    strings: list[str] = field(default_factory=list)  # quoted words and here-documents
    expanding: list[str] = field(default_factory=list)  # here-documents that run substitutions
    substituted: bool = False  # runs inside ``$(...)`` or backticks
    piped: bool = False  # reads the command before it
    escaped_separator: bool = False


@dataclass
class _Open:
    """What a ``$(``, ``(``, backtick or ``${`` interrupted."""

    closer: str
    command: _Command
    quote: str
    quoted: list[str]
    start: int
    literal_single: bool = False  # ``'`` is an ordinary character in ``"${...}"``


def _heredoc_bodies(
    line: str, start: int, pending: list[tuple[_Command, re.Match[str]]]
) -> int | None:
    """Give each waiting here-document its body; return where the commands go on."""
    for command, opened in pending:
        tabs, word = opened.groups()
        delimiter = _QUOTED_WORD.sub(lambda quoted: "".join(quoted.groups("")), word)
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
        if delimiter == word and ("$(" in joined or "`" in joined):
            command.expanding.append(joined)
    pending.clear()
    return start


def _split(line: str) -> list[_Command] | None:
    """The simple commands on ``line``, or None when it cannot be read for certain."""
    current = _Command()
    commands = [current]
    stack: list[_Open] = []
    pending: list[tuple[_Command, re.Match[str]]] = []
    quote, quoted = "", list[str]()
    word_start = True  # where ``#`` starts a comment
    redirect = -2  # where the last unquoted ``<`` or ``>`` was
    i = 0
    while i < len(line):
        char, two = line[i], line[i : i + 2]
        at_word_start, word_start = word_start, False
        top = stack[-1] if stack else None
        expansion = top is not None and top.closer == "}"
        if char == "\\" and quote != "'" and i + 1 < len(line):
            following = line[i + 1]
            if following == "\n":
                word_start = at_word_start
            elif following == "`" and any(opened.closer == "`" for opened in stack):
                return None  # backticks inside backticks
            else:
                current.text.append(two)
                if quote == "$'" and following == "n":
                    quoted.append("\n")
                elif quote:
                    quoted.append(following if following in "\"'\\$`" else two)
                else:
                    current.around.append(two)
                    current.escaped_separator |= following in ";&|"
            i += 2
            continue
        if quote in ("'", "$'"):
            current.text.append(char)
            if char == "'":
                current.strings.append("".join(quoted))
                current.around.append(char)
                quote = ""
            else:
                quoted.append(char)
        elif top is not None and char == top.closer and not quote:
            stack.pop()
            current, quote, quoted = top.command, top.quote, top.quoted
            if char == "}":
                current.text.append(char)
                current.around.append(char)
                if quote:  # the expansion is part of the quoted string around it
                    quoted.append(line[top.start : i + 1])
        elif two == "$$":  # the process id, so what follows is not ``$(``, ``${`` or ``$'``
            current.text.append(two)
            (quoted if quote else current.around).append(two)
            i += 2
            continue
        elif two == "$(" or char == "`" or (char == "(" and not quote and not expansion):
            placeholder = "()" if char == "(" else "$()"
            current.text.append(placeholder)
            current.around.append(placeholder)
            stack.append(_Open("`" if char == "`" else ")", current, quote, quoted, i))
            substituted = current.substituted or char != "("
            current = _Command(substituted=substituted, piped=current.piped)
            commands.append(current)
            quote, quoted, word_start = "", [], True
            i += len(two) if two == "$(" else 1
            continue
        elif two == "${":
            if line[i + 2 : i + 3] in (" ", "\t", "\n", "|"):
                return None  # ``${ command; }`` runs what is inside
            literal = quote == '"' or (top is not None and top.literal_single)
            current.text.append(two)
            current.around.append(two)
            stack.append(_Open("}", current, quote, quoted, i, literal))
            quote, quoted = "", []
            i += 2
            continue
        elif quote:
            current.text.append(char)
            if char == '"':
                current.strings.append("".join(quoted))
                current.around.append(char)
                quote = ""
            else:
                quoted.append(char)
        elif (char in "'\"" or two == "$'") and not (
            char != '"' and top is not None and top.literal_single
        ):
            quote, quoted = (two if two == "$'" else char), []
            current.text.append(quote)
            current.around.append(quote)
            i += len(quote)
            continue
        elif char == "#" and at_word_start and not expansion:
            end = line.find("\n", i)
            end = len(line) if end < 0 else end
            if any(opened.closer == "`" for opened in stack):
                tick = line.find("`", i, end)  # a backtick ends the comment too
                end = end if tick < 0 else tick
            # Kept and searched as a command of its own, in case it was not a comment.
            commands.append(_Command([line[i:end]], [line[i:end]]))
            i, word_start = end, True
            continue
        elif two == "<<" and not expansion:
            opened = _HEREDOC.match(line, i)
            if opened and not line.startswith("<<<", i):
                pending.append((current, opened))
                end = opened.end()
            else:
                end = i + (3 if line.startswith("<<<", i) else 2)
                redirect = end - 1
            current.text.append(line[i:end])
            current.around.append(line[i:end])
            i = end
            continue
        elif (
            char in ";&|\n)"
            and not expansion
            and not (  # not the ``&`` or ``|`` of a redirection
                (char == "&" and (redirect == i - 1 or line[i + 1 : i + 2] == ">"))
                or (char == "|" and redirect == i - 1 and line[i - 1] == ">")
            )
        ):
            pipe = char == "|" and two != "||" and line[i - 1 : i] != "|"
            current = _Command(substituted=current.substituted, piped=pipe)
            commands.append(current)
            word_start = True
            if char == "\n" and pending:
                resume = _heredoc_bodies(line, i + 1, pending)
                if resume is None:
                    return None
                i = resume
                continue
        else:
            current.text.append(char)
            current.around.append(char)
            word_start = char in " \t<>"
            redirect = i if char in "<>" else redirect
        i += 1
    return None if quote or stack or pending else commands


class _Count(NamedTuple):
    lacking: int = 0  # guarded commands with no confirmation of their own
    guarded: bool = False  # something on it is guarded, confirmed or not
    confirmed: bool = False  # some command on it has a confirmation


def _count(script: str, depth: int = 0, *, substitutions_only: bool = False) -> _Count:
    """What ``script`` runs, read as shell commands."""
    commands = _split(script) if depth <= _MAX_DEPTH else None
    if commands is None or any(
        command.substituted and _CASE.search("".join(command.around)) for command in commands
    ):  # the ``)`` of a ``case`` arm reads as the end of the substitution
        found = _ACTION.search(script.replace("\\\n", "")) is not None
        return _Count(2 if found else 0, found)  # more than one prefix could cover
    # A shell reads its own strings. One that is fed by a pipe or a substitution may read
    # anybody's, so then every string on the line is read as commands.
    piped = fed = False
    for command in commands:
        piped |= command.piped
        around = "".join(command.around)
        fed |= bool(_SHELL.search(around)) and (piped or "()" in around)
    lacking, guarded, confirmed = 0, False, False
    for command in commands:
        if substitutions_only and not command.substituted:
            continue
        one = _count_command(command, depth, fed=fed)
        lacking += one.lacking
        guarded |= one.guarded
        confirmed |= one.confirmed
    return _Count(lacking, guarded, confirmed)


def _count_command(command: _Command, depth: int, *, fed: bool) -> _Count:
    text = "".join(command.text).replace("\\\n", "")
    around = "".join(command.around)
    shell = _SHELL.search(around) is not None
    inner = [_count(string, depth + 1) for string in command.strings] if shell or fed else []
    # Where the strings are read as commands, what they hold is counted there and only there.
    guarded = sum(one.lacking for one in inner) + bool(_ACTION.search(around if inner else text))
    if not guarded and not any(one.guarded for one in inner):
        guarded = int(_ACTION.search(text) is not None)  # spread over the words and strings
    if shell and _ACTION.search(text):
        separators = any(word and not word.strip(" \t\n;&|") for word in command.strings)
        if command.escaped_separator or separators:  # they join into more than one command
            guarded = max(guarded, 2)
    # Quotes hide nothing in a here-document, and no prefix reaches into a substitution.
    expanded = [
        _count(_HIDES_NOTHING.sub(" ", body), depth + 1, substitutions_only=True)
        for body in command.expanding
    ]
    own = _CONFIRMED.match(text) is not None
    return _Count(
        max(guarded - own, 0) + sum(one.lacking for one in expanded),
        guarded > 0 or any(one.guarded for one in [*inner, *expanded]),
        own or any(one.confirmed for one in [*inner, *expanded]),
    )


def _blocked(command: str) -> bool:
    if not _COSTLY.search(command.replace("\\\n", "")):
        return False
    try:
        count = _count(command)
    except Exception:  # a crash would exit 1, which the harness reads as "allow"
        return True
    # With no confirmation anywhere the line is refused, whatever the reading made of it.
    return count.lacking > 0 or not count.confirmed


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
