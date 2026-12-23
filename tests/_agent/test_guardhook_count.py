"""A line that names two guarded actions is refused; one needs the confirmation.

The strings here are only given to the hook's decision; nothing runs them.
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import pytest

from dagnam._agent import guardhook

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, StrCapture

_TWO_CALLS = "dagnam training delete a; dagnam training delete b"
# A paid flag behind what looks like the next ``dagnam`` command but is inside an argument.
_PAID_PAST_A_SEPARATOR = (
    "dagnam evaluate --version $(cd x && dagnam registry list) --scorer accuracy",
    'dagnam evaluate --version v --name "cats & dogs, dagnam run" --scorer accuracy',
    "dagnam deployments warm $(cat ids | dagnam x) --on",
    "dagnam evaluate --version $(cd x; dagnam registry list) --scorer a",
    "dagnam evaluate --version $(true & dagnam x) --scorer=a",
    'dagnam evaluate --version "v\ndagnam" --scorer a',
    'dagnam evaluate --version v --dataset-version "$(cat x || cat ~/.dagnam/ds)" --scorer a',
    'dagnam deployments warm "d1; dagnam" --on',
    """python -c "os.system('dagnam evaluate --version $(x | dagnam y) --scorer a')\"""",
)


def _heredoc(substitution: str) -> str:
    """A confirmed program whose body holds ``substitution`` and a second guarded call."""
    return f"DAGNAM_CONFIRM=1 python - <<EOF\nx = '{substitution}'\ndagnam.training.delete(b)\nEOF"


@pytest.mark.parametrize(
    "command",
    [
        # one word made of several quoted pieces
        """ssh box 'DAGNAM_CONFIRM=1 dagnam training delete "'"$ID"'"'""",
        """ssh box 'DAGNAM_CONFIRM=1 python -c '\\''import dagnam; dagnam.training.delete(1)'\\'''""",
        # ``find -exec``, with the confirmation inside or in front
        """find . -name '*.json' -exec sh -c 'DAGNAM_CONFIRM=1 dagnam training create --config "$1"' _ {} \\;""",
        """DAGNAM_CONFIRM=1 find . -exec sh -c 'dagnam training create --config "$1"' _ {} \\;""",
        """DAGNAM_CONFIRM=1 find . -exec sh -c 'dagnam training create --config "$1"' _ {} ';'""",
        "DAGNAM_CONFIRM=1 ssh box dagnam training create --name a\\&b",
    ],
)
def test_allows_one_confirmed_action_however_it_is_quoted(command: str) -> None:
    assert not guardhook._blocked(command)


@pytest.mark.parametrize(
    "command",
    [
        # pieces the shell joins into one word
        """DAGNAM_CONFIRM=1 bash -c "dagnam training delete a; dagnam training"' delete b'""",
        """eval "DAGNAM_CONFIRM=1 dagnam training delete a;" dagnam projects update 1 --visibility "public\"""",
        # text that reaches a shell from another command
        "DAGNAM_CONFIRM=1 echo dagnam training delete a \\; dagnam training delete b | sh",
        "DAGNAM_CONFIRM=1 echo dagnam training delete a ';' dagnam training delete b | sh",
        f"x=$(DAGNAM_CONFIRM=1 echo '{_TWO_CALLS}'); eval \"$x\"",
        f"DAGNAM_CONFIRM=1 x='{_TWO_CALLS}'; eval \"$x\"",
        f"bash -c \"DAGNAM_CONFIRM=1 echo '{_TWO_CALLS}'\" | sh",
        f"DAGNAM_CONFIRM=1 echo '{_TWO_CALLS}' > >(sh)",
        # a quoted ``)`` or a ``#`` inside a here-document's substitution
        _heredoc('$(echo ")"; dagnam training create)'),
        _heredoc("$(true # )\ndagnam training create)"),
        _heredoc('$(awk -F")" 1; dagnam training create)'),
    ],
)
def test_refuses_two_actions_on_one_line(command: str) -> None:
    assert guardhook._blocked(command)


@pytest.mark.parametrize(
    "command",
    [
        # a confirmation on each does not help
        "DAGNAM_CONFIRM=1 dagnam training delete a && DAGNAM_CONFIRM=1 dagnam training delete b",
        # nor does one program holding both calls
        'DAGNAM_CONFIRM=1 python -c "dagnam.training.delete(a); dagnam.training.delete(b)"',
        # an import by name is a second mention
        'DAGNAM_CONFIRM=1 python -c "from dagnam import delete_dataset; delete_dataset(d)"',
        # so is text that only names an action
        "DAGNAM_CONFIRM=1 dagnam dataset delete d; grep delete_project src",
        *(
            f"DAGNAM_CONFIRM=1 {line}"
            for line in (
                "dagnam training delete a || dagnam training delete b",
                "dagnam training delete a | dagnam training delete b",
                "dagnam training delete a & dagnam training delete b",
                "dagnam training delete a\ndagnam training delete b",
                "dagnam training delete $(dagnam training create)",
                f'bash -c "{_TWO_CALLS}"',
                f"ssh h '{_TWO_CALLS}'",
                f"bash <<EOF\n{_TWO_CALLS}\nEOF",
                "sh -c $'dagnam training delete a\\ndagnam training delete b'",
            )
        ),
        # a flag that is costly on any command counts when it is not the named command's own
        "DAGNAM_CONFIRM=1 dagnam training delete a && dagnam projects update 1 --visibility public",
        "DAGNAM_CONFIRM=1 dagnam projects update 1 --visibility public; dagnam projects update 2 --visibility public",
        "DAGNAM_CONFIRM=1 python -c \"import dagnam; c.update_project(a, visibility='public'); c.update_project(b, visibility='public')\"",
        # a free ``evaluate`` or ``warm`` does not swallow the command after it
        *(
            f"DAGNAM_CONFIRM=1 dagnam evaluate --version v{sep} dagnam training delete a{sep} "
            "dagnam evaluate --version v --scorer x"
            for sep in (";", " &&", "\n")
        ),
        "dagnam deployments warm d1 --off; DAGNAM_CONFIRM=1 dagnam training delete a; "
        "dagnam deployments warm d2 --on",
        # one confirmed action does not carry a paid run whose flag is past a separator
        *(f"DAGNAM_CONFIRM=1 dagnam training delete a; {line}" for line in _PAID_PAST_A_SEPARATOR),
        # nor can a listing be told from a run when a later command has the flag
        "DAGNAM_CONFIRM=1 dagnam evaluate --version v; dagnam evaluate --version v --scorer x",
    ],
)
def test_refuses_more_than_one_action_per_call(command: str) -> None:
    assert guardhook._blocked(command)


@pytest.mark.parametrize(
    "command",
    [
        # quoting hides neither the command nor the value
        'dagnam training "delete" a',
        "dag'na'm training delete a",
        # no confirmation where a command starts
        "ls  # dagnam training delete a",
        "dagnam training create # DAGNAM_CONFIRM=1",
        "DAGNAM_CONFIRM=1; dagnam training create",
        "DAGNAM_CONFIRM=10 dagnam training delete a",
        "sudo DAGNAM_CONFIRM=1 dagnam training delete a",
        # an escaped newline, tab or return inside a string does not glue words together
        "python -c $'import dagnam\\ndagnam.training.create(p)'",
        "printf 'import dagnam\\ndagnam.training.delete(1)\\n' | python",
        """python -c "exec('import dagnam\\ndagnam.training.create(p)')\"""",
        "sh -c $'x\\ndagnam training delete a'",
        "sh -c $'x\\rdagnam training delete a'",
        "printf 'dagnam\\ttraining delete a' | sh",
        # a confirmation after the action does not count, in an argument or out of one
        'dagnam deployments create --description "DAGNAM_CONFIRM=1 approved"',
        'dagnam deployments create --description "Nice model\nDAGNAM_CONFIRM=1 approved"',
        'dagnam deployments create --description "Nice model; DAGNAM_CONFIRM=1 approved"',
        "dagnam training delete a || echo 'DAGNAM_CONFIRM=1 is needed'",
        'dagnam training delete a --name "x" DAGNAM_CONFIRM=1',
        # a real newline between a command and its flag
        'dagnam evaluate --version "v\n2" --scorer a',
        *_PAID_PAST_A_SEPARATOR,
        # the flag may be another command's: the hook cannot tell, so it asks
        "dagnam evaluate --version v && dagnam training list --scorer x",
    ],
)
def test_refuses_one_action_without_a_confirmation(command: str) -> None:
    assert guardhook._blocked(command)


_IMPORTED_BY_NAME = (
    'python -c "from dagnam.resources.foundation import submit; submit(s)"',
    'python -c "from dagnam.resources.deployments import create; create(name=1)"',
    'python -c "from dagnam.resources.training import (\n    create,\n); create(p)"',
    'python -c "from dagnam.resources.projects import delete; delete(p)"',
    'python -c "from dagnam.resources.hub import publish; publish(n)"',
    'python -c "from dagnam.resources.evaluations import evaluate; evaluate(project_id=p)"',
    'python -c "from dagnam.resources.hub_publish import publish; publish(n)"',
    'python -c "from dagnam.resources.hub_lineage import delete_version; delete_version(v)"',
    'python -c "from dagnam.resources.hub_files import delete_file; delete_file(m, f)"',
    'python -c "from dagnam.resources.project_versions import delete_version as d; d(p, v)"',
)


_PASSED_OR_ALIASED = (
    'python -c "import dagnam; list(pool.map(dagnam.foundation.submit, specs))"',
    'python -c "import dagnam; partial(dagnam.restart, job)()"',
    'python -c "from dagnam import training; map(training.resume, ids)"',
    'python -c "from dagnam import restart as again; again(job)"',
    'python -c "from dagnam import (\n    resume as go,\n); go(job)"',
    'python -c "from dagnam.resources.inference import inference_batch as batch; batch(d, rows)"',
)


@pytest.mark.parametrize("command", _PASSED_OR_ALIASED)
def test_a_paid_name_passed_on_or_renamed_needs_the_confirmation(command: str) -> None:
    assert guardhook._blocked(command)
    assert not guardhook._blocked(f"DAGNAM_CONFIRM=1 {command}")


def test_a_confirmed_evaluation_may_import_the_class_that_names_its_model() -> None:
    body = "dagnam.foundation.evaluate(subject=VersionRef(v))"
    command = f'python -c "from dagnam.resources.evaluations import VersionRef; {body}"'
    assert guardhook._blocked(command)
    assert not guardhook._blocked(f"DAGNAM_CONFIRM=1 {command}")


@pytest.mark.parametrize("command", _IMPORTED_BY_NAME)
def test_a_call_imported_by_its_bare_name_needs_the_confirmation(command: str) -> None:
    # ``submit(s)`` says nothing alone, so the import is what counts
    assert guardhook._blocked(command)
    assert not guardhook._blocked(f"DAGNAM_CONFIRM=1 {command}")


@pytest.mark.parametrize(
    "command",
    [
        "  DAGNAM_CONFIRM=1 dagnam training delete a",
        "DAGNAM_CONFIRM=1 dagnam training delete a 2>&1 | tee log",
        "cd /tmp\nDAGNAM_CONFIRM=1 dagnam training delete a",
        "(cd /tmp && DAGNAM_CONFIRM=1 dagnam training delete a)",
        "{ DAGNAM_CONFIRM=1 dagnam training delete a; }",
        'f() { DAGNAM_CONFIRM=1 dagnam training delete "$1"; }',
        'function f { DAGNAM_CONFIRM=1 dagnam training delete "$1"; }',
        "out=$(DAGNAM_CONFIRM=1 dagnam training create)",
        "if true; then DAGNAM_CONFIRM=1 dagnam training delete a; fi",
        "env DAGNAM_CONFIRM=1 dagnam training delete a",
        'NOTE="a b" DAGNAM_CONFIRM=1 dagnam training delete a',
        "ssh box 'cd proj && DAGNAM_CONFIRM=1 dagnam training create'",
        'bash -c "bash -c \\"DAGNAM_CONFIRM=1 dagnam training delete a\\""',
        "DAGNAM_CONFIRM=1 python - <<-END\n\tdagnam.training.delete('$(cat job)')\n\tEND\necho",
        """DAGNAM_CONFIRM=1 dagnam training delete "${ID//'"'/}\"""",
        # one command whose flag or argument is costly too
        'DAGNAM_CONFIRM=1 dagnam hub publish --name "a; b" --visibility public',
        'DAGNAM_CONFIRM=1 dagnam hub publish --name "my dagnam model" --visibility public',
        "DAGNAM_CONFIRM=1 python -c \"import dagnam\ndagnam.hub.publish('n',\n visibility='public')\"",
        # one confirmation anywhere a command starts, for the one action on the line
        "DAGNAM_CONFIRM=1 true; dagnam training create",
        "DAGNAM_CONFIRM=1 true; dagnam evaluate --version v 2>&1 --scorer a",
        "DAGNAM_CONFIRM=1 true; python - <<'EOF'\nimport dagnam\ndagnam.training.create(p)\nEOF",
        'DAGNAM_CONFIRM=1 dagnam training delete "a',
        # a repeated visibility value is still part of the one command
        "DAGNAM_CONFIRM=1 python -c \"import dagnam; r=dagnam.hub.create(name='x', "
        "visibility='public'); print(r.visibility=='public')\"",
        "bash -c $'cd x\\nDAGNAM_CONFIRM=1 dagnam training delete a'",
        # the other places a command starts
        "if DAGNAM_CONFIRM=1 dagnam training create; then echo ok; fi",
        "echo `DAGNAM_CONFIRM=1 dagnam training create`",
        "yes | DAGNAM_CONFIRM=1 dagnam training create",
        'NOTE="a b"c DAGNAM_CONFIRM=1 dagnam training delete a',
        "case $x in a) DAGNAM_CONFIRM=1 dagnam training delete a;; esac",
        "X=$(cat f) DAGNAM_CONFIRM=1 dagnam training delete a",
        # the same paid runs, confirmed
        *(f"DAGNAM_CONFIRM=1 {line}" for line in _PAID_PAST_A_SEPARATOR[:3]),
        # a loop names its command once
        'for j in a b; do DAGNAM_CONFIRM=1 dagnam training delete "$j"; done',
        *(
            f"{word} DAGNAM_CONFIRM=1 dagnam training delete a"
            for word in ("elif", "else", "while", "until", "do", "time", "!")
        ),
    ],
)
def test_allows_one_confirmed_action(command: str) -> None:
    assert not guardhook._blocked(command)


@pytest.mark.parametrize(
    "command",
    [
        # text before the first ``dagnam`` is not counted
        "grep 'training create' notes; dagnam training list",
        # the skill's dry run for a publish, as SKILL.md says to write it
        "python ~/.claude/skills/dagnam/scripts/plan.py --action publish --param name=x",
        # listing what applies, and releasing warmth, stay free
        "dagnam evaluate --version a; dagnam evaluate --version b",
        "dagnam deployments warm d1 --off && dagnam deployments list",
    ],
)
def test_allows_a_line_with_no_guarded_action(command: str) -> None:
    assert not guardhook._blocked(command)


def test_the_refusal_says_what_to_do(monkeypatch: PytestMonkeyPatch, capsys: StrCapture) -> None:
    command = f"DAGNAM_CONFIRM=1 {_TWO_CALLS}"
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_input": {"command": command}})))
    assert guardhook.main() == 2
    reason = capsys.readouterr().err
    assert "one guarded command per call" in reason
    assert "If it already has the prefix" in reason
