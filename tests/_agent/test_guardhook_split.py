"""Each guarded command on a line needs a confirmation of its own.

The strings here are only given to the hook's decision; nothing runs them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dagnam._agent import guardhook

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch


@pytest.mark.parametrize(
    "command",
    [
        # one confirmation, two guarded commands
        "DAGNAM_CONFIRM=1 dagnam training delete a && dagnam training delete b",
        "DAGNAM_CONFIRM=1 dagnam training delete a || dagnam training delete b",
        "DAGNAM_CONFIRM=1 dagnam training delete a; dagnam training delete b",
        "DAGNAM_CONFIRM=1 dagnam training delete a | dagnam training delete b",
        "DAGNAM_CONFIRM=1 dagnam training delete a & dagnam training delete b",
        "DAGNAM_CONFIRM=1 dagnam training delete a\ndagnam training delete b",
        "dagnam training delete a && DAGNAM_CONFIRM=1 dagnam training delete b",
        # a confirmation that is not the guarded command's own
        "DAGNAM_CONFIRM=1 true; dagnam training create",
        "DAGNAM_CONFIRM=1; dagnam training create",
        "dagnam training create # DAGNAM_CONFIRM=1",
        "(DAGNAM_CONFIRM=1 dagnam training delete a; dagnam training delete b)",
        "DAGNAM_CONFIRM=1 dagnam training delete $(dagnam training create)",
        'DAGNAM_CONFIRM=1 dagnam training delete "$(dagnam training create)"',
        "DAGNAM_CONFIRM=1 dagnam training delete `dagnam training create`",
        # a script handed to a shell
        'DAGNAM_CONFIRM=1 bash -c "dagnam training delete a; dagnam training delete b"',
        "DAGNAM_CONFIRM=1 sh -c $'dagnam training delete a\\ndagnam training delete b'",
        "DAGNAM_CONFIRM=1 bash <<EOF\ndagnam training delete a\ndagnam training delete b\nEOF",
        "DAGNAM_CONFIRM=1 echo 'dagnam training delete a; dagnam training delete b' | sh",
        "DAGNAM_CONFIRM=1 python <<EOF\ndagnam.training.delete('$(dagnam training create)')\nEOF",
        # what only looks like it joins two commands
        "DAGNAM_CONFIRM=1 true # x \\\ndagnam training delete b",
        "DAGNAM_CONFIRM=1 dagnam training delete a # don't\ndagnam training delete b",
        "DAGNAM_CONFIRM=1 echo a\\ #; dagnam training delete b",
        "DAGNAM_CONFIRM=1 echo $(true)#; dagnam training delete b",
        "DAGNAM_CONFIRM=1 python - <<'EOF'\n\"\nEOF\ndagnam training delete b",
        "DAGNAM_CONFIRM=1 cat <<<x\ndagnam training delete b",
        "DAGNAM_CONFIRM=1 echo $((1<<2))\ndagnam training delete b",
        "DAGNAM_CONFIRM=1 echo ${x:- #}; dagnam training delete b",
        """DAGNAM_CONFIRM=1 bash -c "dagnam training delete a; $(echo 'z'); dagnam hub delete b\"""",
        # what cannot be read is refused
        'DAGNAM_CONFIRM=1 dagnam training delete "a',
        "DAGNAM_CONFIRM=1 dagnam training delete $(cat ids",
        "DAGNAM_CONFIRM=1 python - <<EOF\ndagnam.training.delete(a)",
        # text taken for a comment or a quote must not be lost
        'NAME="${NAME:-"run #1"}" && dagnam training create --project p',
        "echo ${x:-$(echo }) #}; dagnam training create",
        "echo `true # x`; dagnam training create\necho `true # x`; dagnam training create",
        "ls  # dagnam training delete a",
        """DAGNAM_CONFIRM=1 dagnam training delete "${a:-"it's"}"; dagnam training delete "${b:-"it's"}\"""",
        "DAGNAM_CONFIRM=1 echo $${; dagnam training delete b; echo }",
        "DAGNAM_CONFIRM=1 echo ${ dagnam training delete a; dagnam training delete b; }",
        # a here-document the hook does not recognise
        "python - <<!\nimport dagnam\ndagnam.foundation.submit(spec)\n!",
        "python - <<1\nimport dagnam\ndagnam.resume(j)\n1",
        # a here-document's body, with no confirmation and beside somebody else's
        "python - <<'EOF'\nimport dagnam\ndagnam.training.create(p)\nEOF",
        "DAGNAM_CONFIRM=1 true; python - <<'EOF'\nimport dagnam\ndagnam.training.create(p)\nEOF",
        # two commands where one is hidden from a plain reading
        "DAGNAM_CONFIRM=1 ssh host dagnam training delete a \\; dagnam training delete b",
        "DAGNAM_CONFIRM=1 eval dagnam training delete a \\&\\& dagnam training delete b",
        "DAGNAM_CONFIRM=1 ssh host dagnam training delete a ';' dagnam training delete b",
        """DAGNAM_CONFIRM=1 eval dagnam training delete a "x; dagnam training delete b\"""",
        'DAGNAM_CONFIRM=1 echo "$(case x in x) dagnam training delete a; dagnam training delete b;; esac)"',
        "DAGNAM_CONFIRM=1 python <<EOF\nids = ['$(dagnam training create A), $(dagnam training create B)']\nEOF",
        "DAGNAM_CONFIRM=1 python <<EOF\n# $(dagnam training create A)\nEOF",
        "x=`DAGNAM_CONFIRM=1 echo \\`dagnam training create A\\` \\`dagnam training create B\\``",
        "DAGNAM_CONFIRM=1 echo \\>& dagnam training delete b",
        'DAGNAM_CONFIRM=1 echo >"f"& dagnam training delete b',
        "dagnam training cre\\\nate <<EOF\nx",
        "DAGNAM_CONFIRM=1 cat <<\"E'F\"\nx\nE'F\ndagnam training delete b\nEF",
        "DAGNAM_CONFIRM=1 cat <<EOF& dagnam training delete b\nEOF",
        # a redirection does not end a command
        "DAGNAM_CONFIRM=1 true; dagnam evaluate --version v >| log --scorer a",
        "DAGNAM_CONFIRM=1 true; dagnam evaluate --version v 2>&1 --scorer a",
        "DAGNAM_CONFIRM=10 dagnam training delete a",
        # every program that reads a string as commands
        *(
            f"DAGNAM_CONFIRM=1 {shell} 'dagnam training delete a; dagnam training delete b'"
            for shell in (
                "eval",
                "ssh h",
                "su -c",
                "watch",
                "zsh -c",
                "dash -c",
                "ksh -c",
                "fish -c",
            )
        ),
        'DAGNAM_CONFIRM=1 bash -c "bash -c \\"dagnam training delete a; dagnam training delete b\\""',
    ],
)
def test_blocks_a_command_without_its_own_confirmation(command: str) -> None:
    assert guardhook._blocked(command)


@pytest.mark.parametrize(
    "command",
    [
        "DAGNAM_CONFIRM=1 dagnam training delete a && DAGNAM_CONFIRM=1 dagnam training delete b",
        "DAGNAM_CONFIRM=1 dagnam training delete a 2>&1 | tee log",
        "DAGNAM_CONFIRM=1 dagnam training delete a &> log; echo done",
        "DAGNAM_CONFIRM=1 dagnam training delete a >| log",
        "  DAGNAM_CONFIRM=1 dagnam training delete a",
        "(cd /tmp && DAGNAM_CONFIRM=1 dagnam training delete a)",
        "{ DAGNAM_CONFIRM=1 dagnam training delete a; }",
        "out=$(DAGNAM_CONFIRM=1 dagnam training create)",
        'echo "$(DAGNAM_CONFIRM=1 dagnam training create)"',
        "if true; then DAGNAM_CONFIRM=1 dagnam training delete a; fi",
        "env DAGNAM_CONFIRM=1 dagnam training delete a",
        'NOTE="a b" DAGNAM_CONFIRM=1 dagnam training delete a',
        "DAGNAM_CONFIRM=1 dagnam training delete $(cat ids)",
        'DAGNAM_CONFIRM=1 dagnam hub publish --name "a; b && (c) \\"d\\"" --visibility public',
        "DAGNAM_CONFIRM=1 python -c \"import dagnam\ndagnam.training.delete(j); print('x')\"",
        "DAGNAM_CONFIRM=1 python - <<'EOF'\nimport dagnam\n# it's\ndagnam.training.delete(j)\nEOF",
        "DAGNAM_CONFIRM=1 python <<-END\n\tdagnam.training.delete('$(cat job)')\n\tEND\necho",
        'DAGNAM_CONFIRM=1 bash -c "dagnam training delete a"',
        """DAGNAM_CONFIRM=1 dagnam training delete "${a:-"it's"}\"""",
        """DAGNAM_CONFIRM=1 dagnam training delete "${a:-it's}\"""",
        'DAGNAM_CONFIRM=1 bash -c "dagnam training delete ${JOB:-j1}"',
        # the confirmation written inside the string, where the command runs
        "ssh box 'cd proj && DAGNAM_CONFIRM=1 dagnam training create'",
        "bash -lc '. .venv/bin/activate && DAGNAM_CONFIRM=1 dagnam training create'",
        "DAGNAM_CONFIRM=1 dagnam training create `# small run` \\\n  --project p",
        'f() { DAGNAM_CONFIRM=1 dagnam training delete "$1"; }',
        'bash setup.sh && DAGNAM_CONFIRM=1 python -c "dagnam.training.delete(a); dagnam.training.delete(b)"',
        "DAGNAM_CONFIRM=1 python <<EOF\n# use `date`\ndagnam.training.delete('$(cat job)')\nEOF",
        "DAGNAM_CONFIRM=1 dagnam training delete a  # it's the old one",
        *(
            f"{word} DAGNAM_CONFIRM=1 dagnam training delete a"
            for word in ("elif", "else", "while", "until", "do", "time", "!")
        ),
    ],
)
def test_allows_an_honest_confirmed_command(command: str) -> None:
    assert not guardhook._blocked(command)


def _nested_shells(levels: int, innermost: str) -> str:
    opened = [f"bash <<a{n}" for n in range(levels)]
    closed = [f"a{n}" for n in reversed(range(levels))]
    return "\n".join([*opened, innermost, *closed])


@pytest.mark.parametrize(
    "command",
    [
        "dagnam training create\n" + _nested_shells(1200, "true"),
        "DAGNAM_CONFIRM=1 " + _nested_shells(1200, "dagnam training delete b"),
    ],
)
def test_blocks_text_nested_too_deeply_to_read(command: str) -> None:
    assert guardhook._blocked(command)


def test_blocks_when_reading_the_line_fails(monkeypatch: PytestMonkeyPatch) -> None:
    def fail(line: str) -> None:
        raise RecursionError(line)

    monkeypatch.setattr(guardhook, "_split", fail)
    assert guardhook._blocked("DAGNAM_CONFIRM=1 dagnam training delete a")
    assert not guardhook._blocked("dagnam training list")
