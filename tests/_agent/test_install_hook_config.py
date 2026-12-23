"""How ``dagnam._agent.install`` treats the user's hook configuration files."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from typing import TYPE_CHECKING

import pytest

from dagnam._agent import install

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and symlinks")


def _guard_handler() -> dict[str, object]:
    command = f'"{sys.executable}" -P -m dagnam._agent.guardhook'
    return {"type": "command", "command": command}


def _guard_group() -> dict[str, object]:
    return {"matcher": "Bash", "hooks": [_guard_handler()]}


def _theirs(name: str, matcher: str = "Bash") -> dict[str, object]:
    return {"matcher": matcher, "hooks": [{"type": "command", "command": f"echo {name}"}]}


_OLD_HANDLER = {"type": "command", "command": '"/old/python" -m dagnam._agent.guardhook'}
_LEGACY = {"command": ["/old/python", "-m", "dagnam._agent.guardhook"]}


def _seed(harness: str, text: str) -> Path:
    path = install._hook_config(harness)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _pre(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))["hooks"]["PreToolUse"]


def _seed_pre(harness: str, groups: object) -> Path:
    return _seed(harness, json.dumps({"hooks": {"PreToolUse": groups}}))


# --- writing never loses the user's settings --------------------------------


def test_a_lone_surrogate_survives_the_rewrite(fake_home: Path) -> None:
    path = _seed("claude", """{"env": {"A": "\\ud83d é"}, "permissions": {"deny": ["x"]}}""")
    install.install_harness("claude")
    written = json.loads(path.read_bytes().decode("utf-8"))
    assert written["env"] == {"A": "\ud83d é"}
    assert written["permissions"] == {"deny": ["x"]}
    install.uninstall_harness("claude")
    assert json.loads(path.read_bytes().decode("utf-8"))["env"] == {"A": "\ud83d é"}


@pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", "Infinity"])
def test_a_number_json_cannot_carry_leaves_the_file_alone(fake_home: Path, number: str) -> None:
    path = _seed("claude", f'{{"n": {number}}}')
    with pytest.raises(ValueError, match="guard in it was not changed"):
        install.install_harness("claude")
    assert path.read_text(encoding="utf-8") == f'{{"n": {number}}}'
    assert not install._skill_dest("claude").exists()


def test_a_failed_write_leaves_the_file_and_no_leftovers(
    fake_home: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    path = _seed("claude", '{"model": "x"}')

    def boom(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        install.install_harness("claude")
    assert path.read_text(encoding="utf-8") == '{"model": "x"}'
    assert os.listdir(path.parent) == ["settings.json"]


@posix_only
def test_the_file_keeps_its_mode(fake_home: Path) -> None:
    path = _seed("claude", "{}")
    path.chmod(0o640)
    install.install_harness("claude")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@posix_only
def test_a_symlinked_config_stays_a_symlink(fake_home: Path) -> None:
    real = fake_home / "dotfiles.json"
    real.write_text("{}", encoding="utf-8")
    path = install._hook_config("claude")
    path.parent.mkdir()
    path.symlink_to(real)
    install.install_harness("claude")
    assert path.is_symlink()
    assert _pre(real) == [_guard_group()]


@posix_only
def test_a_symlink_into_a_missing_folder_is_an_os_error(fake_home: Path) -> None:
    path = install._hook_config("claude")
    path.parent.mkdir()
    path.symlink_to(fake_home / "gone" / "settings.json")
    with pytest.raises(OSError, match="No such file"):
        install.install_harness("claude")
    assert not install._skill_dest("claude").exists()


@posix_only
def test_a_read_only_config_is_refused(fake_home: Path) -> None:
    path = _seed("claude", "{}")
    path.chmod(0o444)
    with pytest.raises(PermissionError, match="read-only"):
        install.install_harness("claude")
    assert path.read_text(encoding="utf-8") == "{}"


# --- the guard keeps its place, which Codex's trust depends on --------------


def test_installing_again_moves_no_hook(fake_home: Path) -> None:
    groups = [_theirs("a"), {"matcher": "Bash", "hooks": [_OLD_HANDLER]}, _theirs("b")]
    path = _seed_pre("codex", groups)
    install.install_harness("codex")
    assert _pre(path) == [_theirs("a"), _guard_group(), _theirs("b")]
    before = path.read_bytes()
    install.install_harness("codex")
    assert path.read_bytes() == before


def test_upgrading_from_0_25_moves_no_hook(fake_home: Path) -> None:
    path = _seed_pre("codex", [_theirs("a"), _LEGACY, _theirs("b")])
    install.install_harness("codex")
    assert _pre(path) == [_theirs("a"), _guard_group(), _theirs("b")]


def test_a_second_copy_of_the_guard_is_dropped(fake_home: Path) -> None:
    path = _seed_pre("codex", [_LEGACY, _theirs("a"), _LEGACY])
    install.install_harness("codex")
    assert _pre(path) == [_guard_group(), _theirs("a")]


@pytest.mark.parametrize("matcher", ["Bash", "*", ""])
def test_a_guard_sharing_a_group_is_replaced_in_place(fake_home: Path, matcher: str) -> None:
    echo = {"type": "command", "command": "echo theirs"}
    path = _seed_pre("codex", [{"matcher": matcher, "hooks": [_OLD_HANDLER, echo]}, _theirs("b")])
    install.install_harness("codex")
    assert _pre(path) == [{"matcher": matcher, "hooks": [_guard_handler(), echo]}, _theirs("b")]


def test_a_guard_in_a_group_that_misses_bash_is_moved_out(fake_home: Path) -> None:
    echo = {"type": "command", "command": "echo theirs"}
    path = _seed_pre("codex", [{"matcher": "Write", "hooks": [echo, _OLD_HANDLER]}, _theirs("b")])
    install.install_harness("codex")
    assert _pre(path) == [{"matcher": "Write", "hooks": [echo]}, _theirs("b"), _guard_group()]


# --- the harnesses' own config variables ------------------------------------


def test_the_config_variables_move_every_claude_and_codex_file(
    fake_home: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    claude, codex = fake_home / "cc", fake_home / "cx"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    monkeypatch.setenv("CODEX_HOME", str(codex))
    assert install.detect_harnesses() == []
    claude.mkdir()
    codex.mkdir()
    assert install.detect_harnesses() == ["claude", "codex"]
    for harness in ("claude", "codex"):
        install.install_harness(harness)
    assert _pre(claude / "settings.json") == [_guard_group()]
    assert _pre(codex / "hooks.json") == [_guard_group()]
    assert (claude / "skills" / "dagnam" / "SKILL.md").is_file()
    assert (claude / "plugins" / "dagnam" / "hooks" / "hooks.json").is_file()
    assert not (fake_home / ".claude").exists()
    assert not (fake_home / ".codex").exists()
    for harness in ("claude", "codex"):
        install.uninstall_harness(harness)
    assert json.loads((claude / "settings.json").read_text(encoding="utf-8")) == {}
    assert json.loads((codex / "hooks.json").read_text(encoding="utf-8")) == {}
    assert not (claude / "skills" / "dagnam").exists()
