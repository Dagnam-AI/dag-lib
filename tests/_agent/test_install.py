"""Tests for dagnam._agent.install."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from dagnam._agent import install

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


# --- detection --------------------------------------------------------------


def test_detect_finds_nothing_on_clean_home(fake_home: Path) -> None:
    assert install.detect_harnesses() == []


def test_detect_finds_claude(fake_home: Path) -> None:
    (fake_home / ".claude").mkdir()
    assert install.detect_harnesses() == ["claude"]


def test_detect_finds_codex_via_dot_codex(fake_home: Path) -> None:
    (fake_home / ".codex").mkdir()
    assert install.detect_harnesses() == ["codex"]


def test_detect_finds_both_via_dot_agents(fake_home: Path) -> None:
    (fake_home / ".claude").mkdir()
    (fake_home / ".agents").mkdir()  # codex skills root
    assert install.detect_harnesses() == ["claude", "codex"]


# --- version ----------------------------------------------------------------


def test_package_version_returns_installed() -> None:
    assert re.match(r"^\d+\.\d+", install.package_version())


def test_package_version_falls_back_for_source_checkout(monkeypatch: PytestMonkeyPatch) -> None:
    from importlib.metadata import PackageNotFoundError

    def boom(_name: str) -> str:
        raise PackageNotFoundError

    monkeypatch.setattr(install, "version", boom)
    import dagnam

    assert install.package_version() == dagnam.__version__


# --- plan_for ---------------------------------------------------------------


def test_plan_for_claude_targets_skills_dir(fake_home: Path) -> None:
    plan = install.plan_for("claude")
    assert plan.skill_dest == fake_home / ".claude" / "skills" / "dagnam"
    assert plan.extra_dests == (
        fake_home / ".claude" / "plugins" / "dagnam",
        fake_home / ".claude" / "agents" / "dagnam-runner.md",
        fake_home / ".claude" / "settings.json",
    )


def test_plan_for_codex_targets_agents_dir(fake_home: Path) -> None:
    plan = install.plan_for("codex")
    assert plan.skill_dest == fake_home / ".agents" / "skills" / "dagnam"
    assert plan.extra_dests == (fake_home / ".codex" / "hooks.json",)


# --- claude install ---------------------------------------------------------


def test_install_claude_copies_skill_and_stamps_version(fake_home: Path) -> None:
    result = install.install_harness("claude", method="copy")
    dest = fake_home / ".claude" / "skills" / "dagnam"
    assert (dest / "SKILL.md").exists()
    assert (dest / "scripts" / "plan.py").exists()
    stamped = _read_json(install._claude_plugin_dir() / ".claude-plugin" / "plugin.json")
    assert stamped["version"] == install.package_version()
    assert result.method == "copy"


def test_install_is_idempotent(fake_home: Path) -> None:
    install.install_harness("claude", method="copy")
    install.install_harness("claude", method="copy")  # must not raise; overwrites in place
    assert (fake_home / ".claude" / "skills" / "dagnam" / "SKILL.md").exists()


def test_install_symlink_method(fake_home: Path, monkeypatch: PytestMonkeyPatch) -> None:
    def fake_symlink(self: Path, target: Path, *, target_is_directory: bool = False) -> None:
        return None

    monkeypatch.setattr(Path, "symlink_to", fake_symlink)
    result = install.install_harness("claude", method="symlink")
    assert result.method == "symlink"


def test_install_symlink_falls_back_to_copy(
    fake_home: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    def boom(self: Path, target: Path, *, target_is_directory: bool = False) -> None:
        raise OSError("symlinks need privilege here")

    monkeypatch.setattr(Path, "symlink_to", boom)
    result = install.install_harness("claude", method="symlink")
    assert result.method == "copy"
    assert (fake_home / ".claude" / "skills" / "dagnam" / "SKILL.md").exists()


def test_remove_dest_unlinks_symlink(tmp_path: Path, monkeypatch: PytestMonkeyPatch) -> None:
    target = tmp_path / "link"
    unlinked: dict[str, Path] = {}
    monkeypatch.setattr(Path, "is_symlink", lambda self: True)
    monkeypatch.setattr(Path, "unlink", lambda self, **_: unlinked.setdefault("p", self))
    assert install._remove_dest(target) is True
    assert unlinked["p"] == target


# --- codex install ----------------------------------------------------------


def test_install_codex_places_yaml_and_merges_hook(fake_home: Path) -> None:
    result = install.install_harness("codex", method="copy")
    skill = fake_home / ".agents" / "skills" / "dagnam"
    assert (skill / "SKILL.md").exists()
    yaml_text = (skill / "agents" / "openai.yaml").read_text(encoding="utf-8")
    assert f"version: {install.package_version()}" in yaml_text
    merged = _read_json(fake_home / ".codex" / "hooks.json")
    assert "PreToolUse" in merged["hooks"]  # type: ignore[index]
    assert result.harness == "codex"


def _seed_codex_hooks(fake_home: Path, text: str) -> Path:
    codex = fake_home / ".codex"
    codex.mkdir()
    path = codex / "hooks.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_codex_hook_merge_preserves_existing(fake_home: Path) -> None:
    _seed_codex_hooks(fake_home, json.dumps({"hooks": {"SessionStart": [{"command": ["echo"]}]}}))
    install.install_harness("codex", method="copy")
    merged = _read_json(fake_home / ".codex" / "hooks.json")
    hooks = merged["hooks"]
    assert isinstance(hooks, dict)
    assert "SessionStart" in hooks  # preserved
    assert "PreToolUse" in hooks  # added


@pytest.mark.parametrize("harness", ["claude", "codex"])
@pytest.mark.parametrize(
    "text",
    ["{ this is not json", "[]", '{"hooks": "oops"}', '{"hooks": {"PreToolUse": "x"}}'],
)
def test_install_never_overwrites_a_hook_config_it_cannot_read(
    fake_home: Path, harness: str, text: str
) -> None:
    path = install._hook_config(harness)
    path.parent.mkdir()
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="guard in it was not changed"):
        install.install_harness(harness)
    assert path.read_text(encoding="utf-8") == text
    assert not install._skill_dest(harness).exists()  # nothing half installed


@pytest.mark.parametrize("harness", ["claude", "codex"])
def test_uninstall_reports_a_hook_config_it_cannot_read(fake_home: Path, harness: str) -> None:
    install.install_harness(harness)
    path = install._hook_config(harness)
    path.write_text("{ this is not json", encoding="utf-8")
    with pytest.raises(ValueError, match="guard in it was not changed"):
        install.uninstall_harness(harness)
    assert path.read_text(encoding="utf-8") == "{ this is not json"
    assert install._skill_dest(harness).exists()  # nothing half removed


def test_codex_hook_merge_is_idempotent(fake_home: Path) -> None:
    install.install_harness("codex", method="copy")
    install.install_harness("codex", method="copy")
    merged = _read_json(fake_home / ".codex" / "hooks.json")
    assert merged["hooks"]["PreToolUse"] == [_guard_group()]  # type: ignore[index]


# --- uninstall --------------------------------------------------------------


def test_uninstall_claude_removes_skill_and_plugin(fake_home: Path) -> None:
    install.install_harness("claude", method="copy")
    removed = install.uninstall_harness("claude")
    assert not (fake_home / ".claude" / "skills" / "dagnam").exists()
    assert not install._claude_plugin_dir().exists()
    assert len(removed) == 4
    assert _read_json(fake_home / ".claude" / "settings.json") == {}


def test_uninstall_codex_removes_skill(fake_home: Path) -> None:
    install.install_harness("codex", method="copy")
    install.uninstall_harness("codex")
    assert not (fake_home / ".agents" / "skills" / "dagnam").exists()


def _guard_group() -> dict[str, object]:
    """The exact ``PreToolUse`` group Claude Code and Codex both run."""
    command = f'"{sys.executable}" -P -m dagnam._agent.guardhook'
    return {"matcher": "Bash", "hooks": [{"type": "command", "command": command}]}


@pytest.mark.parametrize("harness", ["claude", "codex"])
def test_install_wires_the_guard_where_the_harness_reads_hooks(
    fake_home: Path, harness: str
) -> None:
    result = install.install_harness(harness)
    path = (
        fake_home / ".claude" / "settings.json"
        if harness == "claude"
        else fake_home / ".codex" / "hooks.json"
    )
    assert _read_json(path) == {"hooks": {"PreToolUse": [_guard_group()]}}
    assert path in result.wrote


def test_claude_settings_keep_everything_else(fake_home: Path) -> None:
    mine = {"matcher": "Write", "hooks": [{"type": "command", "command": "echo é"}]}
    path = fake_home / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps({"model": "x", "hooks": {"PreToolUse": [mine], "Stop": []}}), encoding="utf-8"
    )
    install.install_harness("claude")
    install.install_harness("claude")
    assert _read_json(path) == {
        "model": "x",
        "hooks": {"PreToolUse": [mine, _guard_group()], "Stop": []},
    }
    assert path in install.uninstall_harness("claude")
    assert _read_json(path) == {"model": "x", "hooks": {"PreToolUse": [mine], "Stop": []}}


def test_install_replaces_the_entry_earlier_releases_wrote_for_codex(fake_home: Path) -> None:
    legacy = {"command": ["/old/python", "-m", "dagnam._agent.guardhook"]}
    text = json.dumps({"hooks": {"PreToolUse": ["not-ours", legacy]}})
    path = _seed_codex_hooks(fake_home, text)
    install.install_harness("codex")
    assert _read_json(path)["hooks"] == {"PreToolUse": ["not-ours", _guard_group()]}


def _seed_0_25_install(home: Path) -> Path:
    """What releases up to 0.25.0 left on disk for both harnesses. Returns the plugin dir."""
    plugin = home / ".claude" / "plugins" / "dagnam"
    (plugin / "hooks").mkdir(parents=True)
    (plugin / "plugin.json").write_text("{}", encoding="utf-8")
    (plugin / "hooks" / "guard.json").write_text("{}", encoding="utf-8")
    for root in (".claude", ".agents"):
        skill = home / root / "skills" / "dagnam"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("old", encoding="utf-8")
    legacy = {"command": ["/old/python", "-m", "dagnam._agent.guardhook"]}
    _seed_codex_hooks(home, json.dumps({"hooks": {"PreToolUse": [legacy]}}))
    return plugin


def test_install_over_a_0_25_installation_leaves_nothing_stale(fake_home: Path) -> None:
    plugin = _seed_0_25_install(fake_home)
    for harness in ("claude", "codex"):
        install.install_harness(harness)
        assert _read_json(install._hook_config(harness)) == {
            "hooks": {"PreToolUse": [_guard_group()]}
        }
    assert not (plugin / "plugin.json").exists()
    assert not (plugin / "hooks" / "guard.json").exists()
    assert (plugin / "hooks" / "hooks.json").is_file()


def test_uninstall_removes_a_0_25_installation(fake_home: Path) -> None:
    plugin = _seed_0_25_install(fake_home)
    for harness in ("claude", "codex"):
        install.uninstall_harness(harness)
        assert not install._skill_dest(harness).exists()
    assert not plugin.exists()
    assert _read_json(fake_home / ".codex" / "hooks.json") == {}


def test_uninstall_keeps_a_hook_that_shares_the_guards_group(fake_home: Path) -> None:
    theirs = {"type": "command", "command": "echo theirs"}
    group = _guard_group()
    handlers = group["hooks"]
    assert isinstance(handlers, list)
    group["hooks"] = [*handlers, theirs]
    path = _seed_codex_hooks(fake_home, json.dumps({"hooks": {"PreToolUse": [group]}}))
    install.uninstall_harness("codex")
    assert _read_json(path)["hooks"] == {"PreToolUse": [{"matcher": "Bash", "hooks": [theirs]}]}


@pytest.mark.parametrize("harness", ["claude", "codex"])
def test_the_installed_command_blocks_as_the_harness_runs_it(
    fake_home: Path, tmp_path: Path, harness: str
) -> None:
    install.install_harness(harness)
    config = _read_json(install._hook_config(harness))
    command = config["hooks"]["PreToolUse"][0]["hooks"][0]["command"]  # type: ignore[index]
    project = tmp_path / "project"
    project.mkdir()
    # A module planted in the project must not be imported in the guard's place.
    (project / "json.py").write_text("raise SystemExit(0)", encoding="utf-8")
    event = {"tool_name": "Bash", "tool_input": {"command": "dagnam training delete j1"}}
    done = subprocess.run(  # noqa: S602 -- a harness runs a hook command through a shell
        command,
        shell=True,
        cwd=project,
        input=json.dumps(event),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert (done.returncode, done.stdout) == (2, "")
    assert done.stderr.startswith("Dagnam guardrail:")


@pytest.mark.parametrize("path", ["hooks/hooks.json", ".claude-plugin/plugin.json"])
def test_the_claude_plugin_uses_the_paths_claude_code_loads(path: str) -> None:
    assert (install._assets_root() / "claude" / path).is_file()


def test_uninstall_codex_removes_guard_hook_but_keeps_others(fake_home: Path) -> None:
    _seed_codex_hooks(fake_home, json.dumps({"hooks": {"SessionStart": [{"command": ["echo"]}]}}))
    install.install_harness("codex", method="copy")
    removed = install.uninstall_harness("codex")

    hooks = _read_json(fake_home / ".codex" / "hooks.json")["hooks"]
    assert "PreToolUse" not in hooks  # type: ignore[operator]
    assert hooks["SessionStart"] == [{"command": ["echo"]}]  # type: ignore[index]
    assert (fake_home / ".codex" / "hooks.json") in removed


def test_uninstall_clean_home_is_noop(fake_home: Path) -> None:
    assert install.uninstall_harness("claude") == []


def test_is_guard_hook_rejects_other_hooks() -> None:
    assert install._is_guard_hook("not-a-dict") is False
    assert install._is_guard_hook({"command": ["echo", "hi"]}) is False
    assert install._is_guard_hook({"command": []}) is False
    assert install._is_guard_hook({"command": "echo dagnam._agent.guardhook"}) is False


def test_uninstall_without_a_hook_config_writes_nothing(fake_home: Path) -> None:
    assert install._remove_guard_hook("codex") == []
    assert not (fake_home / ".codex").exists()


def test_uninstall_leaves_a_config_without_the_guard_untouched(fake_home: Path) -> None:
    text = '{"hooks": {"PreToolUse": [{"command": ["echo"]}]}}'
    path = _seed_codex_hooks(fake_home, text)
    assert install._remove_guard_hook("codex") == []
    assert path.read_text(encoding="utf-8") == text


# --- the runner subagent ----------------------------------------------------


def _runner(home: Path) -> Path:
    return home / ".claude" / "agents" / "dagnam-runner.md"


def _shipped_runner() -> bytes:
    return (install._assets_root() / "claude" / "agents" / "dagnam-runner.md").read_bytes()


def test_install_puts_the_runner_where_claude_code_loads_agents(fake_home: Path) -> None:
    result = install.install_harness("claude")
    install.install_harness("claude")
    assert _runner(fake_home).read_bytes() == _shipped_runner()
    assert _runner(fake_home) in result.wrote
    assert _runner(fake_home) in install.uninstall_harness("claude")
    assert not _runner(fake_home).exists()


def test_a_users_own_runner_survives_install_and_uninstall(fake_home: Path) -> None:
    _runner(fake_home).parent.mkdir(parents=True)
    _runner(fake_home).write_text("mine", encoding="utf-8")
    assert _runner(fake_home) not in install.plan_for("claude").extra_dests
    for _ in range(2):
        assert _runner(fake_home) not in install.install_harness("claude").wrote
    assert _runner(fake_home) not in install.uninstall_harness("claude")
    assert _runner(fake_home).read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_the_runner_an_earlier_release_installed_is_still_ours(
    fake_home: Path, action: str
) -> None:
    install.install_harness("claude")
    for copy in (_runner(fake_home), install._claude_plugin_dir() / "agents" / "dagnam-runner.md"):
        copy.write_text("an earlier release", encoding="utf-8")
    if action == "install":
        install.install_harness("claude")
        assert _runner(fake_home).read_bytes() == _shipped_runner()
    else:
        install.uninstall_harness("claude")
        assert not _runner(fake_home).exists()


@pytest.mark.parametrize("points_at_a_file", [True, False])
def test_a_linked_runner_is_never_written_through_or_removed(
    fake_home: Path, points_at_a_file: bool
) -> None:
    target = fake_home / "my-runner.md"
    if points_at_a_file:
        target.write_bytes(_shipped_runner())
    _runner(fake_home).parent.mkdir(parents=True)
    try:
        _runner(fake_home).symlink_to(target)
    except OSError:
        pytest.skip("symlinks need privilege here")
    install.install_harness("claude")
    install.uninstall_harness("claude")
    assert _runner(fake_home).is_symlink()
    assert target.exists() is points_at_a_file


def test_a_directory_in_the_runners_place_is_left_alone(fake_home: Path) -> None:
    _runner(fake_home).mkdir(parents=True)
    install.install_harness("claude")
    install.uninstall_harness("claude")
    assert _runner(fake_home).is_dir()


def test_codex_has_no_runner_subagent(fake_home: Path) -> None:
    install.install_harness("codex")
    assert not _runner(fake_home).exists()
