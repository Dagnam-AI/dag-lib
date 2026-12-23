"""Detect installed agent harnesses and wire the Dagnam skill into each.

Pure logic: returns dataclasses describing planned/performed actions; it never prints
or prompts (``dagnam.cli.agent`` owns presentation). It must not import ``dagnam.cli``;
the installed version is read via ``importlib.metadata``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import sys
from typing import cast

Harness = str  # "claude" | "codex"

# The guard hook must run under the SAME interpreter that has ``dagnam``
# installed. A bare ``python`` on PATH may resolve to a different interpreter
# (pipx / uv-tool / venv installs), where ``-m dagnam._agent.guardhook`` raises
# ModuleNotFoundError and the guard never runs. Pin ``sys.executable``.
_GUARD_MODULE = "dagnam._agent.guardhook"


def _guard_command() -> str:
    """The guard's shell command, the same for both harnesses.

    Double-quoted so an interpreter path with spaces survives the shell. ``-P`` keeps the
    project directory, where the hook runs, off ``sys.path``.
    """
    return f'"{sys.executable}" -P -m {_GUARD_MODULE}'


def _is_guard_hook(hook: object) -> bool:
    """True if ``hook`` runs our guard.

    Matches whatever interpreter it was written with, and the argument list earlier releases
    wrote for Codex, so re-install replaces it and uninstall finds it.
    """
    if not isinstance(hook, dict):
        return False
    command = cast("dict[str, object]", hook).get("command")
    if isinstance(command, list):
        return cast("list[object]", command)[-1:] == [_GUARD_MODULE]
    return isinstance(command, str) and command.endswith(f"-m {_GUARD_MODULE}")


@dataclass(frozen=True)
class InstallPlan:
    """What ``install_harness`` will write for one harness (no side effects)."""

    harness: Harness
    skill_dest: Path
    extra_dests: tuple[Path, ...] = ()


@dataclass
class InstallResult:
    """What ``install_harness`` actually wrote for one harness."""

    harness: Harness
    skill_dest: Path
    method: str  # "symlink" | "copy"
    wrote: list[Path] = field(default_factory=list)


def _home() -> Path:
    return Path.home()


def _assets_root() -> Path:
    """Filesystem path to the bundled ``dagnam/_agent`` assets (works post-pip-install)."""
    return Path(str(resources.files("dagnam._agent")))


def package_version() -> str:
    """Installed dagnam version, falling back to the in-tree value for source checkouts."""
    try:
        return version("dagnam")
    except PackageNotFoundError:
        from dagnam import __version__

        return __version__


def detect_harnesses() -> list[Harness]:
    """Return installed harnesses in stable order. Claude -> ~/.claude; Codex -> ~/.codex or ~/.agents."""
    home = _home()
    found: list[Harness] = []
    if (home / ".claude").exists():
        found.append("claude")
    if (home / ".codex").exists() or (home / ".agents").exists():
        found.append("codex")
    return found


def _skill_dest(harness: Harness) -> Path:
    home = _home()
    if harness == "claude":
        return home / ".claude" / "skills" / "dagnam"
    return home / ".agents" / "skills" / "dagnam"  # codex


def _claude_plugin_dir() -> Path:
    return _home() / ".claude" / "plugins" / "dagnam"


def plan_for(harness: Harness) -> InstallPlan:
    """Describe the install destinations for a harness without writing anything."""
    extra: tuple[Path, ...] = (_hook_config(harness),)
    if harness == "claude":
        extra = (_claude_plugin_dir(), *extra)
    return InstallPlan(harness=harness, skill_dest=_skill_dest(harness), extra_dests=extra)


def _remove_dest(dest: Path) -> bool:
    """Remove ``dest`` whether it is a symlink or a real directory. Returns True if removed."""
    if dest.is_symlink():
        dest.unlink()
        return True
    if dest.exists():
        shutil.rmtree(dest)
        return True
    return False


def _try_symlink(dest: Path, src: Path) -> bool:
    """Attempt a directory symlink; return False on OSError (e.g. unprivileged Windows)."""
    try:
        dest.symlink_to(src, target_is_directory=True)
    except OSError:
        return False
    return True


def _copy_tree(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def _place_skill(method: str, dest: Path) -> str:
    """Copy or symlink the bundled ``skill/`` into ``dest``. Returns the method used."""
    src = _assets_root() / "skill"
    _remove_dest(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if method == "symlink" and _try_symlink(dest, src):
        return "symlink"
    _copy_tree(src, dest)
    return "copy"


def _stamp_version(path: Path, key: str = "version") -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data[key] = package_version()
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _hook_config(harness: Harness) -> Path:
    """The user file each harness reads hooks from."""
    if harness == "claude":
        return _home() / ".claude" / "settings.json"
    return _home() / ".codex" / "hooks.json"


def _read_hook_config(path: Path) -> tuple[dict[str, object], dict[str, object], list[object]]:
    """``path`` as (the whole file, its ``hooks``, its ``PreToolUse``); empty if there is none.

    Raises ``ValueError`` for any other content: it is the user's file and is never replaced.
    """
    data: object = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            data = None
    if isinstance(data, dict):
        config = cast("dict[str, object]", data)
        hooks = config.setdefault("hooks", {})
        if isinstance(hooks, dict):
            events = cast("dict[str, object]", hooks)
            pre = events.setdefault("PreToolUse", [])
            if isinstance(pre, list):
                return config, events, cast("list[object]", pre)
    raise ValueError(
        f"{path} is not a hook configuration this can read, so the Dagnam guard was not added. "
        "Fix the file and run `dagnam agent install` again."
    )


def _without_guard(groups: list[object]) -> list[object]:
    """``PreToolUse`` without our guard; every other hook stays, also one sharing its group."""
    kept: list[object] = []
    for group in groups:
        if _is_guard_hook(group):  # the bare entry earlier releases wrote for Codex
            continue
        if isinstance(group, dict):
            entry = cast("dict[str, object]", group)
            handlers = entry.get("hooks")
            if isinstance(handlers, list):
                before = cast("list[object]", handlers)
                rest = [hook for hook in before if not _is_guard_hook(hook)]
                if len(rest) != len(before):
                    if rest:
                        kept.append({**entry, "hooks": rest})
                    continue
        kept.append(cast("object", group))
    return kept


def _write_hook_config(path: Path, config: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _add_guard_hook(harness: Harness) -> Path:
    """Put the guard in the harness's hook config, once, keeping every other setting."""
    path = _hook_config(harness)
    config, hooks, pre = _read_hook_config(path)
    handler = {"type": "command", "command": _guard_command()}
    hooks["PreToolUse"] = [*_without_guard(pre), {"matcher": "Bash", "hooks": [handler]}]
    _write_hook_config(path, config)
    return path


def _remove_guard_hook(harness: Harness) -> list[Path]:
    """Take the guard out of the harness's hook config; returns the file if it changed.

    So an uninstall does not leave a hook firing against a module that is about to go.
    """
    path = _hook_config(harness)
    try:
        config, hooks, pre = _read_hook_config(path)
    except ValueError:
        return []
    kept = _without_guard(pre)
    if kept == pre:
        return []
    hooks["PreToolUse"] = kept
    _write_hook_config(path, config)
    return [path]


def _install_codex_extras(wrote: list[Path]) -> None:
    """Place + version-stamp the Codex skill metadata."""
    dest_agents = _skill_dest("codex") / "agents"
    dest_agents.mkdir(parents=True, exist_ok=True)
    src_yaml = _assets_root() / "codex" / "agents" / "openai.yaml"
    yaml_text = src_yaml.read_text(encoding="utf-8").replace(
        "version: 0.0.0", f"version: {package_version()}"
    )
    yaml_path = dest_agents / "openai.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    wrote.append(yaml_path)


def install_harness(harness: Harness, *, method: str = "copy") -> InstallResult:
    """Install the skill, the adapter files and the guard hook for one harness. Idempotent.

    Raises ``ValueError``, with nothing installed, if the harness's hook config cannot be read.
    """
    config = _add_guard_hook(harness)  # first, so a refusal leaves nothing half installed
    dest = _skill_dest(harness)
    used = _place_skill(method, dest)
    wrote = [config, dest]
    if harness == "claude":
        plugin_dir = _claude_plugin_dir()
        _copy_tree(_assets_root() / "claude", plugin_dir)
        _stamp_version(plugin_dir / ".claude-plugin" / "plugin.json")
        _stamp_claude_guard_interpreter(plugin_dir / "hooks" / "hooks.json")
        wrote.append(plugin_dir)
    else:  # codex
        _install_codex_extras(wrote)
    return InstallResult(harness=harness, skill_dest=dest, method=used, wrote=wrote)


def _stamp_claude_guard_interpreter(guard_path: Path) -> None:
    """Pin the copied plugin's guard hook to the current interpreter.

    The bundled asset runs whatever ``python`` is on PATH (the marketplace install has nothing
    better); this copy uses the same command as the user's hook config.
    """
    data = json.loads(guard_path.read_text(encoding="utf-8"))
    data["hooks"]["PreToolUse"][0]["hooks"][0]["command"] = _guard_command()
    guard_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def uninstall_harness(harness: Harness) -> list[Path]:
    """Remove what ``install_harness`` wrote for a harness. Returns removed paths. Idempotent."""
    removed: list[Path] = []
    dest = _skill_dest(harness)
    if _remove_dest(dest):
        removed.append(dest)
    if harness == "claude":
        plugin_dir = _claude_plugin_dir()
        if plugin_dir.exists():
            shutil.rmtree(plugin_dir)
            removed.append(plugin_dir)
    removed.extend(_remove_guard_hook(harness))
    return removed
