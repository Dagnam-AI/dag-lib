"""How ``dagnam._agent.install`` places the ``dagnam-runner`` subagent."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys
from typing import TYPE_CHECKING

import pytest

from dagnam._agent import install

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch

# Windows has no such modes and root ignores them: nothing to refuse there.
needs_modes = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX modes, not as root"
)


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


def _assert_installed_without_the_runner(result: install.InstallResult, home: Path) -> None:
    assert result.runner_error
    assert _runner(home) not in result.wrote
    assert (home / ".claude" / "skills" / "dagnam" / "SKILL.md").is_file()
    assert (install._claude_plugin_dir() / "agents" / "dagnam-runner.md").is_file()


def test_a_dangling_agents_link_does_not_stop_the_install(fake_home: Path) -> None:
    (fake_home / ".claude").mkdir()
    try:
        (fake_home / ".claude" / "agents").symlink_to(fake_home / "gone")
    except OSError:
        pytest.skip("symlinks need privilege here")
    result = install.install_harness("claude")
    _assert_installed_without_the_runner(result, fake_home)
    assert not (fake_home / "gone").exists()
    install.uninstall_harness("claude")
    assert not install._claude_plugin_dir().exists()


@needs_modes
@pytest.mark.parametrize("mode", [0o500, 0o000])
def test_an_agents_folder_it_cannot_use_does_not_stop_the_install(
    fake_home: Path, mode: int
) -> None:
    agents = _runner(fake_home).parent
    agents.mkdir(parents=True)
    agents.chmod(mode)
    try:
        install.plan_for("claude")
        result = install.install_harness("claude")
        _assert_installed_without_the_runner(result, fake_home)
        install.uninstall_harness("claude")
        assert not install._claude_plugin_dir().exists()
    finally:
        agents.chmod(0o700)
    assert os.listdir(agents) == []


@needs_modes
def test_a_read_only_runner_is_not_replaced(fake_home: Path) -> None:
    install.install_harness("claude")
    _runner(fake_home).chmod(0o444)
    result = install.install_harness("claude")
    _assert_installed_without_the_runner(result, fake_home)
    assert "read-only" in str(result.runner_error)


@needs_modes
def test_a_runner_that_cannot_be_removed_is_the_only_thing_left(fake_home: Path) -> None:
    install.install_harness("claude")
    agents = _runner(fake_home).parent
    agents.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            install.uninstall_harness("claude")
    finally:
        agents.chmod(0o700)
    assert _runner(fake_home).is_file()
    assert not install._claude_plugin_dir().exists()
    assert not install._skill_dest("claude").exists()


def test_a_cut_off_write_leaves_the_old_runner_and_no_leftovers(
    fake_home: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    install.install_harness("claude")
    replace = Path.replace

    def boom(self: Path, target: Path) -> Path:
        if Path(target).name == "dagnam-runner.md":
            raise OSError("disk full")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", boom)
    result = install.install_harness("claude")
    assert result.runner_error == "disk full"
    assert _runner(fake_home).read_bytes() == _shipped_runner()
    assert os.listdir(_runner(fake_home).parent) == ["dagnam-runner.md"]


@needs_modes
def test_the_runner_keeps_its_mode(fake_home: Path) -> None:
    install.install_harness("claude")
    _runner(fake_home).chmod(0o640)
    result = install.install_harness("claude")
    assert result.runner_error is None
    assert stat.S_IMODE(_runner(fake_home).stat().st_mode) == 0o640
