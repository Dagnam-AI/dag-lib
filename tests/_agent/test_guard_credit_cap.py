"""The guard asks before a deployment's credit limit is changed: it is what bounds the spend."""

from __future__ import annotations

import pytest

from dagnam._agent import guardhook


@pytest.mark.parametrize(
    "command",
    [
        "dagnam deployments update d1 --no-max-credits",
        "dagnam deployments update d1 --name x --max-credits 900",
        "python -c \"import dagnam; dagnam.deployments.update('d1', clear_max_credits=True)\"",
        "python -c \"import dagnam; c.update_deployment(d, {'max_credits': None})\"",
    ],
)
def test_changing_a_credit_limit_needs_a_yes(command: str) -> None:
    assert guardhook._blocked(command)
    assert not guardhook._blocked(f"DAGNAM_CONFIRM=1 {command}")


@pytest.mark.parametrize(
    "command",
    [
        "dagnam deployments update d1 --name x",
        "python -c \"import dagnam; dagnam.deployments.update('d1', name='x')\"",
    ],
)
def test_a_rename_stays_free(command: str) -> None:
    assert not guardhook._blocked(command)
