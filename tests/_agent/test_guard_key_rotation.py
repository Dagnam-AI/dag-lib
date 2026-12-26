"""The guard asks before a deployment key is replaced, by command or from Python."""

from __future__ import annotations

import pytest

from dagnam._agent import guardhook


@pytest.mark.parametrize(
    "command",
    [
        "dagnam deployments rotate-key d1",
        "dagnam deployments rotate-key d1 --revoke-previous",
        "python -c \"import dagnam; dagnam.deployments.rotate_key('d1', revoke_previous=True)\"",
        'python -c "import dagnam; c.rotate_deployment_key(d)"',
        "python -c \"from dagnam import deployments as d; d.rotate_key('d1', revoke_previous=True)\"",
    ],
)
def test_replacing_a_key_needs_a_yes(command: str) -> None:
    assert guardhook._blocked(command)
    assert not guardhook._blocked(f"DAGNAM_CONFIRM=1 {command}")
