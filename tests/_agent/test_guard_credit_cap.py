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
        # built first
        "python -c \"import dagnam; p={'max_credits':None}; c.update_deployment('d1', p)\"",
        "python -c \"import dagnam; kw={'clear_max_credits':True}; dagnam.deployments.update('d1', **kw)\"",
        "python -c \"import dagnam; c.update_deployment('d1', body)\"",
        "python -c \"import dagnam; c.update_deployment('d1', {'name': 'x', **extra})\"",
        'python -c "import dagnam; map(dagnam.deployments.update, ids)"',
        # a name that reads as the end of the call once the quotes are gone
        "python -c \"import dagnam; dagnam.deployments.update('d1', name='a)', max_credits=5)\"",
        "python -c \"import dagnam; dagnam.deployments.update('d1', name='a);', **kw)\"",
        "python -c \"from dagnam import deployments as d; d.update('d1', name='a)', **kw)\"",
        # under another name
        "python -c \"from dagnam import deployments as d; d.update('d1', clear_max_credits=True)\"",
        "python -c \"import dagnam.resources.deployments as d; d.update('d1', max_credits=5)\"",
        # arguments the text does not show
        "dagnam deployments update d1 $FLAGS",
        'dagnam deployments update d1 "${args[@]}"',
        "dagnam deployments update d1 `cat flags`",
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
        'python -c "import dagnam; dagnam.deployments.update(dep_id, name=new_name)"',
        "python -c \"import dagnam; c.update_deployment('d1', {'name': 'My app'})\"",
        "python -c \"from dagnam import deployments as d; d.update('d1', name='x')\"",
        'python -c "from dagnam import deployments as d; d.list()"',
        'python -c \'import dagnam; dagnam.deployments.update("d1", name="x")\'',
        'python -c "import dagnam; dagnam.deployments.update(\\"d1\\", name=\\"x\\")"',
        "dagnam deployments update d1 --name x; echo $?",
    ],
)
def test_a_rename_stays_free(command: str) -> None:
    assert not guardhook._blocked(command)
