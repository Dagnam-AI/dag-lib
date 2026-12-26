"""The version operations exposed on ``dagnam.projects``."""

from __future__ import annotations

from unittest.mock import MagicMock

from dagnam import projects
from dagnam._core.client import DagnamClient
from dagnam.resources import project_versions


def _client(**overrides: object) -> MagicMock:
    client = MagicMock(spec=DagnamClient)
    client.configure_mock(**overrides)
    return client


def test_projects_exposes_the_version_functions() -> None:
    for name in project_versions.__all__:
        assert getattr(projects, name) is getattr(project_versions, name)


def test_list_versions_passes_the_cursor() -> None:
    c = _client(list_project_versions=MagicMock(return_value={"items": []}))
    projects.list_versions("p1", limit=5, cursor="c1", client=c)
    c.list_project_versions.assert_called_once_with("p1", limit=5, cursor="c1")
    projects.list_versions("p1", client=c)
    c.list_project_versions.assert_called_with("p1", limit=20)


def test_the_other_operations_delegate() -> None:
    c = _client()
    projects.get_version("p1", "v1", client=c)
    projects.compare_versions("p1", "va", "vb", client=c)
    projects.restore_version("p1", "v1", client=c)
    projects.delete_version("p1", "v1", client=c)
    projects.latest_version("p1", client=c)
    c.get_project_version.assert_called_once_with("p1", "v1")
    c.compare_project_versions.assert_called_once_with("p1", "va", "vb")
    c.restore_project_version.assert_called_once_with("p1", "v1")
    c.delete_project_version.assert_called_once_with("p1", "v1")
    c.get_latest_project_version.assert_called_once_with("p1")
