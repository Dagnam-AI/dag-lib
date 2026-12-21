"""The API v2 path builder and the client's name."""

from __future__ import annotations

from importlib import metadata

import pytest

from dagnam._core import wire


def test_a_path_is_the_base_plus_the_template() -> None:
    assert wire.v2("/datasets") == "/v2/datasets"
    assert wire.v2("/datasets/{dataset_id}/files/{name}", dataset_id="d1", name="a") == (
        "/v2/datasets/d1/files/a"
    )


def test_every_segment_is_percent_encoded() -> None:
    assert wire.v2("/x/{a}", a="a/b?c#d") == "/v2/x/a%2Fb%3Fc%23d"
    assert wire.v2("/x/{a}", a="../me") == "/v2/x/..%2Fme"


def test_a_segment_may_be_any_object() -> None:
    assert wire.v2("/x/{n}", n=7) == "/v2/x/7"


def test_a_missing_or_surplus_segment_is_a_programming_error() -> None:
    with pytest.raises(KeyError, match="id"):
        wire.v2("/x/{id}")
    with pytest.raises(ValueError, match="unused path segments: extra"):
        wire.v2("/x/{id}", id="1", extra="2")


@pytest.mark.parametrize("segment", ["", ".", ".."], ids=["empty", "dot", "dotdot"])
def test_a_segment_that_would_change_the_route_is_refused(segment: str) -> None:
    with pytest.raises(ValueError, match="path segment"):
        wire.v2("/x/{id}", id=segment)


def test_the_user_agent_names_the_installed_version() -> None:
    assert f"dagnam/{metadata.version('dagnam')}" == wire.USER_AGENT


def test_the_user_agent_survives_a_missing_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_name: str) -> str:
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(wire.metadata, "version", missing)
    assert wire.installed_version() == "unknown"


def test_the_constants() -> None:
    assert (wire.API_BASE, wire.BUILD_PATH, wire.PROBLEM_JSON) == (
        "/v2",
        "/health/build",
        "application/problem+json",
    )
