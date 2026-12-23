"""Only an endpoint that never served is deleted."""

from __future__ import annotations

import pytest
from tests.audit._cleanup import FakeCleanup

from dagnam._core.exceptions import APIError, DeploymentNotFoundError
from dagnam._types import JsonObject
from dagnam.audit.never_served import (
    PAUSE_READS,
    PAUSE_UNCONFIRMED,
    delete_never_served,
    pause_unconfirmed,
)


@pytest.mark.parametrize(
    ("status", "served", "deleted"),
    [
        ("deploying", False, True),
        ("not_provisioned", False, True),
        ("deploying", True, False),
        ("running", False, False),
        ("failed", False, False),
    ],
)
def test_only_a_first_rollout_is_deleted(status: str, served: bool, deleted: bool) -> None:
    platform = FakeCleanup(deployment=["d1"])
    platform.statuses = {"d1": status}
    platform.served = {"d1"} if served else set()

    assert delete_never_served(platform, "d1") is deleted
    assert (platform.present["deployment"] == set()) is deleted


def test_a_revision_list_that_cannot_be_read_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = FakeCleanup(deployment=["d1"])
    platform.statuses = {"d1": "deploying"}

    def shapeless(_deployment_id: str) -> JsonObject:
        return {}

    monkeypatch.setattr(platform, "get_deployment_revisions", shapeless)

    assert delete_never_served(platform, "d1") is False
    assert platform.present["deployment"] == {"d1"}


@pytest.mark.parametrize(
    "page",
    [
        {"items": [], "next_cursor": None},
        {"items": [{"is_active": False, "status": "pending"}], "next_cursor": "c2"},
        {"items": [{"is_active": False, "status": "pending"}]},
        {"items": ["rev-1"], "next_cursor": None},
        {"items": [{"status": "pending"}], "next_cursor": None},
        {"items": [{"is_active": False}], "next_cursor": None},
        {"items": [{"is_active": False, "status": "ready"}], "next_cursor": None},
        {"items": [{"is_active": False, "status": "superseded"}], "next_cursor": None},
    ],
)
def test_a_list_not_read_whole_and_clear_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch, page: JsonObject
) -> None:
    platform = FakeCleanup(deployment=["d1"])
    platform.statuses = {"d1": "deploying"}

    def answer(_deployment_id: str) -> JsonObject:
        return page

    monkeypatch.setattr(platform, "get_deployment_revisions", answer)

    assert delete_never_served(platform, "d1") is False
    assert platform.present["deployment"] == {"d1"}


def test_a_pause_is_finished_only_when_the_endpoint_reads_off() -> None:
    platform = FakeCleanup(deployment=["d1"])
    platform.statuses = {"d1": "paused"}
    assert pause_unconfirmed(platform, "d1", _no_wait) is None

    platform.statuses = {"d1": "running"}
    waits: list[float] = []
    assert pause_unconfirmed(platform, "d1", waits.append) == PAUSE_UNCONFIRMED
    assert len(waits) == PAUSE_READS - 1


def test_an_endpoint_gone_after_a_pause_is_said_gone_and_not_paused() -> None:
    with pytest.raises(DeploymentNotFoundError):
        pause_unconfirmed(FakeCleanup(), "d1", _no_wait)


def test_a_pause_nobody_can_read_back_is_unconfirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    platform = FakeCleanup(deployment=["d1"])

    def down(_deployment_id: str) -> JsonObject:
        raise APIError(503, "down")

    monkeypatch.setattr(platform, "get_deployment", down)
    assert pause_unconfirmed(platform, "d1", _no_wait) == PAUSE_UNCONFIRMED


def _no_wait(_seconds: float) -> None:
    return None
