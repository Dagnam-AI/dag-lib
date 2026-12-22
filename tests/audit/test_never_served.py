"""Only an endpoint that never served is deleted."""

from __future__ import annotations

import pytest
from tests.audit._cleanup import FakeCleanup

from dagnam._types import JsonObject
from dagnam.audit.never_served import delete_never_served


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
        {"items": []},
        {"items": [{"is_active": False}], "next_cursor": "c2"},
        {"items": ["rev-1"]},
        {"items": [{"status": "deploying"}]},
        {"items": [{"is_active": False, "status": "superseded"}]},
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
