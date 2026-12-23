"""The walk of the owner's projects is stable, or it answers nothing and nothing is deleted."""

from __future__ import annotations

from collections.abc import Mapping
import itertools
from pathlib import Path

import pytest
from tests.audit._cleanup import FakeCleanup, as_cleanup_client
from tests.audit._recorded import recorded_state

from dagnam._core.exceptions import ArchitectureVersionNotFoundError
from dagnam._types import JsonArray, JsonObject
from dagnam.audit.cleanup import delete_unpublished, receipt_rows
from dagnam.audit.cleanup_project_walk import datasets_in_other_projects
from dagnam.audit.receipt_rows import exit_status
from dagnam.audit.secrets import SecretStore
from dagnam.audit.state import load_state, save_state


@pytest.fixture
def platform() -> FakeCleanup:
    return FakeCleanup(
        deployment=["dep-1", "dep-2"],
        model=["mv-1", "mv-2"],
        job=["job-1", "job-2"],
        dataset=["ds-1", "ds-2"],
        project=["proj-1"],
    )


@pytest.fixture
def local(audit_dir: Path) -> Path:
    save_state(audit_dir, recorded_state())
    SecretStore(audit_dir).store("w1/head_tune", "dk-secret")
    return audit_dir


def _statuses(receipt: Mapping[str, object]) -> dict[tuple[str, str], str]:
    return {(str(x["kind"]), str(x["id"])): str(x["status"]) for x in receipt_rows(receipt)}


def _exit(receipt: Mapping[str, object]) -> int:
    return exit_status(receipt_rows(receipt), receipt.get("audit_status"), verb="delete")


def test_a_project_touched_during_the_walk_is_not_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The platform lists by last update unless told otherwise: touching a project mid-walk
    moves it across the page boundary. Oldest-first listing is stable under updates."""
    platform = FakeCleanup()
    created = [f"p{i}" for i in range(150)]
    recent_first = list(reversed(created))
    touched = False
    asked: list[dict[str, str | int]] = []

    def list_projects(**params: str | int) -> JsonObject:
        nonlocal touched
        asked.append(params)
        stable = params.get("sort_by") == "created_at" and params.get("order") == "asc"
        order = created if stable else recent_first
        page, limit = int(params.get("cursor", 1)), int(params["limit"])
        items: JsonArray = [{"id": i} for i in order[(page - 1) * limit : page * limit]]
        if page == 1 and not touched:  # the oldest project is updated while the walk runs
            touched = True
            recent_first.remove("p0")
            recent_first.insert(0, "p0")
        return {"items": items, "next_cursor": "2" if page == 1 else None, "total": 150}

    monkeypatch.setattr(platform, "list_projects", list_projects)
    platform.project_datasets = {"p0": {"training": [{"id": "ds-oldest"}]}}

    found = datasets_in_other_projects(as_cleanup_client(platform), None)

    assert "ds-oldest" in found
    assert all(p.get("sort_by") == "created_at" and p.get("order") == "asc" for p in asked)


@pytest.mark.parametrize(
    "totals", [[3, 2], [2, 2, 3, 3]], ids=["a project went between pages", "one came after"]
)
def test_a_total_that_moves_during_the_walk_raises_so_the_dataset_is_kept(
    monkeypatch: pytest.MonkeyPatch, totals: list[int]
) -> None:
    """Two pages, then both read again: a count that changed means one may have been missed."""
    platform = FakeCleanup()
    reads = iter(totals)

    def list_projects(**params: str | int) -> JsonObject:
        page = str(params.get("cursor", 1))
        following = "2" if page == "1" else None
        return {"items": [{"id": f"p{page}"}], "next_cursor": following, "total": next(reads)}

    monkeypatch.setattr(platform, "list_projects", list_projects)

    with pytest.raises(TypeError, match="changed while they were being listed"):
        datasets_in_other_projects(as_cleanup_client(platform), None)


def test_a_restore_and_a_delete_between_the_two_lists_raises(
    monkeypatch: pytest.MonkeyPatch, platform: FakeCleanup
) -> None:
    """One project restored and another deleted leaves both counts as they were, and the
    restored one in neither list that was read."""
    live, gone = ["p-other"], ["p-holds-it"]
    swapped = False

    def page(ids: list[str]) -> JsonObject:
        items: JsonArray = [{"id": i} for i in ids]
        return {"items": items, "next_cursor": None, "total": len(ids)}

    def list_projects(**_params: str | int) -> JsonObject:
        return page(live)

    def list_deleted(*, limit: int | None = None, cursor: str | None = None) -> JsonObject:
        nonlocal swapped
        if not swapped:
            swapped = True
            live[:], gone[:] = gone[:], live[:]
        return page(gone)

    monkeypatch.setattr(platform, "list_projects", list_projects)
    monkeypatch.setattr(platform, "list_deleted_projects", list_deleted)

    with pytest.raises(TypeError, match="changed while they were being listed"):
        datasets_in_other_projects(as_cleanup_client(platform), None)


def test_a_project_entry_that_is_not_an_object_raises(
    monkeypatch: pytest.MonkeyPatch, platform: FakeCleanup
) -> None:
    def list_projects(**_params: str | int) -> JsonObject:
        return {"items": ["p1"], "next_cursor": None, "total": 1}

    monkeypatch.setattr(platform, "list_projects", list_projects)

    with pytest.raises(TypeError, match="not an object"):
        datasets_in_other_projects(as_cleanup_client(platform), None)


def test_an_unstable_walk_deletes_nothing(
    local: Path, platform: FakeCleanup, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = itertools.count()  # every read finds one more project

    def list_projects(**_params: str | int) -> JsonObject:
        return {"items": [], "next_cursor": None, "total": next(reads)}

    monkeypatch.setattr(platform, "list_projects", list_projects)

    receipt = delete_unpublished(local, as_cleanup_client(platform), load_state(local))

    assert _statuses(receipt)[("dataset", "ds-1")] == "blocked"
    assert ("delete_dataset", "ds-1") not in platform.call_log
    assert _exit(receipt) == 1


def test_a_dataset_a_deleted_project_still_links_is_kept(
    local: Path, platform: FakeCleanup
) -> None:
    """A restore would bring the link back, so the dataset is not this audit's to delete."""
    platform.deleted_projects = {"gone-1": ["ds-1"]}

    receipt = delete_unpublished(local, as_cleanup_client(platform), load_state(local))

    assert _statuses(receipt)[("dataset", "ds-1")] == "kept"
    assert ("delete_dataset", "ds-1") not in platform.call_log
    assert ("delete_dataset", "ds-2") in platform.call_log


def test_the_directory_s_own_deleted_project_holds_nothing(platform: FakeCleanup) -> None:
    platform.deleted_projects = {"proj-1": ["ds-1"], "gone-1": ["ds-2"]}

    assert datasets_in_other_projects(as_cleanup_client(platform), "proj-1") == {"ds-2"}


def test_every_page_of_the_deleted_list_is_read(
    monkeypatch: pytest.MonkeyPatch, platform: FakeCleanup
) -> None:
    asked: list[str | None] = []

    def list_deleted(*, limit: int | None = None, cursor: str | None = None) -> JsonObject:
        asked.append(cursor)
        following = "2" if cursor is None else None
        return {"items": [{"id": f"gone-{cursor}"}], "next_cursor": following, "total": 2}

    monkeypatch.setattr(platform, "list_deleted_projects", list_deleted)
    platform.project_datasets = {"gone-2": {"training": [{"id": "ds-far"}]}}

    assert datasets_in_other_projects(as_cleanup_client(platform), None) == {"ds-far"}
    assert asked == [None, "2", None, "2"]


@pytest.mark.parametrize(
    "answer",
    [ArchitectureVersionNotFoundError("unknown"), {"items": [], "total": 0}],
    ids=["not found", "no next_cursor"],
)
def test_a_deleted_list_that_cannot_be_read_keeps_the_dataset(
    monkeypatch: pytest.MonkeyPatch,
    local: Path,
    platform: FakeCleanup,
    answer: Exception | JsonObject,
) -> None:
    def list_deleted(*, limit: int | None = None, cursor: str | None = None) -> JsonObject:
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(platform, "list_deleted_projects", list_deleted)

    receipt = delete_unpublished(local, as_cleanup_client(platform), load_state(local))

    assert _statuses(receipt)[("dataset", "ds-1")] == "blocked"
    assert ("delete_dataset", "ds-1") not in platform.call_log
