"""A run adopts a lost upload only when the listing's own row proves it is that one."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from tests.audit._platform import FakePlatform

from dagnam._core.exceptions import APIError
from dagnam._types import JsonObject
from dagnam.audit.state import AuditState
from dagnam.audit.steps import StepContext
from dagnam.audit.steps_data import upload


def _without(page: JsonObject, field: str) -> JsonObject:
    items = page["items"]
    assert isinstance(items, list)
    return {
        **page,
        "items": [{k: v for k, v in r.items() if k != field} for r in items if isinstance(r, dict)],
    }


class TestAdoptionChecksTheRows:
    """A run finds its lost upload by the directory's key, then proves it is the file.

    The key names the candidate, and survives a rescan that rewrites the rows: adopting on the key
    alone would train the student on the rows of the run that was lost.
    """

    def _lost(self, make_ctx: Callable[..., StepContext], platform: FakePlatform) -> StepContext:
        platform.lost_uploads = 1
        with pytest.raises(APIError):
            upload(AuditState(project_id="proj-1", project_nonce="nonce-a"), make_ctx())
        return make_ctx(floor=0.5)

    def test_the_lost_upload_of_the_same_file_is_adopted(
        self, make_ctx: Callable[..., StepContext], platform: FakePlatform
    ) -> None:
        ctx = self._lost(make_ctx, platform)

        assert (
            ctx.step(
                upload(AuditState(project_id="proj-1", project_nonce="nonce-a"), ctx)
            ).dataset_id
            == "ds-1"
        )
        assert len(platform.uploads) == 1

    def test_rows_rewritten_since_are_uploaded_afresh_and_said_so(
        self,
        make_ctx: Callable[..., StepContext],
        platform: FakePlatform,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        ctx = self._lost(make_ctx, platform)
        platform.dataset_sizes["ds-1"] += 1  # the lost upload holds other rows than the file now

        with caplog.at_level("WARNING", logger="dagnam.audit"):
            step = ctx.step(upload(AuditState(project_id="proj-1", project_nonce="nonce-a"), ctx))

        assert step.dataset_id == "ds-2"
        assert len(platform.uploads) == 2
        assert "ds-1" in caplog.text
        assert "holds other rows" in caplog.text

    @pytest.mark.parametrize(
        "case",
        [
            "another owner",
            "no owner on the row",
            "no owner on the project",
            "no owner anywhere",
            "no project",
        ],
    )
    def test_a_dataset_that_is_not_the_projects_owners_is_not_adopted(
        self,
        make_ctx: Callable[..., StepContext],
        platform: FakePlatform,
        monkeypatch: pytest.MonkeyPatch,
        case: str,
    ) -> None:
        """The key sits in the description of a private upload, but anyone can copy a description."""
        ctx = self._lost(make_ctx, platform)
        state = AuditState(project_id="proj-1", project_nonce="nonce-a")
        real = platform.list_datasets
        if case == "another owner":  # the project's owner is not the row's
            monkeypatch.setattr(platform, "get_project", lambda _id: {"owner_id": "somebody-else"})
        elif case == "no owner on the row":
            monkeypatch.setattr(
                platform, "list_datasets", lambda **kw: _without(real(**kw), "owner_id")
            )
        elif case == "no owner on the project":
            monkeypatch.setattr(platform, "get_project", lambda project_id: {"id": project_id})
        elif case == "no owner anywhere":  # None is not a match for None
            platform.omit_provenance = True
        else:
            state.project_id = None

        assert ctx.step(upload(state, ctx)).dataset_id == "ds-2"

    def test_a_project_read_that_is_not_a_project_is_named_and_fails_closed(
        self,
        make_ctx: Callable[..., StepContext],
        platform: FakePlatform,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A non-JSON 200 used to end the run in the generic backstop; now it uploads afresh."""
        ctx = self._lost(make_ctx, platform)

        def not_a_project(_project_id: str) -> JsonObject:
            raise TypeError("Expected JSON object, got str")

        monkeypatch.setattr(platform, "get_project", not_a_project)

        with caplog.at_level("WARNING", logger="dagnam.audit"):
            step = ctx.step(upload(AuditState(project_id="proj-1", project_nonce="nonce-a"), ctx))

        assert step.dataset_id == "ds-2"
        assert "was not a project" in caplog.text
