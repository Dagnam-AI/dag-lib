"""What an error says about a request the platform may have carried out."""

from __future__ import annotations

import pytest

from dagnam._core.client.deployment_notes import note_unconfirmed_rotation
from dagnam._core.exceptions import APIError, DagnamError


def _lost() -> DagnamError:
    error = DagnamError("lost")
    error.after_unanswered = True
    return error


@pytest.mark.parametrize(
    ("error", "noted"),
    [
        (APIError(0, "no answer"), True),
        (APIError(502, "bad gateway"), True),
        (APIError(403, "refused"), False),
        (_lost(), True),
        (DagnamError("refused"), False),
    ],
)
def test_only_an_open_outcome_is_noted(error: DagnamError, noted: bool) -> None:
    note_unconfirmed_rotation(error, "d1")
    assert bool(getattr(error, "__notes__", [])) is noted
