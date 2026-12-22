"""Compute choices on the training API."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dagnam._core.client import DagnamClient

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker


def test_options_are_posted_and_returned_untouched(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    answer = {"default": None, "options": [], "nothing_fits": "Too large"}
    path = "/v2/training/compute-options"
    rmock.post("https://api.test" + path, json=answer)
    assert client.training_compute_options({"project_id": "p"}) == answer
