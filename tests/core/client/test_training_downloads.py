"""Reading the code a training run was made with: ``GET /v2/training/jobs/{id}/code``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import TrainingJobNotFoundError

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

CODE = "https://api.test/v2/training/jobs/j1/code"
PACKAGE = {"files": [{"name": "train.py", "content": "x = 1\n"}], "ir": {"nodes": []}}


def test_training_code_is_returned_untouched(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(CODE, json=PACKAGE)
    assert client.get_training_code("j1") == PACKAGE
    assert rmock.call_count == 1


def test_training_code_404_is_job_not_found(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(
        CODE,
        status_code=404,
        json={"code": "not_found", "title": "Not found"},
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(TrainingJobNotFoundError):
        client.get_training_code("j1")
