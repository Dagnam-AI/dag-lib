"""Wire: a deployment create names its credit limit only when given (sync client)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dagnam._core.client import DagnamClient

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

CREATE = "https://api.test/v2/deployments/from-model-version"
CREATED = {"id": "dep-1", "api_key": "dk", "secret_redacted": False}


@pytest.mark.parametrize(("cap", "sent"), [(None, False), (500, True)])
def test_a_create_names_the_credit_cap_only_when_given(
    client: DagnamClient, rmock: RequestsMocker, cap: int | None, sent: bool
) -> None:
    rmock.post(CREATE, json=CREATED)
    client.deploy_model_version("mv", name="n", project_id="p", max_credits=cap)
    body = rmock.last_request.json()
    assert ("max_credits" in body) is sent
    assert body.get("max_credits") == cap
