"""Wire: rotating a deployment key, and ending the old one at once (sync client)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dagnam._core.client import DagnamClient

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

ROTATE = "https://api.test/v2/deployments/d1/rotate-key"


@pytest.mark.parametrize(("revoke", "body"), [(False, None), (True, {"revoke_previous": True})])
def test_the_body_is_sent_only_to_end_the_old_key(
    client: DagnamClient, rmock: RequestsMocker, revoke: bool, body: dict[str, bool] | None
) -> None:
    rmock.post(ROTATE, json={"key_prefix": "p", "api_key": "k"})
    client.rotate_deployment_key("d1", revoke_previous=revoke)
    sent = rmock.last_request
    assert (sent.json() if sent.body else None) == body
    assert rmock.call_count == 1
