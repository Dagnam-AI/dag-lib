"""Wire: rotating a deployment key, and ending the old one at once (sync client)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import requests as requests_lib

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError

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


def test_an_unanswered_rotation_says_the_key_may_have_been_replaced(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(ROTATE, exc=requests_lib.ConnectionError("lost"))
    with pytest.raises(APIError) as said:
        client.rotate_deployment_key("d1")
    note = " ".join(said.value.__notes__)
    assert "The key may already have been replaced" in note
    assert "only one previous key is kept" in note
    assert "dagnam deployments get d1" in note


def test_a_refused_rotation_carries_no_note(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(ROTATE, status_code=403, json={"detail": "no"})
    with pytest.raises(APIError) as said:
        client.rotate_deployment_key("d1")
    assert not getattr(said.value, "__notes__", [])
