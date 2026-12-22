import pytest
from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import PermissionDeniedError


def test_a_paused_key_is_a_permission_error_with_the_platforms_sentence(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(
        "https://api.test/v2/auth/me",
        status_code=403,
        json={"code": "api_key_paused", "detail": "This key is paused."},
    )
    with pytest.raises(PermissionDeniedError, match="This key is paused"):
        client.get_me()
