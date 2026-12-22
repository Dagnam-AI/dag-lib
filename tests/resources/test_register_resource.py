from tests.typing_helpers import RequestsMocker

from dagnam import account


def test_register_does_not_sign_in_or_mint_a_key(requests_mock: RequestsMocker) -> None:
    requests_mock.post("https://api.test/v2/auth/register", json={"id": "1"})
    assert account.register("a@example.org", "example", api_url="https://api.test") == {"id": "1"}
    assert requests_mock.call_count == 1
