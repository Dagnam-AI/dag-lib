from tests.typing_helpers import RequestsMocker

from dagnam import account


def test_register_does_not_sign_in_or_mint_a_key(requests_mock: RequestsMocker) -> None:
    requests_mock.post("https://api.test/v2/auth/register", json={"id": "1"})
    created = account.register(
        "a@example.org", "example", age_16_or_older=True, api_url="https://api.test"
    )
    assert created == {"id": "1"}
    assert requests_mock.call_count == 1
    assert requests_mock.request_history[0].json()["age_16_or_older"] is True
