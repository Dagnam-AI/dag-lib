from tests.typing_helpers import RequestsMocker

from dagnam._core.client import DagnamClient


def test_list_workspaces(client: DagnamClient, rmock: RequestsMocker) -> None:
    body = {"items": [], "next_cursor": None}
    rmock.get("https://api.test/v2/workspaces", json=body)
    assert client.list_workspaces() == body


def test_list_plans(client: DagnamClient, rmock: RequestsMocker) -> None:
    body = {"items": [], "next_cursor": None}
    rmock.get("https://api.test/v2/plans", json=body)
    assert client.list_plans() == body
    assert "Authorization" not in rmock.last_request.headers


def test_get_credit_history(client: DagnamClient, rmock: RequestsMocker) -> None:
    body = {"items": [], "next_cursor": None}
    rmock.get("https://api.test/v2/entitlements/credits/history", json=body)
    assert client.get_credit_history() == body


def test_get_usage(client: DagnamClient, rmock: RequestsMocker) -> None:
    body = {"items": [], "next_cursor": None}
    rmock.get("https://api.test/v2/entitlements/usage?from=start&to=end&meter=compute", json=body)
    assert client.get_usage("start", "end", "compute") == body


def test_get_me(client: DagnamClient, rmock: RequestsMocker) -> None:
    body = {"items": [], "next_cursor": None}
    rmock.get("https://api.test/v2/auth/me", json=body)
    assert client.get_me() == body


def test_get_platform_build(client: DagnamClient, rmock: RequestsMocker) -> None:
    body = {"items": [], "next_cursor": None}
    rmock.get("https://api.test/health/build", json=body)
    assert client.get_platform_build() == body
