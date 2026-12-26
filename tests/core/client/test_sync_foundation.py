"""Wire-level coverage for the sync FoundationClientMixin (API v2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import (
    EvaluationRunNotFoundError,
    FoundationRunNotFoundError,
    ModelNotFoundError,
    ResponseError,
)
from dagnam._types import JsonObject

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
RUNS = f"{API}/v2/training/foundation-runs"
EVALUATIONS = f"{API}/v2/training/evaluations"
CATALOG = f"{API}/v2/registry/foundation-catalog"
RECIPES = f"{API}/v2/training/recipes"
VERSION_EVALUATIONS = f"{API}/v2/registry/versions/v1/evaluations"

CALLS: list[tuple[str, str, Callable[[DagnamClient], object]]] = [
    ("GET", CATALOG, lambda c: c.list_foundation_catalog()),
    ("GET", RECIPES, lambda c: c.list_training_recipes()),
    ("GET", f"{RUNS}/r1", lambda c: c.get_foundation_run("r1")),
    ("POST", EVALUATIONS, lambda c: c.create_evaluation({"project_id": "p"})),
    ("GET", f"{EVALUATIONS}/e1", lambda c: c.get_evaluation("e1")),
    ("GET", VERSION_EVALUATIONS, lambda c: c.list_version_evaluations("v1")),
    ("GET", f"{EVALUATIONS}/scorers", lambda c: c.list_evaluation_scorers({"version_id": "v"})),
]


@pytest.mark.parametrize(("method", "url", "call"), CALLS)
def test_each_method_uses_its_route_and_passes_the_answer_through(
    client: DagnamClient,
    rmock: RequestsMocker,
    method: str,
    url: str,
    call: Callable[[DagnamClient], object],
) -> None:
    answer = {"items": [{"id": "x", "facts": {"future": [1]}}], "next_cursor": None}
    getattr(rmock, method.lower())(url, json=answer)
    assert call(client) == answer


def test_the_catalogue_is_paged_by_cursor(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(CATALOG, json={"items": []})
    client.list_foundation_catalog(cursor="next", limit=5)
    assert rmock.last_request.qs == {"cursor": ["next"], "limit": ["5"]}


def test_the_scorer_listing_names_its_subject_and_split(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{EVALUATIONS}/scorers", json={"offered": []})
    client.list_evaluation_scorers({"catalogue_id": "c1", "dataset_split": "test"})
    assert rmock.last_request.qs == {"catalogue_id": ["c1"], "dataset_split": ["test"]}


def test_a_run_is_created_with_its_compute_choice(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    body: JsonObject = {"project_id": "p", "compute": {"class": "a10g", "gpu_count": 1}}
    rmock.post(RUNS, json={"run_id": "r1"}, status_code=201)
    assert client.create_foundation_run(body) == {"run_id": "r1"}
    assert rmock.last_request.json() == body
    assert rmock.last_request.headers["Idempotency-Key"]


@pytest.mark.parametrize(
    ("url", "call", "error"),
    [
        (f"{RUNS}/r1", lambda c: c.get_foundation_run("r1"), FoundationRunNotFoundError),
        (f"{EVALUATIONS}/e1", lambda c: c.get_evaluation("e1"), EvaluationRunNotFoundError),
        (VERSION_EVALUATIONS, lambda c: c.list_version_evaluations("v1"), ModelNotFoundError),
    ],
)
def test_a_404_names_what_is_missing(
    client: DagnamClient,
    rmock: RequestsMocker,
    url: str,
    call: Callable[[DagnamClient], object],
    error: type[Exception],
) -> None:
    rmock.get(url, status_code=404, headers={"Content-Type": "application/problem+json"}, json={})
    with pytest.raises(error):
        call(client)


def test_a_body_that_is_not_an_object_is_an_error(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(RECIPES, text="<html>gateway</html>")
    with pytest.raises(ResponseError):
        client.list_training_recipes()


def test_a_retried_evaluation_keeps_its_idempotency_key(
    client: DagnamClient, rmock: RequestsMocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "_sleep", lambda _seconds: None)
    rmock.post(
        EVALUATIONS,
        [{"status_code": 503, "json": {}}, {"status_code": 201, "json": {"run_id": "e1"}}],
    )
    assert client.create_evaluation({"project_id": "p"}) == {"run_id": "e1"}
    first, second = (r.headers["Idempotency-Key"] for r in rmock.request_history)
    assert first == second
