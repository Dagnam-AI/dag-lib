"""Wire-level coverage for the async AsyncFoundationMixin (API v2)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import (
    EvaluationRunNotFoundError,
    FoundationRunNotFoundError,
    ModelNotFoundError,
)

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

RUNS = "/v2/training/foundation-runs"
EVALUATIONS = "/v2/training/evaluations"
VERSION_EVALUATIONS = "/v2/registry/versions/v1/evaluations"

pytestmark = pytest.mark.anyio

CALLS: list[tuple[str, str, Callable[[AsyncDagnamClient], Awaitable[object]]]] = [
    ("GET", "/v2/registry/foundation-catalog", lambda c: c.list_foundation_catalog(limit=5)),
    ("GET", "/v2/training/recipes", lambda c: c.list_training_recipes()),
    ("POST", RUNS, lambda c: c.create_foundation_run({"project_id": "p"})),
    ("GET", f"{RUNS}/r1", lambda c: c.get_foundation_run("r1")),
    ("POST", EVALUATIONS, lambda c: c.create_evaluation({"project_id": "p"})),
    ("GET", f"{EVALUATIONS}/e1", lambda c: c.get_evaluation("e1")),
    ("GET", VERSION_EVALUATIONS, lambda c: c.list_version_evaluations("v1")),
]


@pytest.mark.parametrize(("method", "path", "call"), CALLS)
async def test_each_method_uses_its_route_and_passes_the_answer_through(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    method: str,
    path: str,
    call: Callable[[AsyncDagnamClient], Awaitable[object]],
) -> None:
    getattr(mock, method.lower())(path).mock(return_value=httpx.Response(200, json={"a": 1}))
    assert await call(client) == {"a": 1}


@pytest.mark.parametrize(
    ("path", "call", "error"),
    [
        (f"{RUNS}/r1", lambda c: c.get_foundation_run("r1"), FoundationRunNotFoundError),
        (f"{EVALUATIONS}/e1", lambda c: c.get_evaluation("e1"), EvaluationRunNotFoundError),
        (VERSION_EVALUATIONS, lambda c: c.list_version_evaluations("v1"), ModelNotFoundError),
    ],
)
async def test_a_404_names_what_is_missing(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    path: str,
    call: Callable[[AsyncDagnamClient], Awaitable[object]],
    error: type[Exception],
) -> None:
    mock.get(path).mock(return_value=httpx.Response(404, json={}))
    with pytest.raises(error):
        await call(client)


@pytest.mark.parametrize(
    ("path", "call"),
    [
        (RUNS, lambda c: c.create_foundation_run({"project_id": "p"})),
        (EVALUATIONS, lambda c: c.create_evaluation({"project_id": "p"})),
    ],
)
async def test_a_retried_create_keeps_its_idempotency_key(
    client: AsyncDagnamClient,
    mock: RespxMockRouter,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    call: Callable[[AsyncDagnamClient], Awaitable[object]],
) -> None:
    async def no_wait(_seconds: float) -> None: ...

    monkeypatch.setattr(client, "_async_sleep", no_wait)
    route = mock.post(path)
    route.mock(side_effect=[httpx.Response(503, json={}), httpx.Response(201, json={"a": 1})])
    assert await call(client) == {"a": 1}
    first, second = (c.request.headers["Idempotency-Key"] for c in route.calls)
    assert first == second
